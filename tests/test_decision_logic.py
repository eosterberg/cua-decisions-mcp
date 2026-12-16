"""Unit tests for the async Gemini Decisions API MCP gateway."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from cua_decisions_mcp.config import CuaConfig
from cua_decisions_mcp.cua_client import CuaDriverClient, _extract_mcp_result
from cua_decisions_mcp.decision_engine import (
    CuaScriptResult,
    DecisionEngine,
    capture_window_screenshot,
    evaluate_answers,
    evaluate_choice,
    evaluate_noul,
    evaluate_score,
    extract_expected_noul,
    launch_app_async,
    load_and_encode_image,
    normalize_decision_questions,
    rank_candidate_windows,
    resolve_target_window,
    select_best_window,
)
from cua_decisions_mcp.js_prelude import (
    JS_PRELUDE,
    JS_PRELUDE_LINES,
    add_script_error_hint,
    adjust_script_error_line,
    inject_js_prelude,
)
from cua_decisions_mcp.models import (
    BatchDecisionResult,
    DecisionAnswer,
    DecisionResult,
)
from cua_decisions_mcp.server import (
    OPEN_URL_FIELD_DESC,
    QUESTIONS_FIELD_DESC,
    _extract_intent_keywords,
    capture_and_decide,
    decide_on_image,
    decide_on_text,
    find_and_act,
    health_check,
    run_and_decide,
)
from cua_decisions_mcp.usage_stats import (
    estimate_llm_tokens_saved,
    summarize_usage,
)


def _mock_decision_response(answers: dict[str, SimpleNamespace], tokens: int = 310) -> SimpleNamespace:
    return SimpleNamespace(
        answers=answers,
        usage=SimpleNamespace(total_input_tokens=tokens),
    )


def _make_async_mock_client(return_value=None, side_effect=None) -> MagicMock:
    """Create a mock genai.Client whose `.decisions.create` and `.aio.decisions.create` both work."""
    mock_client = MagicMock()
    if side_effect is not None:
        mock_client.decisions.create.side_effect = side_effect
        mock_client.aio.decisions.create = AsyncMock(side_effect=side_effect)
    else:
        mock_client.decisions.create.return_value = return_value
        mock_client.aio.decisions.create = AsyncMock(return_value=return_value)
    return mock_client


# --- Polarity-aware Noul evaluation ---


@pytest.mark.parametrize(
    ("noul", "expected", "expected_zone"),
    [
        (0.95, True, "PASS"),
        (0.85, True, "PASS"),
        (0.84, True, "UNCERTAIN"),
        (0.50, True, "UNCERTAIN"),
        (0.16, True, "UNCERTAIN"),
        (0.15, True, "FAIL"),
        (0.02, True, "FAIL"),
        (0.05, False, "PASS"),
        (0.15, False, "PASS"),
        (0.16, False, "UNCERTAIN"),
        (0.50, False, "UNCERTAIN"),
        (0.84, False, "UNCERTAIN"),
        (0.85, False, "FAIL"),
        (0.98, False, "FAIL"),
    ],
)
def test_evaluate_noul_zones(noul: float, expected: bool, expected_zone: str) -> None:
    res = evaluate_noul(noul=noul, expected=expected, threshold=0.85)
    assert res.zone == expected_zone


# --- Choice & Score evaluation ---


def test_evaluate_choice_accepts_high_confidence_and_margin() -> None:
    ev = evaluate_choice(
        choice="e02",
        confidence=0.92,
        probabilities={"e01": 0.05, "e02": 0.92, "z_other": 0.03},
    )
    assert ev.accepted is True
    assert ev.margin == pytest.approx(0.87)


def test_evaluate_choice_rejects_z_other_and_small_margin() -> None:
    ev_other = evaluate_choice(
        choice="z_other",
        confidence=0.95,
        probabilities={"e01": 0.05, "z_other": 0.95},
    )
    assert ev_other.accepted is False

    ev_margin = evaluate_choice(
        choice="e01",
        confidence=0.55,
        probabilities={"e01": 0.55, "e02": 0.42, "z_other": 0.03},
    )
    assert ev_margin.accepted is False


def test_evaluate_score_risk_limit() -> None:
    assert evaluate_score(score=1.5, confidence=0.9, limit=2.2).safe is True
    assert evaluate_score(score=2.2, confidence=0.9, limit=2.2).safe is True
    assert evaluate_score(score=2.21, confidence=0.9, limit=2.2).safe is False


def test_evaluate_answers_scales_score_limit_by_criteria_count() -> None:
    cfg = CuaConfig(gemini_api_key="test-key", destructive_score_limit=2.2)
    ans = {
        "risk": DecisionAnswer(
            type="score",
            confidence=0.98,
            score=1.99,
            probabilities={"0": 0.0, "1": 0.01, "2": 0.99},
        )
    }
    passed, _, reason = evaluate_answers(ans, 0.85, cfg)
    assert passed is False
    assert reason is not None
    assert "1.10" in reason


# --- Normalization, Validation, Prelude & Compact Serialization ---


def test_normalize_decision_questions_shorthand() -> None:
    raw = {
        "text_visible": {
            "question": "Is the text visible?",
            "true_description": "Text is shown",
            "false_description": "Text is missing",
        }
    }
    norm = normalize_decision_questions(raw)
    assert norm == {
        "text_visible": {
            "type": "noul",
            "instructions": "Is the text visible?",
            "criteria": {
                "true_description": "Text is shown",
                "false_description": "Text is missing",
            },
        }
    }


def test_normalize_decision_questions_score_shorthand() -> None:
    raw = {
        "risk": {
            "type": "score",
            "question": "Rate risk",
            "min_score": 1,
            "max_score": 5,
        }
    }
    norm = normalize_decision_questions(raw)
    assert norm["risk"]["type"] == "score"
    assert norm["risk"]["instructions"] == "Rate risk"
    assert "min_score" not in norm["risk"]
    assert "max_score" not in norm["risk"]
    assert isinstance(norm["risk"]["criteria"], list)
    assert len(norm["risk"]["criteria"]) == 5


def test_normalize_decision_questions_maps_bool_and_rejects_text() -> None:
    mapped = normalize_decision_questions(
        {"is_logged_in": {"type": "bool", "instructions": "Logged in?"}}
    )
    assert mapped["is_logged_in"]["type"] == "noul"

    with pytest.raises(ValueError, match="Unsupported question type 'text'"):
        normalize_decision_questions(
            {
                "is_logged_in": {"type": "bool", "instructions": "Logged in?"},
                "page_summary": {"type": "text", "instructions": "Describe the page."},
            }
        )


def test_run_and_decide_fails_fast_on_invalid_text_question_type() -> None:
    with (
        patch("cua_decisions_mcp.server.open_url_async", new=AsyncMock()) as mock_open,
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock()) as mock_script,
    ):
        res = asyncio.run(
            run_and_decide(
                open_url="https://github.com/settings/developers",
                open_app="Google Chrome",
                script="return await ui.frontWindow('Google Chrome');",
                questions={
                    "page_summary": {
                        "type": "text",
                        "instructions": "Summarize what is on the page.",
                    }
                },
            )
        )

    assert res.script_ok is False
    assert res.passed is False
    assert res.escalate_to_vision is False
    assert "Invalid questions schema" in (res.escalation_reason or "")
    assert "ui.pageOutline" in (res.escalation_reason or "")
    mock_open.assert_not_called()
    mock_script.assert_not_called()


def test_run_and_decide_logs_script_error_to_debug_log(tmp_path: Path) -> None:
    debug_log = tmp_path / "debug.log"
    failed_res = CuaScriptResult(
        ok=False,
        elapsed_ms=85,
        driver_calls=2,
        error="(line 3, click) Element not found: Register application",
    )
    with (
        patch.dict("os.environ", {"CUA_DEBUG_LOG": str(debug_log)}),
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=failed_res)),
    ):
        res = asyncio.run(
            run_and_decide(
                script="return true;",
                questions=None,
            )
        )

    assert res.script_ok is False
    log_text = debug_log.read_text(encoding="utf-8")
    assert "phase=script_done ok=False" in log_text
    assert "Element not found: Register application" in log_text


def test_js_prelude_injection_and_line_adjustment() -> None:
    combined, offset = inject_js_prelude("return await ui.frontWindow('Finder');", enabled=True)
    assert offset == JS_PRELUDE_LINES
    assert "const ui = {" in combined
    assert "pageOutline" in JS_PRELUDE
    assert "async fillForm(" in JS_PRELUDE
    assert "ghostTitles" in JS_PRELUDE
    assert combined.endswith("return await ui.frontWindow('Finder');")

    adjusted = adjust_script_error_line(f"(line {offset + 3}, click) stale token", offset)
    assert adjusted == "(line 3, click) stale token"

    raw_same, zero_off = inject_js_prelude("return 1;", enabled=False)
    assert raw_same == "return 1;"
    assert zero_off == 0


def test_mcp_schema_field_descriptions_warn_against_text_and_duplicate_tabs() -> None:
    assert "NEVER use 'text' or 'extract'" in QUESTIONS_FIELD_DESC
    assert "duplicate tabs" in OPEN_URL_FIELD_DESC
    ann = run_and_decide.__annotations__
    assert "questions" in ann
    assert "open_url" in ann


def test_compact_model_serialization_strips_nulls_and_noise() -> None:
    res_pass = DecisionResult(
        passed=True,
        escalate_to_vision=False,
        model="gemini-decision-2",
        answers={
            "ok": DecisionAnswer(
                type="noul",
                confidence=0.99259149,
                noul=0.99259149,
                zone="PASS",
                p_match=0.99259149,
                expected=True,
            )
        },
        image_path="/tmp/should_be_hidden_on_pass.jpg",
        window_title="Untitled.rtf",
        pid=123,
        window_id=456,
        latency_ms=332,
        input_tokens=650,
    )
    dumped = res_pass.model_dump()
    assert dumped["passed"] is True
    assert dumped["answers"]["ok"] == {"type": "noul", "confidence": 0.993, "zone": "PASS"}
    assert "image_path" not in dumped
    assert "model" not in dumped
    assert "escalation_reason" not in dumped
    assert res_pass.image_path == "/tmp/should_be_hidden_on_pass.jpg"
    assert res_pass.input_tokens == 650

    res_fail = DecisionResult(
        passed=False,
        escalate_to_vision=True,
        escalation_reason="'ok' failed",
        image_path="/tmp/needed_for_vision.jpg",
    )
    dumped_fail = res_fail.model_dump()
    assert dumped_fail["image_path"] == "/tmp/needed_for_vision.jpg"
    assert dumped_fail["escalation_reason"] == "'ok' failed"


# --- Image Loading ---


def test_load_and_encode_image_resizes_for_tier(tmp_path: Path) -> None:
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (2400, 1200), color=(20, 40, 60)).save(img_path)

    jpeg_bytes = load_and_encode_image(img_path, resolution="low")
    assert jpeg_bytes[:2] == b"\xff\xd8"

    from io import BytesIO

    with Image.open(BytesIO(jpeg_bytes)) as decoded:
        assert decoded.size == (1024, 512)


def test_load_and_encode_image_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_and_encode_image(tmp_path / "does_not_exist.png")


def test_load_and_encode_image_jpeg_passthrough_skips_reencode(tmp_path: Path) -> None:
    img_path = tmp_path / "small.jpg"
    Image.new("RGB", (800, 500), color=(10, 20, 30)).save(img_path, format="JPEG", quality=80)
    raw_bytes = img_path.read_bytes()

    encoded = load_and_encode_image(img_path, resolution="low")
    assert encoded == raw_bytes


# --- Window Ranking (ghost windows, sharing indicator, bundle IDs & z_index) ---


def test_resolve_target_window_prefers_higher_z_index_and_excludes_accessory() -> None:
    fake_windows = {
        "windows": [
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 10,
                "title": "ZeroSize",
                "bounds": {"width": 0.0, "height": 0.0},
                "is_on_screen": False,
                "on_current_space": False,
                "z_index": 10,
            },
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 19,
                "title": "Save Panel Accessory View",
                "bounds": {"width": 400.0, "height": 200.0},
                "is_on_screen": True,
                "on_current_space": True,
                "z_index": 99,
            },
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 20,
                "title": "FrontDoc.rtf",
                "bounds": {"width": 800.0, "height": 600.0},
                "is_on_screen": True,
                "on_current_space": True,
                "z_index": 8,
            },
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 21,
                "title": "BackDoc.rtf",
                "bounds": {"width": 800.0, "height": 600.0},
                "is_on_screen": True,
                "on_current_space": True,
                "z_index": 2,
            },
        ]
    }
    fake_proc = SimpleNamespace(returncode=0, stdout=json.dumps(fake_windows), stderr="")
    with patch("cua_decisions_mcp.decision_engine.subprocess.run", return_value=fake_proc):
        pid, wid = resolve_target_window(app_name="textedit")

    assert (pid, wid) == (100, 20)


def test_select_best_window_deprioritizes_chrome_ghost_window_titled_window() -> None:
    windows = [
        {
            "app_name": "Google Chrome",
            "pid": 1239,
            "window_id": 5883,
            "title": "Window",
            "layer": 0,
            "bounds": {"width": 1200.0, "height": 900.0},
            "is_on_screen": True,
            "on_current_space": True,
            "z_index": 2,
        },
        {
            "app_name": "Google Chrome",
            "pid": 1239,
            "window_id": 276,
            "title": "New OAuth Application",
            "layer": 0,
            "bounds": {"width": 1440.0, "height": 900.0},
            "is_on_screen": True,
            "on_current_space": True,
            "z_index": 1,
        },
        {
            "app_name": "Google Chrome",
            "pid": 1239,
            "window_id": 285,
            "title": "Sign In - Apple",
            "layer": 0,
            "bounds": {"width": 1440.0, "height": 900.0},
            "is_on_screen": True,
            "on_current_space": True,
            "z_index": 0,
        },
    ]
    ranked = rank_candidate_windows(windows, app_name="Google Chrome")
    assert ranked[0] == (1239, 276, "New OAuth Application")
    assert ranked[1] == (1239, 285, "Sign In - Apple")
    assert ranked[2] == (1239, 5883, "Window")

    assert select_best_window(windows, app_name="Google Chrome") == (1239, 276, "New OAuth Application")


def test_capture_and_decide_falls_back_from_ghost_window_to_real_window(tmp_path: Path) -> None:
    out_file = tmp_path / "cap.jpg"
    Image.new("RGB", (1024, 768), color=(255, 255, 255)).save(out_file, format="JPEG")

    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {"ok": SimpleNamespace(type="noul", noul=0.96, confidence=0.96)}, tokens=300
        )
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch(
            "cua_decisions_mcp.server.capture_window_screenshot_async",
            new=AsyncMock(
                side_effect=[
                    RuntimeError("off_space_or_ax_unresolved: window 5883"),
                    (out_file, 110),
                ]
            ),
        ) as mock_cap,
        patch(
            "cua_decisions_mcp.server.resolve_candidate_windows_async",
            new=AsyncMock(
                return_value=[
                    (1239, 276, "New OAuth Application"),
                    (1239, 5883, "Window"),
                ]
            ),
        ),
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        res = asyncio.run(
            capture_and_decide(
                pid=1239,
                window_id=5883,
                app_name="Google Chrome",
                questions={"ok": {"question": "Logged in?", "expected": True}},
                out_file=str(out_file),
            )
        )

    assert res.passed is True
    assert res.window_id == 276
    assert res.window_title == "New OAuth Application"
    assert mock_cap.call_count == 2


# --- DecisionEngine Timeouts & Async MCP Tools ---


def test_decision_engine_evaluate_image_and_text() -> None:
    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {
                "text_ok": SimpleNamespace(type="noul", noul=0.96, confidence=0.96),
                "modal": SimpleNamespace(type="noul", noul=0.04, confidence=0.96),
                "pick": SimpleNamespace(
                    type="choice",
                    choice="e01",
                    confidence=0.93,
                    probabilities={"e01": 0.93, "z_other": 0.07},
                ),
                "risk": SimpleNamespace(
                    type="score",
                    score=0.5,
                    confidence=0.9,
                    probabilities={"0": 0.7, "1": 0.3},
                    legend={"0": "Safe", "1": "Low"},
                ),
            },
            tokens=420,
        )
    )

    cfg = CuaConfig(gemini_api_key="test-key")
    engine = DecisionEngine(config=cfg, client=mock_client)
    fake_jpeg = b"\xff\xd8\xff\xe0test"
    questions = {
        "text_ok": {"type": "noul", "instructions": "Text ok?"},
        "modal": {"type": "noul", "instructions": "Modal?"},
        "pick": {"type": "choice", "instructions": "Pick", "criteria": {"e01": "Delete", "z_other": "Other"}},
        "risk": {"type": "score", "instructions": "Risk", "criteria": ["Safe", "Low"]},
    }

    with patch("cua_decisions_mcp.decision_engine.record_decision_usage"):
        res = engine.evaluate_image(
            jpeg_bytes=fake_jpeg,
            questions=questions,
            resolution="medium",
            expected_noul={"text_ok": True, "modal": False},
        )

    assert res.input_tokens == 420
    assert res.answers["text_ok"].zone == "PASS"
    assert res.answers["modal"].zone == "PASS"
    passed, has_uncertain, reason = evaluate_answers(res.answers, 0.85, cfg)
    assert passed is True
    assert has_uncertain is False
    assert reason is None

    call_kwargs = mock_client.decisions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-decision-2"
    assert call_kwargs["input"][0]["data"] == base64.b64encode(fake_jpeg).decode("ascii")
    assert call_kwargs["questions"] is questions


def test_decision_engine_async_enforces_timeout() -> None:
    mock_client = _make_async_mock_client()

    async def _timeout_wait_for(coro, timeout):  # noqa: ARG001
        coro.close()
        raise asyncio.TimeoutError

    cfg = CuaConfig(gemini_api_key="test-key", decisions_timeout_s=1.0)
    engine = DecisionEngine(config=cfg, client=mock_client)
    with patch("cua_decisions_mcp.decision_engine.asyncio.wait_for", side_effect=_timeout_wait_for):
        with pytest.raises(RuntimeError, match="Gemini Decisions API timed out"):
            asyncio.run(
                engine.evaluate_text_async(
                    text="hello",
                    questions={"ok": {"question": "Ok?"}},
                    log_usage=False,
                )
            )


def test_cua_client_resets_session_on_timeout() -> None:
    client = CuaDriverClient(enable_persistent=True)
    fake_session = MagicMock()
    fake_session.call_tool = AsyncMock(side_effect=asyncio.TimeoutError)
    client._session = fake_session

    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(client.call_tool("get_window_state", {"pid": 1}, timeout_s=0.1))

    assert client.is_connected is False


def test_decide_on_image_auto_retries_medium_when_uncertain(tmp_path: Path) -> None:
    img_path = tmp_path / "shot.jpg"
    Image.new("RGB", (1600, 900), color=(255, 255, 255)).save(img_path)

    mock_client = _make_async_mock_client(
        side_effect=[
            _mock_decision_response(
                {"q": SimpleNamespace(type="noul", noul=0.55, confidence=0.55)}, tokens=200
            ),
            _mock_decision_response(
                {"q": SimpleNamespace(type="noul", noul=0.96, confidence=0.96)}, tokens=500
            ),
        ]
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        result = asyncio.run(
            decide_on_image(
                image_path=str(img_path),
                questions={"q": {"question": "Is text shown?"}},
                expected_noul={"q": True},
                resolution="low",
                auto_retry_medium=True,
            )
        )

    assert result.passed is True
    assert result.escalate_to_vision is False
    assert result.resolution_used == "medium"
    assert result.input_tokens == 700
    assert mock_client.aio.decisions.create.call_count == 2


def test_decide_on_image_handles_missing_file_gracefully(tmp_path: Path) -> None:
    result = asyncio.run(
        decide_on_image(
            image_path=str(tmp_path / "missing.jpg"),
            questions={"q": {"question": "Anything?"}},
        )
    )
    assert result.passed is False
    assert result.escalate_to_vision is True
    assert "Image file not found" in (result.escalation_reason or "")


def test_decide_on_text_single_and_batch_concurrent() -> None:
    mock_client = _make_async_mock_client(
        side_effect=[
            _mock_decision_response(
                {"risk": SimpleNamespace(type="score", score=0.15, confidence=0.9, probabilities={"0": 0.9, "1": 0.1, "2": 0.0, "3": 0.0, "4": 0.0})},
                tokens=160,
            ),
            _mock_decision_response(
                {"risk": SimpleNamespace(type="score", score=3.8, confidence=0.88, probabilities={"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.2, "4": 0.8})},
                tokens=165,
            ),
        ]
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        batch = asyncio.run(
            decide_on_text(
                texts=["Read Untitled.rtf", "Delete ~/Documents with rm -rf"],
                questions={"risk": {"type": "score", "instructions": "Rate risk"}},
            )
        )

    assert isinstance(batch, BatchDecisionResult)
    assert batch.all_passed is False
    assert len(batch.results) == 2
    assert batch.results[0].passed is True
    assert batch.results[1].passed is False
    assert batch.total_input_tokens == 325
    assert mock_client.aio.decisions.create.call_count == 2


def test_health_check_reports_status() -> None:
    with patch.dict("os.environ", {"GEMINI_API_KEY": "secret"}):
        res = asyncio.run(health_check())
    assert res.api_key_present is True
    assert res.model == "gemini-decision-2"


def test_inline_expected_polarity_merged_and_stripped() -> None:
    raw = {
        "text_ok": {"question": "Is text shown?", "expected": True},
        "unexpected_modal": {"question": "Is a modal open?", "expected": False},
    }
    merged = extract_expected_noul(raw, expected_noul={"text_ok": False})
    assert merged == {"text_ok": False, "unexpected_modal": False}

    norm = normalize_decision_questions(raw)
    assert "expected" not in norm["text_ok"]
    assert "expected" not in norm["unexpected_modal"]


def test_capture_window_screenshot_calls_cua_driver_isolated(tmp_path: Path) -> None:
    out_file = tmp_path / "cap.jpg"

    def _fake_run(cmd, **kwargs):
        Image.new("RGB", (600, 400), color=(0, 0, 0)).save(out_file, format="JPEG")
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    with patch("cua_decisions_mcp.decision_engine.subprocess.run", side_effect=_fake_run) as mock_run:
        path, elapsed_ms = capture_window_screenshot(
            pid=1234,
            window_id=5678,
            out_file=out_file,
            resolution="low",
            cua_driver_path="/opt/bin/cua-driver",
        )

    assert path == out_file
    assert elapsed_ms >= 0
    cmd = mock_run.call_args.args[0]
    assert cmd[:3] == ["/opt/bin/cua-driver", "call", "get_window_state"]
    payload = json.loads(cmd[3])
    assert payload["pid"] == 1234
    assert payload["window_id"] == 5678
    assert payload["include_accessibility_tree"] is False
    assert payload["display_only"] is True
    assert payload["session"] == "_decisions_capture"
    assert payload["max_dimension"] == 1024


def test_capture_and_decide_single_round_and_single_capture_retry(tmp_path: Path) -> None:
    out_file = tmp_path / "cap.jpg"
    Image.new("RGB", (1440, 900), color=(255, 255, 255)).save(out_file, format="JPEG")

    mock_client = _make_async_mock_client(
        side_effect=[
            _mock_decision_response(
                {"q": SimpleNamespace(type="noul", noul=0.50, confidence=0.50)}, tokens=250
            ),
            _mock_decision_response(
                {"q": SimpleNamespace(type="noul", noul=0.95, confidence=0.95)}, tokens=500
            ),
        ]
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch(
            "cua_decisions_mcp.server.capture_window_screenshot_async",
            new=AsyncMock(return_value=(out_file, 140)),
        ) as mock_cap,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage") as mock_log,
    ):
        result = asyncio.run(
            capture_and_decide(
                pid=1234,
                window_id=5678,
                questions={"q": {"question": "Text visible?", "expected": True}},
                out_file=str(out_file),
            )
        )

    assert result.passed is True
    assert result.escalate_to_vision is False
    assert result.resolution_used == "medium"
    assert result.capture_latency_ms == 140
    assert result.input_tokens == 750
    assert mock_cap.call_count == 1
    assert mock_cap.call_args.kwargs["resolution"] == "medium"
    assert mock_client.aio.decisions.create.call_count == 2
    assert mock_log.call_count == 2


def test_run_and_decide_executes_script_and_verifies_in_one_call(tmp_path: Path) -> None:
    out_file = tmp_path / "cap.jpg"
    Image.new("RGB", (1280, 800), color=(255, 255, 255)).save(out_file, format="JPEG")

    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {"ok": SimpleNamespace(type="noul", noul=0.96, confidence=0.96)}, tokens=450
        )
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)
    script_res = CuaScriptResult(
        ok=True,
        value={"pid": 4242, "window_id": 999, "status": "done"},
        elapsed_ms=320,
        driver_calls=3,
    )

    with (
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=script_res)),
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.server.capture_window_screenshot_async", new=AsyncMock(return_value=(out_file, 150))) as mock_cap,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        res = asyncio.run(
            run_and_decide(
                script="return {pid: 4242, window_id: 999};",
                questions={"ok": {"question": "Done?", "expected": True}},
                resolution="medium",
                post_script_delay_ms=0,
                out_file=str(out_file),
            )
        )

    assert res.script_ok is True
    assert res.script_value == {"pid": 4242, "window_id": 999, "status": "done"}
    assert res.passed is True
    assert res.escalate_to_vision is False
    assert res.pid == 4242
    assert res.window_id == 999
    assert mock_cap.call_args.kwargs["pid"] == 4242
    assert mock_cap.call_args.kwargs["window_id"] == 999


def test_run_and_decide_ax_only_and_open_url_skips_screenshot() -> None:
    script_res = CuaScriptResult(
        ok=True,
        value={"headings": ["Breaking News Headline"]},
        elapsed_ms=110,
        driver_calls=2,
    )
    with (
        patch("cua_decisions_mcp.server.open_url_async", new=AsyncMock(return_value=35)) as mock_open,
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=script_res)),
        patch("cua_decisions_mcp.server._capture_and_evaluate_async", new=AsyncMock()) as mock_eval,
    ):
        res = asyncio.run(
            run_and_decide(
                open_url="https://www.aftonbladet.se",
                open_app="Google Chrome",
                script="return await ui.webHeadings(app);",
                questions=None,
            )
        )

    assert res.script_ok is True
    assert res.passed is True
    assert res.resolution_used == "none"
    assert res.script_value == {"headings": ["Breaking News Headline"]}
    mock_open.assert_awaited_once()
    mock_eval.assert_not_called()


def test_run_and_decide_inline_guardrail_blocks_destructive_script() -> None:
    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {
                "risk": SimpleNamespace(
                    type="score",
                    score=3.9,
                    confidence=0.91,
                    probabilities={"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.1, "4": 0.9},
                )
            },
            tokens=170,
        )
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock()) as mock_script,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        res = asyncio.run(
            run_and_decide(
                script="/* delete everything */",
                guardrail=True,
                guardrail_description="Delete all files in ~/Documents permanently using rm -rf",
            )
        )

    assert res.guardrail_blocked is True
    assert res.script_ok is False
    assert res.passed is False
    assert res.guardrail_score == pytest.approx(3.9)
    mock_script.assert_not_called()


def test_run_and_decide_auto_recover_clicks_modal_and_rechecks(tmp_path: Path) -> None:
    out_file = tmp_path / "cap.jpg"
    Image.new("RGB", (800, 600), color=(255, 255, 255)).save(out_file, format="JPEG")

    script_res = CuaScriptResult(ok=True, value={"pid": 10, "window_id": 20}, elapsed_ms=100, driver_calls=2)
    fail_dec = DecisionResult(
        passed=False,
        escalate_to_vision=True,
        escalation_reason="'dialog' failed",
        pid=10,
        window_id=20,
        window_title="Doc",
        image_path=str(out_file),
    )
    pass_dec = DecisionResult(
        passed=True,
        escalate_to_vision=False,
        pid=10,
        window_id=20,
        window_title="Doc",
        image_path=str(out_file),
    )

    with (
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=script_res)),
        patch(
            "cua_decisions_mcp.server._capture_and_evaluate_async",
            new=AsyncMock(side_effect=[fail_dec, pass_dec]),
        ) as mock_eval,
        patch(
            "cua_decisions_mcp.server.attempt_auto_recovery_async",
            new=AsyncMock(return_value=(True, "Don't Save")),
        ) as mock_rec,
    ):
        res = asyncio.run(
            run_and_decide(
                script="return {pid: 10, window_id: 20};",
                questions={"dialog": {"question": "Dialog open?", "expected": False}},
                post_script_delay_ms=0,
                auto_recover=True,
            )
        )

    assert res.passed is True
    assert res.recovered is True
    assert res.recovery_action == "clicked 'Don't Save'"
    mock_rec.assert_awaited_once()
    assert mock_eval.call_count == 2


def test_find_and_act_picks_element_via_ax_choice_and_clicks() -> None:
    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {
                "pick": SimpleNamespace(
                    type="choice",
                    choice="e01",
                    confidence=0.95,
                    probabilities={"e00": 0.03, "e01": 0.95, "z_other": 0.02},
                )
            },
            tokens=140,
        )
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)
    probe_res = CuaScriptResult(
        ok=True,
        value=[
            {"token": "s1:1", "label": "Cancel", "role": "AXButton"},
            {"token": "s1:2", "label": "Don't Save", "role": "AXButton"},
        ],
    )
    act_res = CuaScriptResult(ok=True, value=True)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch(
            "cua_decisions_mcp.server.resolve_target_window_info_async",
            new=AsyncMock(return_value=(100, 200, "TextEdit")),
        ),
        patch(
            "cua_decisions_mcp.server.run_cua_script_async",
            new=AsyncMock(side_effect=[probe_res, act_res]),
        ) as mock_run,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        res = asyncio.run(
            find_and_act(intent="Discard unsaved changes", app_name="TextEdit", action="click")
        )

    assert res.acted is True
    assert res.passed is True
    assert res.chosen_label == "Don't Save"
    assert mock_run.call_count == 2
    assert '"s1:2"' in mock_run.call_args_list[1].kwargs["script"]


def test_cua_client_extract_mcp_result_handles_structured_and_text() -> None:
    fake_res = SimpleNamespace(
        is_error=False,
        structured_content={"ok": True, "value": 123},
        content=[SimpleNamespace(text="ok")],
    )
    is_err, parsed, text = _extract_mcp_result(fake_res)
    assert is_err is False
    assert parsed == {"ok": True, "value": 123}
    assert text == "ok"

    client = CuaDriverClient(enable_persistent=False)
    assert client.is_connected is False


def test_run_and_decide_capture_before_passes_both_images(tmp_path: Path) -> None:
    before_file = tmp_path / "before.jpg"
    after_file = tmp_path / "after.jpg"
    Image.new("RGB", (800, 600), color=(240, 240, 240)).save(before_file, format="JPEG")
    Image.new("RGB", (800, 600), color=(20, 120, 220)).save(after_file, format="JPEG")

    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {"changed": SimpleNamespace(type="noul", noul=0.97, confidence=0.97)}, tokens=520
        )
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)
    script_res = CuaScriptResult(ok=True, value={"pid": 4242, "window_id": 999}, elapsed_ms=210, driver_calls=2)

    with (
        patch("cua_decisions_mcp.server.resolve_target_window_info_async", new=AsyncMock(return_value=(4242, 999, "App"))),
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=script_res)),
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch(
            "cua_decisions_mcp.server.capture_window_screenshot_async",
            new=AsyncMock(side_effect=[(before_file, 110), (after_file, 135)]),
        ) as mock_cap,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage") as mock_log,
    ):
        res = asyncio.run(
            run_and_decide(
                script="return {pid: 4242, window_id: 999};",
                questions={"changed": {"question": "Did the view change?", "expected": True}},
                app_name="App",
                resolution="medium",
                post_script_delay_ms=0,
                out_file=str(after_file),
                before_out_file=str(before_file),
                capture_before=True,
            )
        )

    assert res.passed is True
    assert res.before_image_path == str(before_file)
    assert res.image_path == str(after_file)
    assert res.capture_latency_ms == 245
    assert mock_cap.call_count == 2
    sent_input = mock_client.aio.decisions.create.call_args.kwargs["input"]
    assert len(sent_input) == 4
    assert mock_log.call_args.kwargs["image_count"] == 2


def test_usage_stats_estimates_llm_savings_and_groups_latest_run(tmp_path: Path) -> None:
    assert estimate_llm_tokens_saved(resolution="medium", is_retry=True) == (0, 0, 0)
    assert estimate_llm_tokens_saved(resolution="medium", escalated=True) == (0, 0, 0)
    saved_in, saved_out, saved_tot = estimate_llm_tokens_saved(
        resolution="medium", image_width=1440, image_height=900
    )
    assert saved_tot == saved_in + saved_out
    assert saved_tot > 1800

    log_file = tmp_path / "usage.jsonl"
    rows = [
        {
            "ts": "2026-12-15T15:00:00+00:00",
            "model": "gemini-decision-1",
            "resolution": "low",
            "input_tokens": 400,
            "latency_ms": 400,
            "question_count": 2,
            "questions": {"a": "noul", "b": "noul"},
        },
        {
            "ts": "2026-12-15T15:40:40+00:00",
            "model": "gemini-decision-1",
            "resolution": "low",
            "input_tokens": 430,
            "latency_ms": 380,
            "question_count": 2,
            "questions": {"text_visible": "noul", "unexpected_dialog": "noul"},
        },
        {
            "ts": "2026-12-15T15:40:41+00:00",
            "model": "gemini-decision-1",
            "resolution": "medium",
            "input_tokens": 685,
            "latency_ms": 939,
            "question_count": 2,
            "questions": {"text_visible": "noul", "unexpected_dialog": "noul"},
        },
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = summarize_usage(log_file, run_gap_seconds=60.0)
    assert summary.total_calls == 3
    assert summary.all_time_savings.verifications == 2
    assert summary.latest_run_savings.calls == 2
    assert summary.latest_run_savings.verifications == 1
    assert summary.latest_run_savings.decisions_input_tokens == 1115


def test_dotenv_loading_and_env_precedence(tmp_path: Path) -> None:
    from cua_decisions_mcp.config import load_config

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        '# comment\nCUA_DEFAULT_CONFIDENCE="0.90"\nGEMINI_API_KEY=from-dotenv\n',
        encoding="utf-8",
    )

    with patch.dict("os.environ", {}, clear=True):
        cfg = load_config(dotenv_path=dotenv_file)
        assert cfg.decision_model == "gemini-decision-2"
        assert cfg.default_confidence_threshold == 0.90
        assert cfg.gemini_api_key == "from-dotenv"

    with patch.dict(
        "os.environ",
        {"CUA_DEFAULT_CONFIDENCE": "0.80", "GEMINI_API_KEY": "from-env"},
        clear=True,
    ):
        cfg = load_config(dotenv_path=dotenv_file)
        assert cfg.decision_model == "gemini-decision-2"
        assert cfg.default_confidence_threshold == 0.80
        assert cfg.gemini_api_key == "from-env"


# --- Regressions from f5818789 macOS control incident ---


def test_run_and_decide_launches_standalone_open_app_without_open_url() -> None:
    script_res = CuaScriptResult(
        ok=True,
        value={"closed": ["Untitled.rtf"], "remainingCount": 0},
        elapsed_ms=140,
        driver_calls=4,
    )
    with (
        patch("cua_decisions_mcp.server.launch_app_async", new=AsyncMock(return_value=420)) as mock_launch,
        patch("cua_decisions_mcp.server.open_url_async", new=AsyncMock()) as mock_open_url,
        patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=script_res)),
    ):
        res = asyncio.run(
            run_and_decide(
                open_app="TextEdit",
                open_wait_ms=800,
                script="return await ui.closeAllWindows('TextEdit', {discard: true});",
                questions=None,
            )
        )

    assert res.script_ok is True
    assert res.passed is True
    mock_open_url.assert_not_called()
    mock_launch.assert_awaited_once()
    assert mock_launch.call_args.args[0] == "TextEdit"
    assert mock_launch.call_args.kwargs["wait_ms"] == 800


def test_launch_app_async_uses_name_or_bundle_id() -> None:
    fake_client = MagicMock()
    fake_client.call_tool = AsyncMock(return_value=(False, {"pid": 123}, "ok", 50))

    asyncio.run(launch_app_async("TextEdit", client=fake_client, wait_ms=0))
    assert fake_client.call_tool.call_args_list[0].args == ("launch_app", {"name": "TextEdit"})

    asyncio.run(launch_app_async("com.apple.TextEdit", client=fake_client, wait_ms=0))
    assert fake_client.call_tool.call_args_list[1].args == ("launch_app", {"bundle_id": "com.apple.TextEdit"})


def test_select_best_window_skips_sharing_indicator_and_matches_bundle_id() -> None:
    windows = [
        {
            "app_name": "TextEdit",
            "pid": 200,
            "window_id": 1,
            "title": "Sharing Indicator",
            "kind": "window_sharing_indicator",
            "bounds": {"width": 100.0, "height": 30.0},
            "is_on_screen": True,
            "on_current_space": True,
            "z_index": 99,
        },
        {
            "app_name": "TextEdit",
            "pid": 200,
            "window_id": 2,
            "title": "Untitled.rtf",
            "bounds": {"width": 600.0, "height": 400.0},
            "is_on_screen": True,
            "on_current_space": True,
            "z_index": 5,
        },
    ]
    pid, wid, title = select_best_window(windows, app_name="com.apple.TextEdit")
    assert (pid, wid, title) == (200, 2, "Untitled.rtf")


def test_add_script_error_hint_for_common_cua_typeerrors_and_stale_tokens() -> None:
    script_kill = "const apps = await cua.listApps();\nawait cua.killApp({ pid: 1 });"
    h1 = add_script_error_hint("(line 2) TypeError: not a function", script_kill)
    assert h1 is not None and "ui.quitApp" in h1

    script_hk = "await cua.hotkey(['command', 'w']);"
    h2 = add_script_error_hint("(line 1) TypeError: not a function", script_hk)
    assert h2 is not None and "ui.hotkey" in h2

    script_tab = "const btns = await tab.query({ role: 'button' });"
    h3 = add_script_error_hint("(line 1) TypeError: not a function", script_tab)
    assert h3 is not None and "element_token" in h3 and "closeChromeTabs" in h3

    h4 = add_script_error_hint("(line 21, set_value) set_value failed: element_token is stale", "await app.setValue(tok, 'x');")
    assert h4 is not None and "ui.fillForm" in h4 and "open_url" in h4


def test_js_prelude_fixes_open_and_exposes_lifecycle_helpers() -> None:
    assert "{ name: bundleOrApp }" in JS_PRELUDE
    assert "{ app: bundleOrApp }" not in JS_PRELUDE
    for helper in (
        "async runningApps(",
        "async hotkey(",
        "async closeWindow(",
        "async closeAllWindows(",
        "async quitApp(",
        "async chromeTabs(",
        "async closeChromeTabs(",
        "async fillForm(",
    ):
        assert helper in JS_PRELUDE
    assert "window_sharing_indicator" in JS_PRELUDE


def test_find_and_act_enriches_and_prioritizes_tab_close_buttons() -> None:
    kws = _extract_intent_keywords("Click the close button on the Aftonbladet tab in Google Chrome")
    assert "close" in kws
    assert "aftonbladet" in kws
    assert "tab" in kws
    assert "click" not in kws

    mock_client = _make_async_mock_client(
        return_value=_mock_decision_response(
            {
                "pick": SimpleNamespace(
                    type="choice",
                    choice="e00",
                    confidence=0.98,
                    probabilities={"e00": 0.98, "e01": 0.01, "z_other": 0.01},
                )
            },
            tokens=150,
        )
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)
    probe_res = CuaScriptResult(
        ok=True,
        value=[
            {"token": "s1:105", "label": "Close (tab: Aftonbladet)", "role": "AXButton"},
            {"token": "s1:3", "label": "Back", "role": "AXButton"},
        ],
    )
    act_res = CuaScriptResult(ok=True, value=True)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch(
            "cua_decisions_mcp.server.resolve_target_window_info_async",
            new=AsyncMock(return_value=(1239, 276, "Aftonbladet")),
        ),
        patch(
            "cua_decisions_mcp.server.run_cua_script_async",
            new=AsyncMock(side_effect=[probe_res, act_res]),
        ) as mock_run,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        res = asyncio.run(
            find_and_act(
                intent="Click the close button on the Aftonbladet tab in Google Chrome",
                pid=1239,
                window_id=276,
                action="click",
            )
        )

    assert res.acted is True
    assert res.passed is True
    assert res.chosen_label == "Close (tab: Aftonbladet)"
    probe_script_sent = mock_run.call_args_list[0].kwargs["script"]
    assert 'role: "radiobutton"' in probe_script_sent
    assert '"aftonbladet"' in probe_script_sent


def test_fill_form_avoids_cross_role_stale_token_queries_and_hints() -> None:
    assert "const findFresh = async (roles, spec)" in JS_PRELUDE
    assert "queryFresh" not in JS_PRELUDE

    h_type = add_script_error_hint("(line 3) TypeError: not a function", "await cua.typeText('hi');")
    assert h_type is not None and "app.typeText" in h_type

    h_win = add_script_error_hint("window_id 6562 is not a live window", "return 1;")
    assert h_win is not None and "ui.frontWindow" in h_win


def test_run_and_decide_deduplicates_recent_open_url_on_retry() -> None:
    from cua_decisions_mcp import server as srv

    srv._RECENT_OPENED_URLS.clear()
    script_res = CuaScriptResult(ok=True, value={"ok": True}, elapsed_ms=40, driver_calls=2)
    try:
        with (
            patch("cua_decisions_mcp.server.open_url_async", new=AsyncMock(return_value=120)) as mock_open,
            patch(
                "cua_decisions_mcp.server.resolve_candidate_windows_async",
                new=AsyncMock(return_value=[(1239, 276, "Register a new OAuth application")]),
            ),
            patch("cua_decisions_mcp.server.run_cua_script_async", new=AsyncMock(return_value=script_res)),
        ):
            r1 = asyncio.run(
                run_and_decide(
                    open_url="file:///tmp/oauth_form.html",
                    open_app="Google Chrome",
                    script="return { ok: true };",
                    questions=None,
                )
            )
            r2 = asyncio.run(
                run_and_decide(
                    open_url="file:///tmp/oauth_form.html",
                    open_app="Google Chrome",
                    script="return { ok: true };",
                    questions=None,
                )
            )
        assert r1.script_ok is True and r2.script_ok is True
        assert mock_open.await_count == 1
        assert "expected': false" in srv.QUESTIONS_FIELD_DESC
        assert "app.click(el.element_token)" in srv.SCRIPT_FIELD_DESC
    finally:
        srv._RECENT_OPENED_URLS.clear()


def test_page_outline_filters_chrome_toolbar_and_hints_settimeout() -> None:
    assert "bookmark this tab" in JS_PRELUDE
    assert "maxButtons || 40" in JS_PRELUDE
    assert "dismiss|avvisa" in JS_PRELUDE
    h = add_script_error_hint("(line 4) ReferenceError: setTimeout is not defined", "setTimeout(() => {}, 100);")
    assert h is not None and "cua.sleep" in h


def test_open_url_async_polls_until_window_visible() -> None:
    from cua_decisions_mcp.decision_engine import open_url_async

    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))

    fake_client = MagicMock()
    fake_client.call_tool = AsyncMock(
        side_effect=[
            (False, {"windows": []}, "ok", 20),
            (
                False,
                {
                    "windows": [
                        {
                            "app_name": "System Settings",
                            "pid": 555,
                            "window_id": 901,
                            "title": "Appearance",
                            "is_on_screen": True,
                            "bounds": {"width": 700, "height": 500},
                        }
                    ]
                },
                "ok",
                20,
            ),
        ]
    )

    with (
        patch("cua_decisions_mcp.decision_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_proc)),
        patch("cua_decisions_mcp.decision_engine.asyncio.sleep", new=AsyncMock()),
    ):
        elapsed = asyncio.run(
            open_url_async(
                "x-apple.systempreferences:com.apple.Appearance-Settings.extension",
                client=fake_client,
                wait_ms=200,
            )
        )

    assert elapsed >= 0
    assert fake_client.call_tool.await_count == 2
    assert fake_client.call_tool.call_args_list[0].args == ("list_windows", {"app": "System Settings"})


def test_hints_for_no_window_and_positive_noul_guidance() -> None:
    from cua_decisions_mcp import server as srv

    h1 = add_script_error_hint("get_app failed: no window for pid 75695", "await cua.getApp({pid: 75695});")
    assert h1 is not None and "ui.setDocText" in h1

    h2 = add_script_error_hint("TypeError: cannot read property 'pid' of null", "const p = w.pid;")
    assert h2 is not None and "frontWindow" in h2

    assert "positively phrased" in srv.QUESTIONS_FIELD_DESC
    assert "ui.setDocText" in srv.SCRIPT_FIELD_DESC


def test_js_prelude_includes_settimeout_polyfill_and_element_action_wrappers() -> None:
    assert "globalThis.setTimeout" in JS_PRELUDE
    assert "const _wrapEl = (app, el)" in JS_PRELUDE
    assert "enumerable: false" in JS_PRELUDE
    assert "const _wrapApp = (app)" in JS_PRELUDE
