"""Unit tests for the minimal Gemini Decisions API MCP wrapper."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from cua_decisions_mcp.config import CuaConfig
from cua_decisions_mcp.decision_engine import (
    CuaScriptResult,
    DecisionEngine,
    capture_window_screenshot,
    evaluate_answers,
    evaluate_choice,
    evaluate_noul,
    evaluate_score,
    extract_expected_noul,
    load_and_encode_image,
    normalize_decision_questions,
    resolve_target_window,
    resolve_target_window_info,
)
from cua_decisions_mcp.server import (
    capture_and_decide,
    decide_on_image,
    decide_on_text,
    health_check,
    run_and_decide,
)
from cua_decisions_mcp.usage_stats import (
    estimate_llm_tokens_saved,
    summarize_usage,
)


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
        # Inverted polarity (e.g. unexpected_modal expected=False)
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
    from cua_decisions_mcp.models import DecisionAnswer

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


# --- Normalization & Image loading ---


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


# --- DecisionEngine & MCP Tools ---


def _mock_decision_response(answers: dict[str, SimpleNamespace], tokens: int = 310) -> SimpleNamespace:
    return SimpleNamespace(
        answers=answers,
        usage=SimpleNamespace(total_input_tokens=tokens),
    )


def test_decision_engine_evaluate_image_and_text() -> None:
    mock_client = MagicMock()
    mock_client.decisions.create.return_value = _mock_decision_response(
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


def test_decide_on_image_auto_retries_medium_when_uncertain(tmp_path: Path) -> None:
    img_path = tmp_path / "shot.jpg"
    Image.new("RGB", (1600, 900), color=(255, 255, 255)).save(img_path)

    mock_client = MagicMock()
    mock_client.decisions.create.side_effect = [
        _mock_decision_response(
            {"q": SimpleNamespace(type="noul", noul=0.55, confidence=0.55)}, tokens=200
        ),
        _mock_decision_response(
            {"q": SimpleNamespace(type="noul", noul=0.96, confidence=0.96)}, tokens=500
        ),
    ]
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        result = decide_on_image(
            image_path=str(img_path),
            questions={"q": {"question": "Is text shown?"}},
            expected_noul={"q": True},
            resolution="low",
            auto_retry_medium=True,
        )

    assert result.passed is True
    assert result.escalate_to_vision is False
    assert result.resolution_used == "medium"
    assert result.input_tokens == 700
    assert mock_client.decisions.create.call_count == 2


def test_decide_on_image_handles_missing_file_gracefully(tmp_path: Path) -> None:
    result = decide_on_image(
        image_path=str(tmp_path / "missing.jpg"),
        questions={"q": {"question": "Anything?"}},
    )
    assert result.passed is False
    assert result.escalate_to_vision is True
    assert "Image file not found" in (result.escalation_reason or "")


def test_decide_on_text_works() -> None:
    mock_client = MagicMock()
    mock_client.decisions.create.return_value = _mock_decision_response(
        {"has_delete": SimpleNamespace(type="noul", noul=0.99, confidence=0.99)}, tokens=120
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        result = decide_on_text(
            text='- [8] AXButton "Delete" [id=DontSaveButton]',
            questions={"has_delete": {"question": "Is there a Delete button?"}},
        )

    assert result.passed is True
    assert result.escalate_to_vision is False
    assert result.resolution_used == "text"
    assert result.input_tokens == 120


def test_health_check_reports_status() -> None:
    with patch.dict("os.environ", {"GEMINI_API_KEY": "secret", "CUA_DECISION_MODEL": ""}):
        res = health_check()
    assert res.api_key_present is True
    assert res.model == "gemini-decision-2"


def test_load_and_encode_image_jpeg_passthrough_skips_reencode(tmp_path: Path) -> None:
    img_path = tmp_path / "small.jpg"
    Image.new("RGB", (800, 500), color=(10, 20, 30)).save(img_path, format="JPEG", quality=80)
    raw_bytes = img_path.read_bytes()

    encoded = load_and_encode_image(img_path, resolution="low")
    assert encoded == raw_bytes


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


def test_decision_engine_uses_inline_expected_without_explicit_param() -> None:
    mock_client = MagicMock()
    mock_client.decisions.create.return_value = _mock_decision_response(
        {"unexpected_modal": SimpleNamespace(type="noul", noul=0.05, confidence=0.95)},
        tokens=300,
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with patch("cua_decisions_mcp.decision_engine.record_decision_usage"):
        res = engine.evaluate_image(
            jpeg_bytes=b"\xff\xd8\xff\xe0",
            questions={"unexpected_modal": {"question": "Modal?", "expected": False}},
            resolution="low",
        )

    assert res.answers["unexpected_modal"].zone == "PASS"
    assert res.answers["unexpected_modal"].expected is False
    sent_q = mock_client.decisions.create.call_args.kwargs["questions"]["unexpected_modal"]
    assert "expected" not in sent_q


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
    import json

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

    mock_client = MagicMock()
    mock_client.decisions.create.side_effect = [
        _mock_decision_response(
            {"q": SimpleNamespace(type="noul", noul=0.50, confidence=0.50)}, tokens=250
        ),
        _mock_decision_response(
            {"q": SimpleNamespace(type="noul", noul=0.95, confidence=0.95)}, tokens=500
        ),
    ]
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)

    with (
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch(
            "cua_decisions_mcp.server.capture_window_screenshot",
            return_value=(out_file, 140),
        ) as mock_cap,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage") as mock_log,
    ):
        result = capture_and_decide(
            pid=1234,
            window_id=5678,
            questions={"q": {"question": "Text visible?", "expected": True}},
            out_file=str(out_file),
        )

    assert result.passed is True
    assert result.escalate_to_vision is False
    assert result.resolution_used == "medium"
    assert result.capture_latency_ms == 140
    assert result.input_tokens == 750
    assert result.estimated_llm_tokens_saved > 0
    assert result.image_path == str(out_file)
    # Single capture at medium avoids re-spawning cua-driver on retry!
    assert mock_cap.call_count == 1
    assert mock_cap.call_args.kwargs["resolution"] == "medium"
    assert mock_client.decisions.create.call_count == 2
    assert mock_log.call_count == 2
    assert mock_log.call_args_list[0].kwargs["is_retry"] is False
    assert mock_log.call_args_list[1].kwargs["is_retry"] is True


def test_resolve_target_window_by_app_name() -> None:
    import json

    fake_windows = {
        "windows": [
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 10,
                "bounds": {"width": 0.0, "height": 0.0},
                "is_on_screen": False,
                "on_current_space": False,
                "z_index": 1,
            },
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 20,
                "bounds": {"width": 800.0, "height": 600.0},
                "is_on_screen": True,
                "on_current_space": True,
                "z_index": 5,
            },
            {
                "app_name": "TextEdit",
                "pid": 100,
                "window_id": 21,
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

    assert (pid, wid) == (100, 21)


def test_resolve_target_window_info_prefers_layer0_and_titled_window() -> None:
    import json

    fake_windows = {
        "windows": [
            {
                "app_name": "Google Chrome",
                "pid": 1239,
                "window_id": 306,
                "title": "",
                "layer": 0,
                "bounds": {"width": 1523.0, "height": 218.0},
                "is_on_screen": True,
                "on_current_space": True,
                "z_index": 0,
            },
            {
                "app_name": "Google Chrome",
                "pid": 1239,
                "window_id": 276,
                "title": "Aftonbladet",
                "layer": 0,
                "bounds": {"width": 2015.0, "height": 1169.0},
                "is_on_screen": True,
                "on_current_space": True,
                "z_index": 1,
            },
        ]
    }
    fake_proc = SimpleNamespace(returncode=0, stdout=json.dumps(fake_windows), stderr="")
    with patch("cua_decisions_mcp.decision_engine.subprocess.run", return_value=fake_proc):
        pid, wid, title = resolve_target_window_info(app_name="Google Chrome")

    assert (pid, wid, title) == (1239, 276, "Aftonbladet")


def test_run_and_decide_executes_script_and_verifies_in_one_call(tmp_path: Path) -> None:
    out_file = tmp_path / "cap.jpg"
    Image.new("RGB", (1280, 800), color=(255, 255, 255)).save(out_file, format="JPEG")

    mock_client = MagicMock()
    mock_client.decisions.create.return_value = _mock_decision_response(
        {"ok": SimpleNamespace(type="noul", noul=0.96, confidence=0.96)}, tokens=450
    )
    engine = DecisionEngine(config=CuaConfig(gemini_api_key="test-key"), client=mock_client)
    script_res = CuaScriptResult(
        ok=True,
        value={"pid": 4242, "window_id": 999, "status": "done"},
        elapsed_ms=320,
        driver_calls=3,
    )

    with (
        patch("cua_decisions_mcp.server.run_cua_script", return_value=script_res),
        patch("cua_decisions_mcp.server._get_engine", return_value=engine),
        patch("cua_decisions_mcp.server.capture_window_screenshot", return_value=(out_file, 150)) as mock_cap,
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        res = run_and_decide(
            script="return {pid: 4242, window_id: 999};",
            questions={"ok": {"question": "Done?", "expected": True}},
            resolution="medium",
            post_script_delay_ms=0,
            out_file=str(out_file),
        )

    assert res.script_ok is True
    assert res.script_value == {"pid": 4242, "window_id": 999, "status": "done"}
    assert res.passed is True
    assert res.escalate_to_vision is False
    assert res.pid == 4242
    assert res.window_id == 999
    assert res.estimated_llm_tokens_saved > 0
    assert mock_cap.call_args.kwargs["pid"] == 4242
    assert mock_cap.call_args.kwargs["window_id"] == 999


def test_run_and_decide_short_circuits_when_script_fails() -> None:
    script_res = CuaScriptResult(
        ok=False,
        elapsed_ms=120,
        driver_calls=1,
        error="(line 1, get_app) no window",
    )
    with (
        patch("cua_decisions_mcp.server.run_cua_script", return_value=script_res),
        patch("cua_decisions_mcp.server._capture_and_evaluate") as mock_eval,
    ):
        res = run_and_decide(
            script="await cua.getApp('Missing');",
            questions={"ok": {"question": "Done?", "expected": True}},
        )

    assert res.script_ok is False
    assert res.passed is False
    assert res.escalate_to_vision is False
    assert "no window" in (res.script_error or "")
    mock_eval.assert_not_called()


def test_usage_stats_estimates_llm_savings_and_groups_latest_run(tmp_path: Path) -> None:
    import json

    # Retry and escalated calls save 0 LLM tokens
    assert estimate_llm_tokens_saved(resolution="medium", is_retry=True) == (0, 0, 0)
    assert estimate_llm_tokens_saved(resolution="medium", escalated=True) == (0, 0, 0)
    saved_in, saved_out, saved_tot = estimate_llm_tokens_saved(
        resolution="medium", image_width=1440, image_height=900
    )
    assert saved_tot == saved_in + saved_out
    assert saved_tot > 1800

    log_file = tmp_path / "usage.jsonl"
    # Legacy rows: older run + latest run with low->medium retry 1s apart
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
    assert summary.all_time_savings.verifications == 2  # legacy retry inferred!
    assert summary.latest_run_savings.calls == 2
    assert summary.latest_run_savings.verifications == 1
    assert summary.latest_run_savings.decisions_input_tokens == 1115
    assert summary.latest_run_savings.est_llm_saved_tokens_direct == 1950
    assert summary.latest_run_savings.est_llm_saved_tokens_multiturn > 5000
    assert summary.latest_run_savings.est_net_cost_saved_usd > 0


def test_decision_model_env_override_and_dotenv(tmp_path: Path) -> None:
    from cua_decisions_mcp.config import load_config

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        '# comment\nCUA_DECISION_MODEL="gemini-decision-1"\nGEMINI_API_KEY=from-dotenv\n',
        encoding="utf-8",
    )

    with patch.dict("os.environ", {}, clear=True):
        cfg = load_config(dotenv_path=dotenv_file)
        assert cfg.decision_model == "gemini-decision-1"
        assert cfg.gemini_api_key == "from-dotenv"

    # Explicit environment variables take precedence over .env
    with patch.dict(
        "os.environ",
        {"CUA_DECISION_MODEL": "models/gemini-decision-2", "GEMINI_API_KEY": "from-env"},
        clear=True,
    ):
        cfg = load_config(dotenv_path=dotenv_file)
        assert cfg.decision_model == "gemini-decision-2"
        assert cfg.gemini_api_key == "from-env"


def test_decide_on_text_per_call_model_override_and_engine_cache() -> None:
    from cua_decisions_mcp import server

    mock_client = MagicMock()
    mock_client.decisions.create.return_value = _mock_decision_response(
        {"ok": SimpleNamespace(type="noul", noul=0.99, confidence=0.99)}, tokens=80
    )

    with (
        patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False),
        patch("cua_decisions_mcp.decision_engine.genai.Client", return_value=mock_client),
        patch("cua_decisions_mcp.decision_engine.record_decision_usage"),
    ):
        server._ENGINE = None
        res_default = decide_on_text(
            text="Window ready",
            questions={"ok": {"question": "Is window ready?"}},
        )
        assert res_default.model == "gemini-decision-2"
        assert mock_client.decisions.create.call_args.kwargs["model"] == "gemini-decision-2"

        res_override = decide_on_text(
            text="Window ready",
            questions={"ok": {"question": "Is window ready?"}},
            model="gemini-decision-1",
        )
        assert res_override.model == "gemini-decision-1"
        assert mock_client.decisions.create.call_args.kwargs["model"] == "gemini-decision-1"
        server._ENGINE = None
