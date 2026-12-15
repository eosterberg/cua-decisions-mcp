"""Minimal FastMCP stdio server wrapping the Gemini Decisions API (gemini-decision-2 / gemini-decision-1).

Designed to pair with `cua-driver`: `cua-driver` handles all macOS UI control and
writes screenshots to disk via `screenshot_out_file`, while this server evaluates
screenshots or AX text with the configured Decisions model (`CUA_DECISION_MODEL`,
default `gemini-decision-2`) so the main agent saves vision tokens and minimizes
LLM round-trips (including `run_and_decide` for 1-round execute + verify).
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import replace
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[assignment]

from .config import CuaConfig, load_config
from .decision_engine import (
    DecisionEngine,
    capture_window_screenshot,
    evaluate_answers,
    load_and_encode_image_with_size,
    resolve_target_window_info,
    run_cua_script,
)
from .models import DecisionResult, HealthCheckResult, RunAndDecideResult
from .usage_stats import default_usage_log_path, estimate_llm_tokens_saved

logger = logging.getLogger("cua_decisions_mcp.server")

mcp = MCPServer("cua-decisions-mcp")

_ENGINE: DecisionEngine | None = None


def configure_stderr_logging() -> None:
    """Route all logging to stderr so stdout remains clean for MCP JSON-RPC."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _get_engine(cfg: CuaConfig) -> DecisionEngine:
    global _ENGINE
    if _ENGINE is None or _ENGINE.config != cfg:
        _ENGINE = DecisionEngine(config=cfg)
    return _ENGINE


def _with_model_override(cfg: CuaConfig, model: str | None) -> CuaConfig:
    if not model or not model.strip():
        return cfg
    cleaned = model.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if not cleaned or cleaned == cfg.decision_model:
        return cfg
    return replace(cfg, decision_model=cleaned)


def _evaluate_image_file_with_retry(
    *,
    engine: DecisionEngine,
    cfg: CuaConfig,
    image_path: str,
    questions: dict[str, dict[str, Any]],
    resolution: Literal["low", "medium", "high"],
    text_context: str | None,
    expected_noul: dict[str, bool] | None,
    confidence_threshold: float,
    auto_retry_medium: bool,
    source_tool: str,
) -> tuple[bool, str | None, dict[str, Any], Literal["low", "medium", "high"], int, int, int]:
    """Evaluate a saved image file with optional in-place `medium` retry and accurate usage logging.

    Returns (passed, reason, answers, resolution_used, total_latency_ms, total_tokens, est_saved_tok).
    """
    jpeg_bytes, orig_w, orig_h = load_and_encode_image_with_size(
        image_path, resolution=resolution
    )
    img_size = (orig_w, orig_h)
    first_res = engine.evaluate_image(
        jpeg_bytes=jpeg_bytes,
        questions=questions,
        resolution=resolution,
        text_context=text_context,
        expected_noul=expected_noul,
        threshold=confidence_threshold,
        log_usage=False,
    )
    total_latency = first_res.latency_ms
    total_tokens = first_res.input_tokens
    resolution_used: Literal["low", "medium", "high"] = resolution
    final_res = first_res

    passed, has_uncertain, reason = evaluate_answers(
        first_res.answers, confidence_threshold, cfg
    )

    retry_res = None
    if not passed and has_uncertain and auto_retry_medium and resolution == "low":
        resolution_used = "medium"
        jpeg_medium, orig_w, orig_h = load_and_encode_image_with_size(
            image_path, resolution="medium"
        )
        img_size = (orig_w, orig_h)
        retry_res = engine.evaluate_image(
            jpeg_bytes=jpeg_medium,
            questions=questions,
            resolution="medium",
            text_context=text_context,
            expected_noul=expected_noul,
            threshold=confidence_threshold,
            log_usage=False,
        )
        final_res = retry_res
        total_latency += retry_res.latency_ms
        total_tokens += retry_res.input_tokens
        passed, _, reason = evaluate_answers(
            retry_res.answers, confidence_threshold, cfg
        )

    escalated = not passed
    engine.record_usage(
        resolution=resolution,
        questions=questions,
        latency_ms=first_res.latency_ms,
        input_tokens=first_res.input_tokens,
        is_retry=False,
        escalated=escalated,
        source_tool=source_tool,
        image_size=img_size,
    )
    if retry_res is not None:
        engine.record_usage(
            resolution="medium",
            questions=questions,
            latency_ms=retry_res.latency_ms,
            input_tokens=retry_res.input_tokens,
            is_retry=True,
            escalated=escalated,
            source_tool=source_tool,
            image_size=img_size,
        )

    _, _, est_saved = estimate_llm_tokens_saved(
        resolution=resolution_used,
        input_tokens=total_tokens,
        is_retry=False,
        escalated=escalated,
        image_width=orig_w,
        image_height=orig_h,
    )
    return passed, reason, final_res.answers, resolution_used, total_latency, total_tokens, est_saved


def _capture_and_evaluate(
    *,
    pid: int | None,
    window_id: int | None,
    app_name: str | None,
    window_title: str | None = None,
    questions: dict[str, dict[str, Any]],
    text_context: str | None,
    expected_noul: dict[str, bool] | None,
    resolution: Literal["low", "medium", "high"],
    confidence_threshold: float,
    auto_retry_medium: bool,
    out_file: str,
    source_tool: str,
    model: str | None = None,
) -> DecisionResult:
    """Resolve target window, capture once (at medium if low+auto_retry), and evaluate via Decisions API."""
    cfg = _with_model_override(load_config(), model)
    engine = _get_engine(cfg)
    captured_path_str: str | None = None
    total_capture_ms = 0
    resolved_pid = pid
    resolved_wid = window_id
    resolved_title: str | None = window_title

    try:
        resolved_pid, resolved_wid, looked_up_title = resolve_target_window_info(
            pid=pid,
            window_id=window_id,
            app_name=app_name,
            cua_driver_path=cfg.cua_driver_path,
        )
        if not resolved_title:
            resolved_title = looked_up_title
        # Single-capture optimization: when resolution="low" with auto_retry_medium=True,
        # capture once at "medium" (1440px) so a retry reuses the same JPEG with 0 extra capture time.
        capture_res: Literal["low", "medium", "high"] = (
            "medium" if (resolution == "low" and auto_retry_medium) else resolution
        )
        captured_path, cap_ms = capture_window_screenshot(
            pid=resolved_pid,
            window_id=resolved_wid,
            out_file=out_file,
            resolution=capture_res,
            cua_driver_path=cfg.cua_driver_path,
        )
        captured_path_str = str(captured_path)
        total_capture_ms = cap_ms

        (
            passed,
            reason,
            answers,
            resolution_used,
            total_latency,
            total_tokens,
            est_saved,
        ) = _evaluate_image_file_with_retry(
            engine=engine,
            cfg=cfg,
            image_path=captured_path_str,
            questions=questions,
            resolution=resolution,
            text_context=text_context,
            expected_noul=expected_noul,
            confidence_threshold=confidence_threshold,
            auto_retry_medium=auto_retry_medium,
            source_tool=source_tool,
        )
    except Exception as exc:
        logger.exception("%s failed", source_tool)
        return DecisionResult(
            passed=False,
            escalate_to_vision=True,
            escalation_reason=f"Capture/Decision error: {exc}",
            model=cfg.decision_model,
            resolution_used=resolution,
            capture_latency_ms=total_capture_ms,
            image_path=captured_path_str,
            pid=resolved_pid,
            window_id=resolved_wid,
            window_title=resolved_title,
        )

    return DecisionResult(
        passed=passed,
        escalate_to_vision=not passed,
        escalation_reason=reason,
        model=cfg.decision_model,
        answers=answers,
        resolution_used=resolution_used,
        latency_ms=total_latency,
        capture_latency_ms=total_capture_ms,
        input_tokens=total_tokens,
        estimated_llm_tokens_saved=est_saved,
        image_path=captured_path_str,
        pid=resolved_pid,
        window_id=resolved_wid,
        window_title=resolved_title,
    )


@mcp.tool()
def health_check() -> HealthCheckResult:
    """Kontrollera att GEMINI_API_KEY är satt och vilken Decisions-modell som används."""
    cfg = load_config()
    return HealthCheckResult(
        api_key_present=bool(cfg.gemini_api_key),
        model=cfg.decision_model,
        api_version=cfg.api_version,
        default_confidence_threshold=cfg.default_confidence_threshold,
        destructive_score_limit=cfg.destructive_score_limit,
        usage_log_path=str(default_usage_log_path()),
    )


@mcp.tool()
def run_and_decide(
    script: str,
    questions: dict[str, dict[str, Any]],
    app_name: str | None = None,
    pid: int | None = None,
    window_id: int | None = None,
    text_context: str | None = None,
    expected_noul: dict[str, bool] | None = None,
    resolution: Literal["low", "medium", "high"] = "low",
    confidence_threshold: float = 0.85,
    auto_retry_medium: bool = True,
    post_script_delay_ms: int = 150,
    max_calls: int = 100,
    timeout_ms: int = 30000,
    session: str | None = None,
    out_file: str = "/tmp/cua_decisions_capture.jpg",
    model: str | None = None,
) -> RunAndDecideResult:
    """Kör ett `cua-driver:run_script` (JavaScript) OCH verifiera resultatet visuellt med
    Gemini Decisions API (`CUA_DECISION_MODEL`, standard `gemini-decision-2`) i ETT enda MCP-anrop (1 LLM-runda totalt).

    Målfönstret för skärmdumpen löses automatiskt i följande ordning:
    1. Explicita `pid` + `window_id`-parametrar
    2. Returvärdet från scriptet (`{pid, window_id}` eller `{pid, windowId}` eller `{app_name}`)
    3. `app_name`-parametern (slår upp främsta synliga fönster via `list_windows`)

    Om scriptet misslyckas returneras `script_ok=False` + `script_error` direkt utan att bränna
    ett Decisions-anrop. Tips: använd `resolution="medium"` direkt vid verifiering av små textsträngar.
    """
    t0 = time.perf_counter()
    cfg = load_config()

    try:
        script_res = run_cua_script(
            script=script,
            max_calls=max_calls,
            timeout_ms=timeout_ms,
            session=session,
            cua_driver_path=cfg.cua_driver_path,
        )
    except Exception as exc:
        logger.exception("run_and_decide script execution error")
        return RunAndDecideResult(
            script_ok=False,
            script_error=str(exc),
            passed=False,
            escalate_to_vision=False,
            escalation_reason=f"Script execution error: {exc}",
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    if not script_res.ok:
        return RunAndDecideResult(
            script_ok=False,
            script_value=script_res.value,
            script_elapsed_ms=script_res.elapsed_ms,
            script_driver_calls=script_res.driver_calls,
            script_error=script_res.error,
            passed=False,
            escalate_to_vision=False,
            escalation_reason=f"Script failed: {script_res.error}",
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    # Extract target window info from script return value if not explicitly passed
    target_pid = pid
    target_wid = window_id
    target_app = app_name
    target_title: str | None = None
    if isinstance(script_res.value, dict):
        if target_pid is None and isinstance(script_res.value.get("pid"), int):
            target_pid = script_res.value["pid"]
        if target_wid is None:
            raw_wid = script_res.value.get("window_id")
            if raw_wid is None:
                raw_wid = script_res.value.get("windowId")
            if isinstance(raw_wid, int):
                target_wid = raw_wid
        if target_app is None:
            raw_app = script_res.value.get("app_name") or script_res.value.get("appName")
            if isinstance(raw_app, str) and raw_app.strip():
                target_app = raw_app.strip()
        raw_title = script_res.value.get("window_title") or script_res.value.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            target_title = raw_title.strip()

    if post_script_delay_ms > 0:
        time.sleep(min(post_script_delay_ms, 5000) / 1000.0)

    decision = _capture_and_evaluate(
        pid=target_pid,
        window_id=target_wid,
        app_name=target_app,
        window_title=target_title,
        questions=questions,
        text_context=text_context,
        expected_noul=expected_noul,
        resolution=resolution,
        confidence_threshold=confidence_threshold,
        auto_retry_medium=auto_retry_medium,
        out_file=out_file,
        source_tool="run_and_decide",
        model=model,
    )

    return RunAndDecideResult(
        script_ok=True,
        script_value=script_res.value,
        script_elapsed_ms=script_res.elapsed_ms,
        script_driver_calls=script_res.driver_calls,
        script_error=None,
        total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        **decision.model_dump(),
    )


@mcp.tool()
def capture_and_decide(
    questions: dict[str, dict[str, Any]],
    pid: int | None = None,
    window_id: int | None = None,
    app_name: str | None = None,
    text_context: str | None = None,
    expected_noul: dict[str, bool] | None = None,
    resolution: Literal["low", "medium", "high"] = "low",
    confidence_threshold: float = 0.85,
    auto_retry_medium: bool = True,
    out_file: str = "/tmp/cua_decisions_capture.jpg",
    model: str | None = None,
) -> DecisionResult:
    """Ta en fönsterskärmdump via `cua-driver` (i bakgrunden, `display_only=True`, utan att
    invalidera agentens `element_token`s) och utvärdera den direkt med Gemini Decisions API
    (`CUA_DECISION_MODEL`, standard `gemini-decision-2`) i ETT enda MCP-anrop.

    Ange antingen `(pid, window_id)` eller `app_name` (t.ex. `"Safari"`, `"Finder"`, `"TextEdit"`).
    Ställ flera frågor parallellt i `questions` (delad bild debiteras bara en gång):
    - Noul (ja/nej): `{"ok": {"question": "...", "expected": true}}` eller `{"modal": {"question": "...", "expected": false}}`
    - Choice: `{"pick": {"type": "choice", "instructions": "...", "criteria": {"a": "...", "z_other": "..."}}}`
    - Score: `{"risk": {"type": "score", "instructions": "...", "criteria": ["Safe", "Low", "High", "Irreversible"]}}`

    Om `escalate_to_vision=True` pekar `image_path` på den redan sparade skärmdumpen.
    """
    return _capture_and_evaluate(
        pid=pid,
        window_id=window_id,
        app_name=app_name,
        questions=questions,
        text_context=text_context,
        expected_noul=expected_noul,
        resolution=resolution,
        confidence_threshold=confidence_threshold,
        auto_retry_medium=auto_retry_medium,
        out_file=out_file,
        source_tool="capture_and_decide",
        model=model,
    )


@mcp.tool()
def decide_on_image(
    image_path: str,
    questions: dict[str, dict[str, Any]],
    text_context: str | None = None,
    expected_noul: dict[str, bool] | None = None,
    resolution: Literal["low", "medium", "high"] = "low",
    confidence_threshold: float = 0.85,
    auto_retry_medium: bool = True,
    model: str | None = None,
) -> DecisionResult:
    """Utvärdera en redan sparad skärmdump (t.ex. från cua-driver `screenshot_out_file`) med
    Gemini Decisions API (`CUA_DECISION_MODEL`, standard `gemini-decision-2`) utan att skicka bilden till huvudmodellen.

    Tips: Om du inte redan har skärmdumpen på disk, använd `capture_and_decide` eller
    `run_and_decide` i stället för att spara LLM-rundor.
    """
    cfg = _with_model_override(load_config(), model)
    engine = _get_engine(cfg)

    try:
        (
            passed,
            reason,
            answers,
            resolution_used,
            total_latency,
            total_tokens,
            est_saved,
        ) = _evaluate_image_file_with_retry(
            engine=engine,
            cfg=cfg,
            image_path=image_path,
            questions=questions,
            resolution=resolution,
            text_context=text_context,
            expected_noul=expected_noul,
            confidence_threshold=confidence_threshold,
            auto_retry_medium=auto_retry_medium,
            source_tool="decide_on_image",
        )
    except Exception as exc:
        logger.exception("decide_on_image failed")
        return DecisionResult(
            passed=False,
            escalate_to_vision=True,
            escalation_reason=f"Decision error: {exc}",
            model=cfg.decision_model,
            resolution_used=resolution,
            image_path=image_path,
        )

    return DecisionResult(
        passed=passed,
        escalate_to_vision=not passed,
        escalation_reason=reason,
        model=cfg.decision_model,
        answers=answers,
        resolution_used=resolution_used,
        latency_ms=total_latency,
        input_tokens=total_tokens,
        estimated_llm_tokens_saved=est_saved,
        image_path=image_path,
    )


@mcp.tool()
def decide_on_text(
    text: str,
    questions: dict[str, dict[str, Any]],
    expected_noul: dict[str, bool] | None = None,
    confidence_threshold: float = 0.85,
    model: str | None = None,
) -> DecisionResult:
    """Utvärdera text eller ett kompakt AX-träd från `cua-driver` med Gemini Decisions API
    (`CUA_DECISION_MODEL`, standard `gemini-decision-2`) utan skärmdump.

    Bra för att klassificera tillstånd (`noul`), välja alternativ (`choice`) eller riskbedöma (`score`).
    Exempel `score`: `{"risk": {"type": "score", "instructions": "Rate risk", "criteria": ["1: Safe", "2: Low", "3: Medium", "4: High", "5: Destructive"]}}`
    """
    cfg = _with_model_override(load_config(), model)
    engine = _get_engine(cfg)

    try:
        call_res = engine.evaluate_text(
            text=text,
            questions=questions,
            expected_noul=expected_noul,
            threshold=confidence_threshold,
            log_usage=False,
        )
        passed, _, reason = evaluate_answers(
            call_res.answers, confidence_threshold, cfg
        )
        escalated = not passed
        engine.record_usage(
            resolution="text",
            questions=questions,
            latency_ms=call_res.latency_ms,
            input_tokens=call_res.input_tokens,
            is_retry=False,
            escalated=escalated,
            source_tool="decide_on_text",
        )
        _, _, est_saved = estimate_llm_tokens_saved(
            resolution="text",
            input_tokens=call_res.input_tokens,
            is_retry=False,
            escalated=escalated,
        )
    except Exception as exc:
        logger.exception("decide_on_text failed")
        return DecisionResult(
            passed=False,
            escalate_to_vision=True,
            escalation_reason=f"Decision error: {exc}",
            model=cfg.decision_model,
            resolution_used="text",
        )

    return DecisionResult(
        passed=passed,
        escalate_to_vision=not passed,
        escalation_reason=reason,
        model=cfg.decision_model,
        answers=call_res.answers,
        resolution_used="text",
        latency_ms=call_res.latency_ms,
        input_tokens=call_res.input_tokens,
        estimated_llm_tokens_saved=est_saved,
    )


def main() -> None:
    """Entrypoint for `cua-decisions-mcp` over stdio."""
    configure_stderr_logging()
    logger.info("Starting Gemini Decisions API MCP server (with run_and_decide) on stdio")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
