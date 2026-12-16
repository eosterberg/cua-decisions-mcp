"""Async FastMCP stdio gateway pairing a persistent `cua-driver` MCP client with
the Gemini Decisions API (`gemini-decision-2`).

Key capabilities:
- Task-safe persistent `cua-driver mcp` stdio session (auto-resets on timeout/error)
- Native async `google-genai` (`client.aio.decisions.create`) with strict timeouts
- Fail-fast question validation (`noul` / `choice` / `score` only; maps `bool` -> `noul`)
- Ghost-window-resistant ranking + capture fallback across candidate windows
- Standalone `open_app` launching + `ui.*` lifecycle/form/exploration QuickJS prelude
- Compact Pydantic JSON responses + lightweight phase tracing (`debug.log`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from pydantic import Field

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[assignment]

from .config import CuaConfig, load_config
from .cua_client import CuaDriverClient
from .decision_engine import (
    CATCH_ALL_KEY,
    DecisionEngine,
    attempt_auto_recovery_async,
    capture_window_screenshot_async,
    evaluate_answers,
    evaluate_choice,
    launch_app_async,
    load_and_encode_image_with_size,
    open_url_async,
    resolve_candidate_windows_async,
    resolve_target_window_info_async,
    run_cua_script_async,
    trace_phase,
    validate_decision_questions,
)
from .models import (
    BatchDecisionResult,
    DecisionResult,
    FindAndActResult,
    HealthCheckResult,
    RunAndDecideResult,
)
from .usage_stats import default_usage_log_path, estimate_llm_tokens_saved

logger = logging.getLogger("cua_decisions_mcp.server")

SCRIPT_FIELD_DESC = (
    "QuickJS async body with auto-injected `ui.*` helpers. Elements from `app.query()` are "
    "plain objects (NOT Playwright locators): call `app.click(el.element_token)`, "
    "`app.setValue(el.element_token, val)`, `app.typeText(val, el.element_token)`, "
    "`ui.hotkey(winOrApp, ['cmd','w'])`, `await cua.sleep(ms)` (no setTimeout). "
    "Prefer `ui.fillForm(app, {'Label': 'val', 'Checkbox': true}, {submit: 'Submit'})` for forms "
    "and `ui.setDocText('TextEdit', text, {fresh: true})` for fresh document text."
)

QUESTIONS_FIELD_DESC = (
    "Closed-form Gemini Decisions questions ONLY: 'noul' (yes/no probability), "
    "'choice' (criteria dict), or 'score' (criteria list). NEVER use 'text' or 'extract' — "
    "return extracted strings from `script` instead, or pass null/None for AX-only runs. "
    "Prefer positively phrased 'noul' questions (e.g. 'Is the view free of error dialogs?') "
    "so default expected=true matches; for negative checks, you MUST set 'expected': false."
)

OPEN_URL_FIELD_DESC = (
    "Optional URL or local file path to open before running `script`. "
    "Omit on retries if the page/tab is already open to avoid opening duplicate tabs."
)

_OPEN_URL_DEDUP_TTL_S = 60.0
_RECENT_OPENED_URLS: dict[tuple[str, str], float] = {}

SERVER_INSTRUCTIONS = (
    "Fast macOS CUA + Gemini Decisions gateway. Use `run_and_decide` for 1-turn execute+verify "
    "(auto-injects `ui.*`: frontWindow, windows, runningApps, pageOutline, fillForm, open, hotkey, "
    "closeWindow, closeAllWindows, quitApp, chromeTabs, closeChromeTabs, dismissDialogs, clickSeq, "
    "setDocText, webHeadings, finderItems, text; supports standalone `open_app` or `open_url`). "
    "IMPORTANT: `questions` ONLY supports 'noul' (yes/no), 'choice' (criteria dict), or 'score' "
    "(criteria list) — NEVER free-text ('text'/'extract'). To inspect or extract text from a page, "
    "return it from `script` (e.g. `ui.pageOutline(app)`). For multi-field forms, use "
    "`await ui.fillForm(app, { 'Label': 'value', 'Checkbox': true }, { submit: 'Submit' })` "
    "to avoid stale element_tokens. Omit `open_url` on retries if the tab is already open."
)

_INTENT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "onto",
    "click", "press", "tap", "select", "choose", "pick", "button", "item",
    "element", "window", "app", "application", "please", "want", "need",
})


def _extract_intent_keywords(intent: str) -> list[str]:
    """Extract informative lowercase keywords from a `find_and_act` intent string."""
    tokens = re.findall(r"[a-zA-Z0-9åäöÅÄÖ]+", intent.lower())
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in _INTENT_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out[:12]


_ENGINE: DecisionEngine | None = None
_CUA_CLIENT: CuaDriverClient | None = None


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


def _get_cua_client(cfg: CuaConfig) -> CuaDriverClient:
    global _CUA_CLIENT
    if _CUA_CLIENT is None or _CUA_CLIENT.cua_driver_path != cfg.cua_driver_path:
        _CUA_CLIENT = CuaDriverClient(
            cua_driver_path=cfg.cua_driver_path,
            enable_persistent=cfg.persistent_cua_mcp,
        )
    return _CUA_CLIENT


@asynccontextmanager
async def _server_lifespan(_server: Any) -> AsyncIterator[None]:
    """Pre-warm persistent `cua-driver` MCP connection and `genai.Client` on startup."""
    cfg = load_config()
    engine = _get_engine(cfg)
    cua_client = _get_cua_client(cfg)
    try:
        engine.warmup()
    except Exception as exc:
        logger.debug("DecisionEngine warmup skipped: %s", exc)
    try:
        await cua_client.start()
    except Exception as exc:
        logger.debug("CuaDriverClient warmup skipped: %s", exc)
    try:
        yield
    finally:
        await cua_client.close()


mcp = MCPServer(
    "cua-decisions-mcp",
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_server_lifespan,
)


def _load_frame_pair(
    image_path: str,
    before_image_path: str | None,
    resolution: Literal["low", "medium", "high"],
) -> tuple[bytes, bytes | None, int, int]:
    """Load and encode the target image (and optional before-image) at `resolution`."""
    jpeg_bytes, orig_w, orig_h = load_and_encode_image_with_size(
        image_path, resolution=resolution
    )
    before_bytes: bytes | None = None
    if before_image_path:
        before_bytes, _, _ = load_and_encode_image_with_size(
            before_image_path, resolution=resolution
        )
    return jpeg_bytes, before_bytes, orig_w, orig_h


async def _evaluate_image_file_with_retry_async(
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
    before_image_path: str | None = None,
) -> tuple[bool, str | None, dict[str, Any], Literal["low", "medium", "high"], int, int, int]:
    """Evaluate a saved image file (or before/after pair) asynchronously with optional `medium` retry."""
    jpeg_bytes, before_bytes, orig_w, orig_h = await asyncio.to_thread(
        _load_frame_pair, image_path, before_image_path, resolution
    )
    img_size = (orig_w, orig_h)
    image_count = 2 if before_image_path else 1
    first_res = await engine.evaluate_image_async(
        jpeg_bytes=jpeg_bytes,
        questions=questions,
        resolution=resolution,
        text_context=text_context,
        expected_noul=expected_noul,
        threshold=confidence_threshold,
        log_usage=False,
        before_jpeg_bytes=before_bytes,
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
        jpeg_medium, before_medium, orig_w, orig_h = await asyncio.to_thread(
            _load_frame_pair, image_path, before_image_path, "medium"
        )
        img_size = (orig_w, orig_h)
        retry_res = await engine.evaluate_image_async(
            jpeg_bytes=jpeg_medium,
            questions=questions,
            resolution="medium",
            text_context=text_context,
            expected_noul=expected_noul,
            threshold=confidence_threshold,
            log_usage=False,
            before_jpeg_bytes=before_medium,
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
        image_count=image_count,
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
            image_count=image_count,
        )

    _, _, est_saved = estimate_llm_tokens_saved(
        resolution=resolution_used,
        input_tokens=total_tokens,
        is_retry=False,
        escalated=escalated,
        image_width=orig_w,
        image_height=orig_h,
        image_count=image_count,
    )
    return passed, reason, final_res.answers, resolution_used, total_latency, total_tokens, est_saved


async def _capture_with_ghost_fallback_async(
    *,
    cua_client: CuaDriverClient,
    pid: int,
    window_id: int,
    app_name: str | None,
    window_title: str | None,
    out_file: str,
    resolution: Literal["low", "medium", "high"],
    trace_id: str | None = None,
) -> tuple[Any, int, int, int, str | None]:
    """Capture `(pid, window_id)` with 1-step fallback to the next ranked candidate window
    if macOS returns an unresolvable/ghost AX window error.
    """
    try:
        path, cap_ms = await capture_window_screenshot_async(
            client=cua_client,
            pid=pid,
            window_id=window_id,
            out_file=out_file,
            resolution=resolution,
        )
        return path, cap_ms, pid, window_id, window_title
    except Exception as first_exc:
        if trace_id:
            trace_phase(
                trace_id,
                "capture_primary_failed",
                pid=pid,
                wid=window_id,
                err=str(first_exc)[:160],
            )
        try:
            candidates = await resolve_candidate_windows_async(
                client=cua_client,
                pid=pid,
                app_name=app_name,
            )
        except Exception:
            raise first_exc from None

        for cand_pid, cand_wid, cand_title in candidates:
            if cand_pid == pid and cand_wid == window_id:
                continue
            try:
                path, cap_ms = await capture_window_screenshot_async(
                    client=cua_client,
                    pid=cand_pid,
                    window_id=cand_wid,
                    out_file=out_file,
                    resolution=resolution,
                )
                if trace_id:
                    trace_phase(
                        trace_id,
                        "capture_fallback_ok",
                        pid=cand_pid,
                        wid=cand_wid,
                        title=cand_title,
                        ms=cap_ms,
                    )
                return path, cap_ms, cand_pid, cand_wid, cand_title
            except Exception:
                continue

        raise first_exc from None


async def _capture_and_evaluate_async(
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
    before_image_path: str | None = None,
    prior_capture_ms: int = 0,
    trace_id: str | None = None,
) -> DecisionResult:
    """Resolve target window, capture once over persistent cua-driver, and evaluate asynchronously."""
    cfg = load_config()
    try:
        validate_decision_questions(questions)
    except ValueError as exc:
        return DecisionResult(
            passed=False,
            escalate_to_vision=False,
            escalation_reason=f"Invalid questions schema: {exc}",
            model=cfg.decision_model,
            resolution_used=resolution,
        )

    engine = _get_engine(cfg)
    cua_client = _get_cua_client(cfg)
    captured_path_str: str | None = None
    total_capture_ms = prior_capture_ms
    resolved_pid = pid
    resolved_wid = window_id
    resolved_title: str | None = window_title

    try:
        resolved_pid, resolved_wid, looked_up_title = await resolve_target_window_info_async(
            client=cua_client,
            pid=pid,
            window_id=window_id,
            app_name=app_name,
        )
        if not resolved_title:
            resolved_title = looked_up_title
        capture_res: Literal["low", "medium", "high"] = (
            "medium" if (resolution == "low" and auto_retry_medium) else resolution
        )
        (
            captured_path,
            cap_ms,
            resolved_pid,
            resolved_wid,
            resolved_title,
        ) = await _capture_with_ghost_fallback_async(
            cua_client=cua_client,
            pid=resolved_pid,
            window_id=resolved_wid,
            app_name=app_name,
            window_title=resolved_title,
            out_file=out_file,
            resolution=capture_res,
            trace_id=trace_id,
        )
        captured_path_str = str(captured_path)
        total_capture_ms = prior_capture_ms + cap_ms
        if trace_id:
            trace_phase(
                trace_id,
                "capture_done",
                pid=resolved_pid,
                wid=resolved_wid,
                title=resolved_title,
                ms=cap_ms,
            )

        (
            passed,
            reason,
            answers,
            resolution_used,
            total_latency,
            total_tokens,
            est_saved,
        ) = await _evaluate_image_file_with_retry_async(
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
            before_image_path=before_image_path,
        )
        if trace_id:
            trace_phase(
                trace_id,
                "decisions_done",
                passed=passed,
                res=resolution_used,
                ms=total_latency,
                tok=total_tokens,
            )
    except Exception as exc:
        logger.exception("%s failed", source_tool)
        if trace_id:
            trace_phase(trace_id, "capture_or_decision_error", err=str(exc)[:200])
        return DecisionResult(
            passed=False,
            escalate_to_vision=True,
            escalation_reason=f"Capture/Decision error: {exc}",
            model=cfg.decision_model,
            resolution_used=resolution,
            capture_latency_ms=total_capture_ms,
            image_path=captured_path_str,
            before_image_path=before_image_path,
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
        before_image_path=before_image_path,
        pid=resolved_pid,
        window_id=resolved_wid,
        window_title=resolved_title,
    )


@mcp.tool()
async def health_check() -> HealthCheckResult:
    """Check GEMINI_API_KEY, Decisions model, persistent cua-driver status, and thresholds."""
    cfg = load_config()
    cua_client = _get_cua_client(cfg)
    return HealthCheckResult(
        api_key_present=bool(cfg.gemini_api_key),
        model=cfg.decision_model,
        api_version=cfg.api_version,
        default_confidence_threshold=cfg.default_confidence_threshold,
        destructive_score_limit=cfg.destructive_score_limit,
        usage_log_path=str(default_usage_log_path()),
        persistent_cua_driver=cua_client.is_connected,
    )


async def _run_and_decide_impl(
    *,
    trace_id: str,
    t0: float,
    cfg: CuaConfig,
    script: str,
    questions: dict[str, dict[str, Any]] | None,
    app_name: str | None,
    pid: int | None,
    window_id: int | None,
    open_url: str | None,
    open_app: str | None,
    open_wait_ms: int,
    text_context: str | None,
    expected_noul: dict[str, bool] | None,
    resolution: Literal["low", "medium", "high"],
    confidence_threshold: float,
    auto_retry_medium: bool,
    post_script_delay_ms: int,
    max_calls: int,
    timeout_ms: int,
    session: str | None,
    out_file: str,
    capture_before: bool,
    before_out_file: str,
    guardrail: bool,
    guardrail_description: str | None,
    auto_recover: bool,
    inject_prelude: bool,
) -> RunAndDecideResult:
    engine = _get_engine(cfg)
    cua_client = _get_cua_client(cfg)
    before_image_path: str | None = None
    prior_capture_ms = 0
    guardrail_score: float | None = None

    # 1. Optional inline safety guardrail (0 extra LLM turns!)
    if guardrail:
        if guardrail_description:
            action_desc = guardrail_description
        elif open_url or open_app:
            action_desc = f"open_url={open_url!r} open_app={open_app!r}\nscript:\n{script}"
        else:
            action_desc = f"script:\n{script}"
        try:
            g_res = await engine.evaluate_guardrail_async(action_desc)
            guardrail_score = g_res.score
            trace_phase(trace_id, "guardrail_done", safe=g_res.safe, score=g_res.score, ms=g_res.latency_ms)
            if not g_res.safe:
                return RunAndDecideResult(
                    script_ok=False,
                    passed=False,
                    escalate_to_vision=False,
                    escalation_reason=f"Blocked by guardrail: {g_res.reason}",
                    model=cfg.decision_model,
                    resolution_used="text",
                    latency_ms=g_res.latency_ms,
                    input_tokens=g_res.input_tokens,
                    guardrail_blocked=True,
                    guardrail_score=g_res.score,
                    total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
        except Exception as exc:
            logger.exception("run_and_decide guardrail check error")
            trace_phase(trace_id, "guardrail_error", err=str(exc)[:160])
            return RunAndDecideResult(
                script_ok=False,
                passed=False,
                escalate_to_vision=False,
                escalation_reason=f"Guardrail error: {exc}",
                guardrail_blocked=True,
                total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

    # 2. Optional pre-step URL/path or standalone app launch (eliminates separate LLM turn)
    if open_url and open_url.strip():
        try:
            url_clean = open_url.strip()
            target_open_app = open_app or app_name
            dedup_key = (url_clean, (target_open_app or "").strip().lower())
            recently_opened = (
                time.monotonic() - _RECENT_OPENED_URLS.get(dedup_key, -1e9)
            ) < _OPEN_URL_DEDUP_TTL_S
            skip_open = False
            if recently_opened and target_open_app:
                try:
                    skip_open = bool(
                        await resolve_candidate_windows_async(
                            client=cua_client,
                            app_name=target_open_app,
                        )
                    )
                except Exception:
                    skip_open = False
            if skip_open:
                trace_phase(trace_id, "open_url_reused", url=url_clean[:80], app=target_open_app)
            else:
                open_ms = await open_url_async(
                    url_clean,
                    app=target_open_app,
                    client=cua_client,
                    wait_ms=open_wait_ms,
                )
                _RECENT_OPENED_URLS[dedup_key] = time.monotonic()
                trace_phase(trace_id, "open_url_done", url=url_clean[:80], ms=open_ms)
        except Exception as exc:
            trace_phase(trace_id, "open_url_error", err=str(exc)[:160])
            return RunAndDecideResult(
                script_ok=False,
                script_error=str(exc),
                passed=False,
                escalate_to_vision=False,
                escalation_reason=f"open_url failed: {exc}",
                guardrail_score=guardrail_score,
                total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )
    elif open_app and open_app.strip():
        try:
            launch_ms = await launch_app_async(
                open_app.strip(),
                client=cua_client,
                wait_ms=open_wait_ms,
            )
            trace_phase(trace_id, "open_app_done", app=open_app.strip(), ms=launch_ms)
        except Exception as exc:
            trace_phase(trace_id, "open_app_error", err=str(exc)[:160])
            return RunAndDecideResult(
                script_ok=False,
                script_error=str(exc),
                passed=False,
                escalate_to_vision=False,
                escalation_reason=f"open_app failed: {exc}",
                guardrail_score=guardrail_score,
                total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

    # 3. Optional BEFORE screenshot for stateless visual diff
    if capture_before and questions:
        if pid is not None or window_id is not None or (app_name and app_name.strip()):
            try:
                pre_pid, pre_wid, _ = await resolve_target_window_info_async(
                    client=cua_client,
                    pid=pid,
                    window_id=window_id,
                    app_name=app_name,
                )
                capture_res: Literal["low", "medium", "high"] = (
                    "medium" if (resolution == "low" and auto_retry_medium) else resolution
                )
                before_path, prior_capture_ms = await capture_window_screenshot_async(
                    client=cua_client,
                    pid=pre_pid,
                    window_id=pre_wid,
                    out_file=before_out_file,
                    resolution=capture_res,
                )
                before_image_path = str(before_path)
                trace_phase(trace_id, "capture_before_done", pid=pre_pid, wid=pre_wid, ms=prior_capture_ms)
            except Exception as exc:
                logger.warning(
                    "capture_before skipped (continuing with after-only verification): %s",
                    exc,
                )
                before_image_path = None
                prior_capture_ms = 0

    # 4. Run JS script over persistent cua-driver MCP client
    try:
        script_res = await run_cua_script_async(
            script=script,
            client=cua_client,
            max_calls=max_calls,
            timeout_ms=timeout_ms,
            session=session,
            inject_prelude=inject_prelude,
        )
        trace_phase(
            trace_id,
            "script_done",
            ok=script_res.ok,
            ms=script_res.elapsed_ms,
            calls=script_res.driver_calls,
            err=(script_res.error[:350] if script_res.error else None),
        )
    except Exception as exc:
        logger.exception("run_and_decide script execution error")
        trace_phase(trace_id, "script_exception", err=str(exc)[:240])
        return RunAndDecideResult(
            script_ok=False,
            script_error=str(exc),
            passed=False,
            escalate_to_vision=False,
            escalation_reason=f"Script execution error: {exc}",
            capture_latency_ms=prior_capture_ms,
            before_image_path=before_image_path,
            guardrail_score=guardrail_score,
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
            capture_latency_ms=prior_capture_ms,
            before_image_path=before_image_path,
            guardrail_score=guardrail_score,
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

    if target_app is None and open_app and open_app.strip():
        target_app = open_app.strip()

    # 5. Fast-path: no visual verification requested (AX-only / extraction run)
    if not questions:
        return RunAndDecideResult(
            script_ok=True,
            script_value=script_res.value,
            script_elapsed_ms=script_res.elapsed_ms,
            script_driver_calls=script_res.driver_calls,
            passed=True,
            escalate_to_vision=False,
            model=cfg.decision_model,
            resolution_used="none",
            pid=target_pid,
            window_id=target_wid,
            window_title=target_title,
            guardrail_score=guardrail_score,
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    if post_script_delay_ms > 0:
        await asyncio.sleep(min(post_script_delay_ms, 5000) / 1000.0)

    # 6. Capture + Visual Decisions verification
    decision = await _capture_and_evaluate_async(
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
        before_image_path=before_image_path,
        prior_capture_ms=prior_capture_ms,
        trace_id=trace_id,
    )

    # 7. Optional 1-step Decisions-guided self-healing micro-loop
    recovered = False
    recovery_action: str | None = None
    if (
        auto_recover
        and not decision.passed
        and decision.pid is not None
        and decision.window_id is not None
    ):
        try:
            acted, chosen_label = await attempt_auto_recovery_async(
                cua_client=cua_client,
                engine=engine,
                cfg=cfg,
                pid=decision.pid,
                window_id=decision.window_id,
                failure_reason=decision.escalation_reason or "verification failed",
                confidence_threshold=confidence_threshold,
                session=session,
            )
            if acted and chosen_label:
                recovery_action = f"clicked '{chosen_label}'"
                trace_phase(trace_id, "auto_recover_acted", action=recovery_action)
                recheck = await _capture_and_evaluate_async(
                    pid=decision.pid,
                    window_id=decision.window_id,
                    app_name=target_app,
                    window_title=decision.window_title,
                    questions=questions,
                    text_context=text_context,
                    expected_noul=expected_noul,
                    resolution=resolution,
                    confidence_threshold=confidence_threshold,
                    auto_retry_medium=auto_retry_medium,
                    out_file=out_file,
                    source_tool="run_and_decide:recheck",
                    before_image_path=before_image_path,
                    prior_capture_ms=decision.capture_latency_ms,
                    trace_id=trace_id,
                )
                decision = recheck
                recovered = recheck.passed
        except Exception as exc:
            logger.warning("auto_recover failed cleanly: %s", exc)

    return RunAndDecideResult.from_decision(
        decision,
        script_ok=True,
        script_value=script_res.value,
        script_elapsed_ms=script_res.elapsed_ms,
        script_driver_calls=script_res.driver_calls,
        script_error=None,
        guardrail_score=guardrail_score,
        recovered=recovered,
        recovery_action=recovery_action,
        total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )


@mcp.tool()
async def run_and_decide(
    script: Annotated[str, Field(description=SCRIPT_FIELD_DESC)],
    questions: Annotated[dict[str, dict[str, Any]] | None, Field(description=QUESTIONS_FIELD_DESC)] = None,
    app_name: str | None = None,
    pid: int | None = None,
    window_id: int | None = None,
    open_url: Annotated[str | None, Field(description=OPEN_URL_FIELD_DESC)] = None,
    open_app: str | None = None,
    open_wait_ms: int = 350,
    text_context: str | None = None,
    expected_noul: dict[str, bool] | None = None,
    resolution: Literal["low", "medium", "high"] = "low",
    confidence_threshold: float = 0.85,
    auto_retry_medium: bool = True,
    post_script_delay_ms: int = 50,
    max_calls: int = 100,
    timeout_ms: int = 30000,
    session: str | None = None,
    out_file: str = "/tmp/cua_decisions_capture.jpg",
    capture_before: bool = False,
    before_out_file: str = "/tmp/cua_decisions_before.jpg",
    guardrail: bool = False,
    guardrail_description: str | None = None,
    auto_recover: bool = False,
    inject_prelude: bool = True,
) -> RunAndDecideResult:
    """Execute a `cua-driver` JS `script` (+ optional `open_app`/`open_url`, inline `guardrail`,
    `auto_recover`, and `gemini-decision-2` visual verification) in ONE MCP call.

    Auto-injected `ui.*` helpers inside `script`:
    - Windows & apps: `ui.frontWindow(appOrPid)`, `ui.windows(appOrPid)`, `ui.runningApps(pat?)`, `ui.open(app, url?)`
    - Lifecycle & tabs: `ui.hotkey(target, keys)`, `ui.closeWindow(win, {discard?})`, `ui.closeAllWindows(app, {discard?})`, `ui.quitApp(app, {discardUnsaved?})`, `ui.chromeTabs()`, `ui.closeChromeTabs(pat)`
    - Forms & UI: `ui.fillForm(app, { 'Label': 'val', 'Check': true }, { submit?: 'Save' })` (stale-token-safe!), `ui.pageOutline(app)`, `ui.text(el)`, `ui.dismissDialogs(app, rx?)`, `ui.clickSeq(app, seq)`, `ui.setDocText(app, text)`, `ui.webHeadings(app)`, `ui.finderItems(app)`

    `questions` schema (ONLY closed-form types — NO free-text `'text'`/`'extract'`):
    - Noul (yes/no): `{"ok": {"question": "Is X visible?", "expected": true}}` (or `type: "noul"`)
    - Choice: `{"pick": {"type": "choice", "instructions": "...", "criteria": {"a": "...", "z_other": "None"}}}`
    - Score: `{"risk": {"type": "score", "instructions": "...", "criteria": ["1: Safe", ..., "5: Destructive"]}}`
    - Omit `questions` (`None`) for AX-only extraction/exploration (e.g. `ui.pageOutline(app)`). `open_app` works standalone or with `open_url`.
    """
    t0 = time.perf_counter()
    cfg = load_config()
    trace_id = f"rad-{uuid.uuid4().hex[:8]}"

    # Fail fast on invalid question schemas BEFORE running open_url/open_app or script side effects
    if questions is not None:
        try:
            questions = validate_decision_questions(questions)
        except ValueError as exc:
            trace_phase(trace_id, "invalid_questions", err=str(exc)[:180])
            return RunAndDecideResult(
                script_ok=False,
                passed=False,
                escalate_to_vision=False,
                escalation_reason=f"Invalid questions schema: {exc}",
                model=cfg.decision_model,
                resolution_used="none",
                total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

    trace_phase(
        trace_id,
        "start",
        open_url=(open_url[:80] if open_url else None),
        app=(app_name or open_app),
        has_q=bool(questions),
    )
    total_timeout_s = max(float(cfg.run_and_decide_timeout_s), (timeout_ms / 1000.0) + 20.0)

    try:
        res = await asyncio.wait_for(
            _run_and_decide_impl(
                trace_id=trace_id,
                t0=t0,
                cfg=cfg,
                script=script,
                questions=questions,
                app_name=app_name,
                pid=pid,
                window_id=window_id,
                open_url=open_url,
                open_app=open_app,
                open_wait_ms=open_wait_ms,
                text_context=text_context,
                expected_noul=expected_noul,
                resolution=resolution,
                confidence_threshold=confidence_threshold,
                auto_retry_medium=auto_retry_medium,
                post_script_delay_ms=post_script_delay_ms,
                max_calls=max_calls,
                timeout_ms=timeout_ms,
                session=session,
                out_file=out_file,
                capture_before=capture_before,
                before_out_file=before_out_file,
                guardrail=guardrail,
                guardrail_description=guardrail_description,
                auto_recover=auto_recover,
                inject_prelude=inject_prelude,
            ),
            timeout=total_timeout_s,
        )
        done_reason = (
            res.escalation_reason[:240]
            if (not res.passed and res.escalation_reason and not res.script_error)
            else None
        )
        trace_phase(
            trace_id,
            "done",
            ok=res.script_ok,
            passed=res.passed,
            ms=res.total_elapsed_ms,
            reason=done_reason,
        )
        return res
    except asyncio.TimeoutError:
        elapsed = int((time.perf_counter() - t0) * 1000)
        trace_phase(trace_id, "total_timeout", timeout_s=total_timeout_s, ms=elapsed)
        return RunAndDecideResult(
            script_ok=False,
            script_error=f"run_and_decide exceeded total timeout of {total_timeout_s:.1f}s.",
            passed=False,
            escalate_to_vision=True,
            escalation_reason=(
                f"run_and_decide timed out after {total_timeout_s:.1f}s "
                "(check ~/.local/share/cua-decisions-mcp/debug.log for the stalled phase)."
            ),
            model=cfg.decision_model,
            resolution_used="none",
            total_elapsed_ms=elapsed,
        )


@mcp.tool()
async def find_and_act(
    intent: str,
    app_name: str | None = None,
    pid: int | None = None,
    window_id: int | None = None,
    action: Literal["click", "double_click", "set_value", "type_text"] = "click",
    value: str | None = None,
    role: str | None = None,
    max_candidates: int = 20,
    confidence_threshold: float = 0.85,
    verify_questions: Annotated[dict[str, dict[str, Any]] | None, Field(description=QUESTIONS_FIELD_DESC)] = None,
    resolution: Literal["low", "medium", "high"] = "low",
    session: str | None = None,
) -> FindAndActResult:
    """1-turn AX-choice element grounding + action (+ optional visual verification).

    Queries compact AX elements in the target window, lets `gemini-decision-2` (`choice`)
    select the exact `element_token` matching `intent` (0 AX tokens in main LLM), and
    executes the action immediately if confidence & margin pass.
    """
    t0 = time.perf_counter()
    cfg = load_config()
    trace_id = f"faa-{uuid.uuid4().hex[:8]}"
    if verify_questions is not None:
        try:
            verify_questions = validate_decision_questions(verify_questions)
        except ValueError as exc:
            trace_phase(trace_id, "invalid_questions", err=str(exc)[:180])
            return FindAndActResult(
                acted=False,
                passed=False,
                escalate_to_vision=False,
                reason=f"Invalid verify_questions schema: {exc}",
                total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

    engine = _get_engine(cfg)
    cua_client = _get_cua_client(cfg)

    try:
        r_pid, r_wid, r_title = await resolve_target_window_info_async(
            client=cua_client, pid=pid, window_id=window_id, app_name=app_name
        )
    except Exception as exc:
        trace_phase(trace_id, "window_error", err=str(exc)[:200])
        return FindAndActResult(
            acted=False,
            passed=False,
            escalate_to_vision=True,
            reason=f"Target window error: {exc}",
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    role_filter = role or ("textfield" if action in ("set_value", "type_text") else "button")
    intent_kws = _extract_intent_keywords(intent)
    enrich_tabs = role_filter.lower() in ("button", "axbutton") and bool(
        re.search(r"\b(tab|flik|close|stäng)\b", intent, re.IGNORECASE)
    )
    cap = int(max(1, min(max_candidates, 30)))
    tabs_expr = 'await app.query({ role: "radiobutton" })' if enrich_tabs else "[]"
    probe_script = (
        f"const app = await cua.getApp({{ pid: {int(r_pid)}, windowId: {int(r_wid)} }});\n"
        f"const els = await app.query({{ role: {json.dumps(role_filter)} }});\n"
        f"const kws = {json.dumps(intent_kws)};\n"
        f"const tabs = {tabs_expr};\n"
        "const findTabFor = (f) => {\n"
        "  if (!f || !tabs || !tabs.length) return '';\n"
        "  const cx = f.x + (f.w || 0) / 2, cy = f.y + (f.h || 0) / 2;\n"
        "  const hit = tabs.find(t => t && t.frame && cx >= t.frame.x - 4 && cx <= t.frame.x + t.frame.w + 4 && cy >= t.frame.y - 4 && cy <= t.frame.y + t.frame.h + 4);\n"
        "  return hit ? ui.text(hit) : '';\n"
        "};\n"
        "const raw = [], labelCounts = {};\n"
        "for (let i = 0; i < (els || []).length; i++) {\n"
        "  const el = els[i];\n"
        "  if (!el || !el.element_token) continue;\n"
        "  let lbl = ui.text(el) || el.role || 'unnamed';\n"
        "  const tabTitle = findTabFor(el.frame);\n"
        "  if (tabTitle) lbl = lbl + ' (tab: ' + tabTitle + ')';\n"
        "  const low = lbl.toLowerCase();\n"
        "  let score = 0;\n"
        "  for (const kw of kws) {\n"
        "    if (low.includes(kw)) score += (low === kw ? 3 : 2);\n"
        "  }\n"
        "  if (tabTitle && score > 0) score += 2;\n"
        "  raw.push({ token: el.element_token, label: lbl, role: el.role || '', frame: el.frame || null, score, idx: i });\n"
        "}\n"
        "raw.sort((a, b) => (b.score - a.score) || (a.idx - b.idx));\n"
        "const out = [], seen = new Set();\n"
        "for (const item of raw) {\n"
        "  let lbl = item.label;\n"
        "  let key = item.role + ':' + lbl;\n"
        "  if (seen.has(key)) {\n"
        "    if (item.score > 0 && item.frame && (labelCounts[key] || 0) < 3) {\n"
        "      labelCounts[key] = (labelCounts[key] || 0) + 1;\n"
        "      lbl = lbl + ' @(' + Math.round(item.frame.x) + ',' + Math.round(item.frame.y) + ')';\n"
        "      key = item.role + ':' + lbl;\n"
        "    } else {\n"
        "      continue;\n"
        "    }\n"
        "  }\n"
        "  seen.add(key);\n"
        "  out.push({ token: item.token, label: lbl, role: item.role });\n"
        f"  if (out.length >= {cap}) break;\n"
        "}\n"
        "return out;"
    )
    eff_session = session if session else (None if cua_client.is_connected else f"_decisions_act_{int(time.time() * 1000)}")
    probe = await run_cua_script_async(
        script=probe_script,
        client=cua_client,
        max_calls=10,
        timeout_ms=8000,
        session=eff_session,
        inject_prelude=True,
    )
    if not probe.ok or not isinstance(probe.value, list) or not probe.value:
        trace_phase(
            trace_id,
            "probe_failed",
            role=role_filter,
            err=(probe.error[:350] if probe.error else "no_candidates"),
        )
        return FindAndActResult(
            acted=False,
            passed=False,
            escalate_to_vision=True,
            reason=probe.error or f"No matching AX elements found for role='{role_filter}'.",
            pid=r_pid,
            window_id=r_wid,
            window_title=r_title,
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    candidates = [
        c for c in probe.value if isinstance(c, dict) and c.get("token")
    ]
    criteria = {
        f"e{i:02d}": f"[{c.get('role', '')}] {c.get('label', '')}"
        for i, c in enumerate(candidates)
    }
    criteria[CATCH_ALL_KEY] = "None of the listed UI elements matches the user's intent."
    ax_list = "\n".join(f"- {k}: {v}" for k, v in criteria.items() if k != CATCH_ALL_KEY)

    choice_q = {
        "pick": {
            "type": "choice",
            "instructions": f"Select the exact UI element to {action} for intent: {intent}",
            "criteria": criteria,
        }
    }
    dec = await engine.evaluate_text_async(
        text=f"Window: {r_title or app_name or r_pid}\nElements:\n{ax_list}",
        questions=choice_q,
        threshold=confidence_threshold,
        log_usage=True,
        source_tool="find_and_act",
    )
    ans = dec.answers.get("pick")
    ev = evaluate_choice(
        choice=(ans.choice if ans else CATCH_ALL_KEY) or CATCH_ALL_KEY,
        confidence=ans.confidence if ans else 0.0,
        probabilities=(ans.probabilities or {}) if ans else {},
        threshold=confidence_threshold,
        margin_threshold=cfg.choice_margin_threshold,
    )
    if not ev.accepted:
        return FindAndActResult(
            acted=False,
            passed=False,
            escalate_to_vision=True,
            choice_confidence=ev.confidence,
            reason=ev.reason,
            candidates=[f"{c.get('role', '')}:{c.get('label', '')}" for c in candidates[:10]],
            pid=r_pid,
            window_id=r_wid,
            window_title=r_title,
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    idx = int(ev.choice[1:])
    chosen = candidates[idx]
    tok_js = json.dumps(chosen["token"])
    val_js = json.dumps(value or "")
    if action == "click":
        act_line = f"await app.click({tok_js});"
    elif action == "double_click":
        act_line = f"await app.doubleClick({tok_js});"
    elif action == "set_value":
        act_line = f"await app.setValue({tok_js}, {val_js});"
    else:
        act_line = f"await app.typeText({val_js}, {tok_js});"

    act_script = (
        f"const app = await cua.getApp({{ pid: {int(r_pid)}, windowId: {int(r_wid)} }});\n"
        f"{act_line}\n"
        "return true;"
    )
    act_res = await run_cua_script_async(
        script=act_script,
        client=cua_client,
        max_calls=10,
        timeout_ms=8000,
        session=eff_session,
        inject_prelude=False,
    )
    if not act_res.ok:
        trace_phase(
            trace_id,
            "act_failed",
            label=str(chosen.get("label") or ""),
            err=(act_res.error[:350] if act_res.error else "action_failed"),
        )
        return FindAndActResult(
            acted=False,
            passed=False,
            escalate_to_vision=True,
            chosen_label=str(chosen.get("label") or ""),
            chosen_role=str(chosen.get("role") or ""),
            choice_confidence=ev.confidence,
            reason=act_res.error or "Action failed",
            pid=r_pid,
            window_id=r_wid,
            window_title=r_title,
            total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    verification: DecisionResult | None = None
    passed = True
    escalate = False
    if verify_questions:
        await asyncio.sleep(0.05)
        verification = await _capture_and_evaluate_async(
            pid=r_pid,
            window_id=r_wid,
            app_name=app_name,
            window_title=r_title,
            questions=verify_questions,
            text_context=None,
            expected_noul=None,
            resolution=resolution,
            confidence_threshold=confidence_threshold,
            auto_retry_medium=True,
            out_file="/tmp/cua_decisions_capture.jpg",
            source_tool="find_and_act:verify",
            trace_id=trace_id,
        )
        passed = verification.passed
        escalate = verification.escalate_to_vision

    return FindAndActResult(
        acted=True,
        passed=passed,
        escalate_to_vision=escalate,
        chosen_label=str(chosen.get("label") or ""),
        chosen_role=str(chosen.get("role") or ""),
        choice_confidence=ev.confidence,
        pid=r_pid,
        window_id=r_wid,
        window_title=r_title,
        verification=verification,
        total_elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )


@mcp.tool()
async def capture_and_decide(
    questions: Annotated[dict[str, dict[str, Any]], Field(description=QUESTIONS_FIELD_DESC)],
    pid: int | None = None,
    window_id: int | None = None,
    app_name: str | None = None,
    text_context: str | None = None,
    expected_noul: dict[str, bool] | None = None,
    resolution: Literal["low", "medium", "high"] = "low",
    confidence_threshold: float = 0.85,
    auto_retry_medium: bool = True,
    out_file: str = "/tmp/cua_decisions_capture.jpg",
) -> DecisionResult:
    """Capture a window screenshot via persistent `cua-driver` (`display_only=True`) and
    evaluate `noul`/`choice`/`score` questions with `gemini-decision-2` in ONE call.
    (Free-text `'text'`/`'extract'` questions are not supported.)
    """
    trace_id = f"cad-{uuid.uuid4().hex[:8]}"
    return await _capture_and_evaluate_async(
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
        trace_id=trace_id,
    )


@mcp.tool()
async def decide_on_image(
    image_path: str,
    questions: Annotated[dict[str, dict[str, Any]], Field(description=QUESTIONS_FIELD_DESC)],
    text_context: str | None = None,
    expected_noul: dict[str, bool] | None = None,
    resolution: Literal["low", "medium", "high"] = "low",
    confidence_threshold: float = 0.85,
    auto_retry_medium: bool = True,
    before_image_path: str | None = None,
) -> DecisionResult:
    """Evaluate an existing screenshot on disk (plus optional `before_image_path` for visual diff)
    with `gemini-decision-2` (`noul`/`choice`/`score` only) without sending pixels into the main LLM.
    """
    cfg = load_config()
    try:
        questions = validate_decision_questions(questions)
    except ValueError as exc:
        return DecisionResult(
            passed=False,
            escalate_to_vision=False,
            escalation_reason=f"Invalid questions schema: {exc}",
            model=cfg.decision_model,
            resolution_used=resolution,
            image_path=image_path,
            before_image_path=before_image_path,
        )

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
        ) = await _evaluate_image_file_with_retry_async(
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
            before_image_path=before_image_path,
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
            before_image_path=before_image_path,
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
        before_image_path=before_image_path,
    )


async def _evaluate_single_text_async(
    *,
    engine: DecisionEngine,
    cfg: CuaConfig,
    text: str,
    questions: dict[str, dict[str, Any]],
    expected_noul: dict[str, bool] | None,
    confidence_threshold: float,
) -> DecisionResult:
    try:
        call_res = await engine.evaluate_text_async(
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


@mcp.tool()
async def decide_on_text(
    questions: Annotated[dict[str, dict[str, Any]], Field(description=QUESTIONS_FIELD_DESC)],
    text: str | None = None,
    texts: list[str] | None = None,
    expected_noul: dict[str, bool] | None = None,
    confidence_threshold: float = 0.85,
) -> DecisionResult | BatchDecisionResult:
    """Evaluate text or compact AX snippets with `gemini-decision-2` (`noul`/`choice`/`score`).

    Pass `text` for a single item, or `texts=[...]` to evaluate multiple items concurrently
    in a single MCP call (ideal for batched safety guardrails or multi-item classification).
    """
    cfg = load_config()
    try:
        questions = validate_decision_questions(questions)
    except ValueError as exc:
        return DecisionResult(
            passed=False,
            escalate_to_vision=False,
            escalation_reason=f"Invalid questions schema: {exc}",
            model=cfg.decision_model,
            resolution_used="text",
        )

    engine = _get_engine(cfg)

    if texts is not None:
        if not texts:
            return BatchDecisionResult(all_passed=True, results=[], total_latency_ms=0)
        t0 = time.perf_counter()
        results = list(
            await asyncio.gather(
                *(
                    _evaluate_single_text_async(
                        engine=engine,
                        cfg=cfg,
                        text=item,
                        questions=questions,
                        expected_noul=expected_noul,
                        confidence_threshold=confidence_threshold,
                    )
                    for item in texts
                )
            )
        )
        return BatchDecisionResult(
            all_passed=all(r.passed for r in results),
            results=results,
            total_latency_ms=int((time.perf_counter() - t0) * 1000),
            total_input_tokens=sum(r.input_tokens for r in results),
        )

    if text is None:
        return DecisionResult(
            passed=False,
            escalate_to_vision=True,
            escalation_reason="Provide either `text` or `texts`.",
            model=cfg.decision_model,
            resolution_used="text",
        )

    return await _evaluate_single_text_async(
        engine=engine,
        cfg=cfg,
        text=text,
        questions=questions,
        expected_noul=expected_noul,
        confidence_threshold=confidence_threshold,
    )


def main() -> None:
    """Entrypoint for `cua-decisions-mcp` over stdio."""
    configure_stderr_logging()
    logger.info("Starting async Gemini Decisions API MCP gateway on stdio")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
