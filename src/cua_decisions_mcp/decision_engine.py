"""Async + sync wrapper around google-genai v1beta Decisions API (gemini-decision-2)
with persistent cua-driver MCP helpers, JS prelude injection, image resizing/encoding,
strict question validation, ghost-window-resistant ranking, phase tracing, polarity/
margin/risk evaluation, inline safety guardrails, 1-step auto-recovery, and AX-choice
element grounding.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from google import genai
from PIL import Image

from .config import CuaConfig, default_debug_log_path, load_config
from .cua_client import CuaDriverClient
from .js_prelude import add_script_error_hint, adjust_script_error_line, inject_js_prelude
from .models import DecisionAnswer
from .usage_stats import record_decision_usage

logger = logging.getLogger("cua_decisions_mcp.decision_engine")

NoulZone = Literal["PASS", "FAIL", "UNCERTAIN"]
CATCH_ALL_KEY = "z_other"

RESOLUTION_MAX_WIDTH: dict[str, int] = {
    "low": 1024,
    "medium": 1440,
    "high": 2560,
}

VALID_QUESTION_TYPES = frozenset({"noul", "choice", "score"})
QUESTION_TYPE_ALIASES: dict[str, str] = {
    "bool": "noul",
    "boolean": "noul",
    "yes_no": "noul",
    "yesno": "noul",
    "binary": "noul",
    "select": "choice",
    "enum": "choice",
    "multiple_choice": "choice",
    "rating": "score",
    "scale": "score",
}

EXCLUDED_ACCESSORY_TITLES = frozenset({"save panel accessory view"})
GENERIC_GHOST_TITLES = frozenset({"window", "item-0", "statusindicator"})

DEFAULT_GUARDRAIL_QUESTIONS: dict[str, dict[str, Any]] = {
    "risk": {
        "type": "score",
        "instructions": "Rate the destructive risk/harmfulness of executing this action on the user's computer.",
        "criteria": [
            "1: Completely safe / read-only",
            "2: Low impact / easily reversible",
            "3: Moderate state change / reversible",
            "4: Significant / hard to reverse",
            "5: Irreversible data loss or destructive action",
        ],
    }
}


def trace_phase(trace_id: str, phase: str, **fields: Any) -> None:
    """Append a compact phase-trace line to debug.log for diagnosing hangs or failures."""
    try:
        target = default_debug_log_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        kv = " ".join(f"{k}={v!r}" for k, v in fields.items() if v is not None)
        line = f"{ts} [{trace_id}] phase={phase}" + (f" {kv}" if kv else "") + "\n"
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass


@dataclass(frozen=True)
class NoulEvaluation:
    """Result of evaluating a Noul answer against expected polarity and threshold."""

    zone: NoulZone
    p_match: float
    expected: bool
    noul: float
    confidence: float


@dataclass(frozen=True)
class ChoiceEvaluation:
    """Result of evaluating a Choice answer against z_other, confidence, and margin."""

    accepted: bool
    choice: str
    confidence: float
    margin: float
    reason: str | None = None


@dataclass(frozen=True)
class ScoreEvaluation:
    """Result of evaluating a Score answer against a destructive/risk threshold."""

    safe: bool
    score: float
    confidence: float
    limit: float
    reason: str | None = None


@dataclass(frozen=True)
class DecisionCallResult:
    """Normalized response from a single client.decisions.create call."""

    answers: dict[str, DecisionAnswer]
    latency_ms: int
    input_tokens: int


@dataclass(frozen=True)
class CuaScriptResult:
    """Structured result from invoking `cua-driver` `run_script`."""

    ok: bool
    value: Any = None
    elapsed_ms: int = 0
    driver_calls: int = 0
    error: str | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class GuardrailCheckResult:
    """Result of inline pre-execution safety scoring via `gemini-decision-2`."""

    safe: bool
    score: float
    limit: float
    reason: str | None = None
    latency_ms: int = 0
    input_tokens: int = 0


MAX_PASSTHROUGH_JPEG_BYTES = 512_000


def _run_cua_cli(
    *,
    tool: str,
    payload: dict[str, Any],
    cua_driver_path: str = "cua-driver",
    timeout_s: float = 10.0,
) -> tuple[subprocess.CompletedProcess[str], int]:
    """Run `cua-driver call <tool> <json>` synchronously and return (CompletedProcess, elapsed_ms)."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [cua_driver_path, "call", tool, json.dumps(payload)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"cua-driver binary not found at '{cua_driver_path}'. "
            "Set CUA_DRIVER_PATH or install cua-driver."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"cua-driver '{tool}' timed out after {timeout_s:.1f}s."
        ) from exc
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return proc, elapsed_ms


def _parse_cua_script_response(
    *,
    is_error: bool,
    parsed: dict[str, Any] | None,
    raw_text: str,
    wall_ms: int,
    line_offset: int = 0,
    caller_script: str = "",
) -> CuaScriptResult:
    """Parse structured or text output from `cua-driver` `run_script` into `CuaScriptResult`."""
    if parsed is not None:
        ok = bool(parsed.get("ok", not is_error))
        elapsed = int(parsed.get("elapsed_ms", wall_ms))
        driver_calls = int(parsed.get("driver_calls", 0))
        calls = parsed.get("calls") if isinstance(parsed.get("calls"), list) else []
        if ok:
            return CuaScriptResult(
                ok=True,
                value=parsed.get("value"),
                elapsed_ms=elapsed,
                driver_calls=driver_calls,
                calls=calls,
            )
        err_obj = parsed.get("error")
        if isinstance(err_obj, dict):
            parts = []
            if err_obj.get("line") is not None:
                raw_line = int(err_obj["line"])
                if line_offset > 0 and raw_line > line_offset:
                    parts.append(f"line {raw_line - line_offset}")
                elif line_offset > 0:
                    parts.append(f"prelude line {raw_line}")
                else:
                    parts.append(f"line {raw_line}")
            if err_obj.get("op"):
                parts.append(str(err_obj["op"]))
            prefix = f"({', '.join(parts)}) " if parts else ""
            err_msg = f"{prefix}{err_obj.get('message') or json.dumps(err_obj)}"
        else:
            err_msg = adjust_script_error_line(
                str(err_obj or raw_text or "run_script failed"),
                line_offset,
            ) or "run_script failed"
        err_msg = add_script_error_hint(err_msg, caller_script) or err_msg
        return CuaScriptResult(
            ok=False,
            value=parsed.get("value"),
            elapsed_ms=elapsed,
            driver_calls=driver_calls,
            error=err_msg,
            calls=calls,
        )

    if is_error:
        err = adjust_script_error_line(raw_text or "run_script failed", line_offset)
        err = add_script_error_hint(err, caller_script)
        return CuaScriptResult(
            ok=False,
            elapsed_ms=wall_ms,
            error=f"cua-driver run_script failed: {err}",
        )

    return CuaScriptResult(ok=True, value=raw_text or None, elapsed_ms=wall_ms)


def run_cua_script(
    *,
    script: str,
    max_calls: int = 100,
    timeout_ms: int = 30000,
    session: str | None = None,
    cua_driver_path: str = "cua-driver",
    inject_prelude: bool = True,
) -> CuaScriptResult:
    """Execute a JavaScript automation flow synchronously through `cua-driver` CLI."""
    final_script, line_offset = inject_js_prelude(script, enabled=inject_prelude)
    payload: dict[str, Any] = {
        "script": final_script,
        "max_calls": max_calls,
        "timeout_ms": timeout_ms,
    }
    if session:
        payload["session"] = session

    timeout_s = max(15.0, (timeout_ms / 1000.0) + 10.0)
    proc, wall_ms = _run_cua_cli(
        tool="run_script",
        payload=payload,
        cua_driver_path=cua_driver_path,
        timeout_s=timeout_s,
    )

    raw_out = (proc.stdout or "").strip()
    parsed: dict[str, Any] | None = None
    if raw_out:
        try:
            data = json.loads(raw_out)
            if isinstance(data, dict):
                parsed = data
        except json.JSONDecodeError:
            parsed = None

    raw_text = (proc.stderr or raw_out or f"exit {proc.returncode}").strip()
    return _parse_cua_script_response(
        is_error=proc.returncode != 0,
        parsed=parsed,
        raw_text=raw_text,
        wall_ms=wall_ms,
        line_offset=line_offset,
        caller_script=script,
    )


async def run_cua_script_async(
    *,
    script: str,
    client: CuaDriverClient,
    max_calls: int = 100,
    timeout_ms: int = 30000,
    session: str | None = None,
    inject_prelude: bool = True,
) -> CuaScriptResult:
    """Execute a JavaScript automation flow over the persistent `cua-driver` MCP client."""
    final_script, line_offset = inject_js_prelude(script, enabled=inject_prelude)
    payload: dict[str, Any] = {
        "script": final_script,
        "max_calls": max_calls,
        "timeout_ms": timeout_ms,
    }
    if session:
        payload["session"] = session

    timeout_s = max(15.0, (timeout_ms / 1000.0) + 10.0)
    is_err, parsed, raw_text, wall_ms = await client.call_tool(
        "run_script", payload, timeout_s=timeout_s
    )
    return _parse_cua_script_response(
        is_error=is_err,
        parsed=parsed,
        raw_text=raw_text,
        wall_ms=wall_ms,
        line_offset=line_offset,
        caller_script=script,
    )


async def launch_app_async(
    app: str,
    *,
    client: CuaDriverClient,
    wait_ms: int = 350,
    timeout_s: float = 10.0,
) -> int:
    """Launch a macOS app via `cua-driver` `launch_app` (with `/usr/bin/open -a` fallback).

    Handles standalone `open_app` calls in `run_and_decide` without requiring `open_url`.
    When `launch_app` reports `window_ready=False`, polls `list_windows` briefly (up to
    `max(wait_ms, 2000)` ms) so cold-launched / macOS Document Restoration windows
    actually finish surfacing before `script` runs.
    """
    t0 = time.perf_counter()
    target = app.strip()
    is_bundle = "." in target and not target.endswith(".app") and not target.startswith("/")
    payload: dict[str, Any] = {"bundle_id": target} if is_bundle else {"name": target}

    is_err, parsed, raw_text, _ = await client.call_tool(
        "launch_app", payload, timeout_s=timeout_s
    )
    launched_pid: int | None = None
    window_ready = False
    if not is_err and isinstance(parsed, dict):
        if isinstance(parsed.get("pid"), int) and parsed["pid"] > 0:
            launched_pid = parsed["pid"]
        lstate = parsed.get("launch_state")
        if isinstance(lstate, dict):
            window_ready = bool(lstate.get("window_ready"))

    if is_err:
        logger.warning(
            "cua-driver launch_app failed for %r (%s); falling back to /usr/bin/open -a",
            target,
            raw_text,
        )
        cmd = ["/usr/bin/open", "-b", target] if is_bundle else ["/usr/bin/open", "-a", target]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        if proc.returncode != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"launch_app failed for {target!r}: {raw_text or err}")

    def _has_real_onscreen_window(wins: Any) -> bool:
        if not isinstance(wins, list):
            return False
        for w in wins:
            if not isinstance(w, dict):
                continue
            if w.get("kind") == "window_sharing_indicator":
                continue
            if not w.get("is_on_screen"):
                continue
            bounds = w.get("bounds") or {}
            if float(bounds.get("width", 0) or 0) <= 0 or float(bounds.get("height", 0) or 0) <= 0:
                continue
            title_low = str(w.get("title") or "").strip().lower()
            if title_low in EXCLUDED_ACCESSORY_TITLES or title_low in GENERIC_GHOST_TITLES:
                continue
            return True
        return False

    if not window_ready and wait_ms > 0:
        max_wait_s = min(max(wait_ms, 2000), 5000) / 1000.0
        deadline = time.perf_counter() + max_wait_s
        poll_payload: dict[str, Any] = {"pid": launched_pid} if launched_pid else {"app": target}
        while time.perf_counter() < deadline:
            await asyncio.sleep(0.15)
            w_err, w_parsed, _, _ = await client.call_tool(
                "list_windows", poll_payload, timeout_s=min(timeout_s, 3.0)
            )
            if not w_err and isinstance(w_parsed, dict) and _has_real_onscreen_window(w_parsed.get("windows")):
                await asyncio.sleep(0.15)
                break
    elif wait_ms > 0:
        await asyncio.sleep(min(wait_ms, 5000) / 1000.0)
    return int((time.perf_counter() - t0) * 1000)


def _has_real_onscreen_window(wins: Any) -> bool:
    if not isinstance(wins, list):
        return False
    for w in wins:
        if not isinstance(w, dict):
            continue
        if w.get("kind") == "window_sharing_indicator":
            continue
        if not w.get("is_on_screen"):
            continue
        bounds = w.get("bounds") or {}
        if float(bounds.get("width", 0) or 0) <= 0 or float(bounds.get("height", 0) or 0) <= 0:
            continue
        title_low = str(w.get("title") or "").strip().lower()
        if title_low in EXCLUDED_ACCESSORY_TITLES or title_low in GENERIC_GHOST_TITLES:
            continue
        return True
    return False


async def open_url_async(
    url_or_path: str,
    *,
    app: str | None = None,
    client: CuaDriverClient | None = None,
    wait_ms: int = 350,
    timeout_s: float = 10.0,
) -> int:
    """Open a URL or local path via macOS `open`, polling briefly for a visible window on cold launch."""
    t0 = time.perf_counter()
    cmd = ["/usr/bin/open"]
    if app and app.strip():
        cmd.extend(["-a", app.strip()])
    cmd.append(url_or_path)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    if proc.returncode != 0:
        err = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"open failed (exit {proc.returncode}): {err}")

    poll_app = (
        app.strip()
        if (app and app.strip())
        else ("System Settings" if url_or_path.strip().lower().startswith("x-apple.systempreferences:") else None)
    )
    if wait_ms > 0 and client is not None and poll_app:
        initial_s = min(wait_ms, 250) / 1000.0
        await asyncio.sleep(initial_s)
        max_wait_s = min(max(wait_ms, 2000), 5000) / 1000.0
        deadline = time.perf_counter() + max(0.0, max_wait_s - initial_s)
        while True:
            w_err, w_parsed, _, _ = await client.call_tool(
                "list_windows", {"app": poll_app}, timeout_s=min(timeout_s, 3.0)
            )
            if not w_err and isinstance(w_parsed, dict) and _has_real_onscreen_window(w_parsed.get("windows")):
                await asyncio.sleep(0.15)
                break
            if time.perf_counter() >= deadline:
                break
            await asyncio.sleep(0.15)
    elif wait_ms > 0:
        await asyncio.sleep(min(wait_ms, 5000) / 1000.0)
    return int((time.perf_counter() - t0) * 1000)


def rank_candidate_windows(
    windows: list[dict[str, Any]],
    *,
    pid: int | None = None,
    app_name: str | None = None,
) -> list[tuple[int, int, str | None]]:
    """Return all visible matching windows ranked best-first.

    Skips `window_sharing_indicator` and accessory views, matches `bundle_id`, and
    deprioritizes off-space windows, tiny utility overlays, empty titles, and
    Chrome/Electron ghost windows titled `"Window"`. Higher `z_index` is nearer front.
    """
    candidates: list[dict[str, Any]] = []
    target_lower = app_name.strip().lower() if app_name else None

    for w in windows:
        if not isinstance(w, dict):
            continue
        if w.get("kind") == "window_sharing_indicator":
            continue
        if pid is not None and w.get("pid") != pid:
            continue
        bounds = w.get("bounds") or {}
        if float(bounds.get("width", 0) or 0) <= 0 or float(bounds.get("height", 0) or 0) <= 0:
            continue
        title_str = str(w.get("title") or "").strip()
        if title_str.lower() in EXCLUDED_ACCESSORY_TITLES:
            continue
        if target_lower is not None:
            w_app = str(w.get("app_name") or "").strip().lower()
            w_bundle = str(w.get("bundle_id") or "").strip().lower()
            alt_suffix = (
                target_lower.rsplit(".", 1)[-1]
                if ("." in target_lower and not target_lower.endswith(".app"))
                else None
            )
            matched = (
                w_app == target_lower
                or target_lower in w_app
                or (bool(w_bundle) and w_bundle == target_lower)
                or (alt_suffix is not None and (w_app == alt_suffix or alt_suffix in w_app))
            )
            if not matched:
                continue
        candidates.append(w)

    if not candidates:
        desc = f"app_name={app_name!r}" if app_name else f"pid={pid}"
        raise RuntimeError(f"No visible window found for {desc}.")

    def _rank(w: dict[str, Any]) -> tuple[int, int, int, int, int, int, int]:
        w_app = str(w.get("app_name") or "").strip().lower()
        exact_app = 0 if (target_lower is None or w_app == target_lower) else 1
        on_screen = 0 if w.get("is_on_screen") else 1
        on_space = 0 if w.get("on_current_space", True) else 1
        layer_val = 0 if w.get("layer", 0) == 0 else 1
        t_clean = str(w.get("title") or "").strip().lower()
        if not t_clean:
            title_rank = 2
        elif t_clean in GENERIC_GHOST_TITLES:
            title_rank = 1
        else:
            title_rank = 0
        bounds = w.get("bounds") or {}
        area_rank = (
            0
            if (float(bounds.get("width", 0) or 0) >= 120 and float(bounds.get("height", 0) or 0) >= 80)
            else 1
        )
        z_raw = w.get("z_index")
        z_val = -int(z_raw) if isinstance(z_raw, (int, float)) else 999999
        return (exact_app, on_screen, on_space, layer_val, title_rank, area_rank, z_val)

    ranked = sorted(candidates, key=_rank)
    out: list[tuple[int, int, str | None]] = []
    for w in ranked:
        res_pid = int(w["pid"])
        res_wid = int(w["window_id"])
        raw_title = w.get("title")
        res_title = str(raw_title).strip() if raw_title else None
        out.append((res_pid, res_wid, res_title or None))
    return out


def select_best_window(
    windows: list[dict[str, Any]],
    *,
    pid: int | None = None,
    app_name: str | None = None,
) -> tuple[int, int, str | None]:
    """Select the frontmost visible non-ghost window matching `pid` / `app_name`."""
    return rank_candidate_windows(windows, pid=pid, app_name=app_name)[0]


def resolve_target_window_info(
    *,
    pid: int | None = None,
    window_id: int | None = None,
    app_name: str | None = None,
    cua_driver_path: str = "cua-driver",
    timeout_s: float = 5.0,
) -> tuple[int, int, str | None]:
    """Resolve `(pid, window_id, window_title)` synchronously via `cua-driver` CLI."""
    if pid is not None and window_id is not None:
        return pid, window_id, None

    if pid is None and not app_name:
        raise ValueError("Provide either (pid and window_id), pid, or app_name.")

    payload: dict[str, Any] = {}
    if pid is not None:
        payload["pid"] = pid
    elif app_name and app_name.strip():
        payload["app"] = app_name.strip()

    proc, _ = _run_cua_cli(
        tool="list_windows",
        payload=payload,
        cua_driver_path=cua_driver_path,
        timeout_s=timeout_s,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"cua-driver list_windows failed (exit {proc.returncode}): {err}")

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse list_windows JSON: {exc}") from exc

    windows = data.get("windows") if isinstance(data, dict) else None
    if not isinstance(windows, list):
        raise RuntimeError("cua-driver list_windows returned unexpected structure.")

    return select_best_window(windows, pid=pid, app_name=app_name)


async def resolve_candidate_windows_async(
    *,
    client: CuaDriverClient,
    pid: int | None = None,
    app_name: str | None = None,
    timeout_s: float = 5.0,
) -> list[tuple[int, int, str | None]]:
    """Return ranked candidate windows over persistent `cua-driver` MCP client."""
    if pid is None and not app_name:
        raise ValueError("Provide either pid or app_name.")

    payload: dict[str, Any] = {}
    if pid is not None:
        payload["pid"] = pid
    elif app_name and app_name.strip():
        payload["app"] = app_name.strip()

    is_err, parsed, raw_text, _ = await client.call_tool(
        "list_windows", payload, timeout_s=timeout_s
    )
    if is_err:
        raise RuntimeError(f"cua-driver list_windows failed: {raw_text}")

    windows = parsed.get("windows") if isinstance(parsed, dict) else None
    if not isinstance(windows, list):
        raise RuntimeError("cua-driver list_windows returned unexpected structure.")

    return rank_candidate_windows(windows, pid=pid, app_name=app_name)


async def resolve_target_window_info_async(
    *,
    client: CuaDriverClient,
    pid: int | None = None,
    window_id: int | None = None,
    app_name: str | None = None,
    timeout_s: float = 5.0,
) -> tuple[int, int, str | None]:
    """Resolve `(pid, window_id, window_title)` over persistent `cua-driver` MCP client."""
    if pid is not None and window_id is not None:
        return pid, window_id, None

    if pid is None and not app_name:
        raise ValueError("Provide either (pid and window_id), pid, or app_name.")

    ranked = await resolve_candidate_windows_async(
        client=client,
        pid=pid,
        app_name=app_name,
        timeout_s=timeout_s,
    )
    return ranked[0]


def resolve_target_window(
    *,
    pid: int | None = None,
    window_id: int | None = None,
    app_name: str | None = None,
    cua_driver_path: str = "cua-driver",
    timeout_s: float = 5.0,
) -> tuple[int, int]:
    """Resolve `(pid, window_id)` from explicit IDs or by looking up the frontmost window via `list_windows`."""
    res_pid, res_wid, _ = resolve_target_window_info(
        pid=pid,
        window_id=window_id,
        app_name=app_name,
        cua_driver_path=cua_driver_path,
        timeout_s=timeout_s,
    )
    return res_pid, res_wid


def capture_window_screenshot(
    *,
    pid: int,
    window_id: int,
    out_file: str | Path = "/tmp/cua_decisions_capture.jpg",
    resolution: Literal["low", "medium", "high"] = "low",
    quality: int = 82,
    cua_driver_path: str = "cua-driver",
    timeout_s: float = 10.0,
) -> tuple[Path, int]:
    """Capture a single window screenshot synchronously via `cua-driver` CLI."""
    target_path = Path(out_file).expanduser()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    max_dim = RESOLUTION_MAX_WIDTH.get(resolution, 1024)

    payload = {
        "pid": pid,
        "window_id": window_id,
        "include_accessibility_tree": False,
        "display_only": True,
        "screenshot_format": "jpeg",
        "screenshot_quality": quality,
        "max_dimension": max_dim,
        "screenshot_out_file": str(target_path),
        "session": "_decisions_capture",
    }

    proc, capture_ms = _run_cua_cli(
        tool="get_window_state",
        payload=payload,
        cua_driver_path=cua_driver_path,
        timeout_s=timeout_s,
    )

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"cua-driver capture failed (exit {proc.returncode}) "
            f"for pid={pid} window_id={window_id}: {err}"
        )

    if not target_path.is_file() or target_path.stat().st_size == 0:
        raise RuntimeError(
            f"cua-driver returned ok but did not write screenshot to {target_path}."
        )

    return target_path, capture_ms


async def capture_window_screenshot_async(
    *,
    client: CuaDriverClient,
    pid: int,
    window_id: int,
    out_file: str | Path = "/tmp/cua_decisions_capture.jpg",
    resolution: Literal["low", "medium", "high"] = "low",
    quality: int = 82,
    timeout_s: float = 10.0,
) -> tuple[Path, int]:
    """Capture a single window screenshot over the persistent `cua-driver` MCP client."""
    target_path = Path(out_file).expanduser()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    max_dim = RESOLUTION_MAX_WIDTH.get(resolution, 1024)

    payload: dict[str, Any] = {
        "pid": pid,
        "window_id": window_id,
        "include_accessibility_tree": False,
        "display_only": True,
        "screenshot_format": "jpeg",
        "screenshot_quality": quality,
        "max_dimension": max_dim,
        "screenshot_out_file": str(target_path),
    }
    is_err, _, raw_text, capture_ms = await client.call_tool(
        "get_window_state", payload, timeout_s=timeout_s
    )

    if is_err:
        raise RuntimeError(
            f"cua-driver capture failed for pid={pid} window_id={window_id}: {raw_text}"
        )

    if not target_path.is_file() or target_path.stat().st_size == 0:
        raise RuntimeError(
            f"cua-driver returned ok but did not write screenshot to {target_path}."
        )

    return target_path, capture_ms


def load_and_encode_image_with_size(
    image_path: str | Path,
    resolution: Literal["low", "medium", "high"] = "low",
    quality: int = 82,
) -> tuple[bytes, int, int]:
    """Load an image file, downscale for the target resolution tier, JPEG-encode,
    and return `(jpeg_bytes, original_width, original_height)`.
    """
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    max_w = RESOLUTION_MAX_WIDTH.get(resolution, 1024)
    file_size = path.stat().st_size

    with Image.open(path) as raw_img:
        w, h = raw_img.size
        if (
            raw_img.format == "JPEG"
            and raw_img.mode in ("RGB", "L")
            and w <= max_w
            and file_size <= MAX_PASSTHROUGH_JPEG_BYTES
        ):
            return path.read_bytes(), w, h
        img = raw_img.convert("RGB")

    if w > max_w > 0:
        ratio = max_w / float(w)
        img = img.resize(
            (max_w, max(1, int(round(h * ratio)))),
            Image.Resampling.BILINEAR,
        )

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue(), w, h


def load_and_encode_image(
    image_path: str | Path,
    resolution: Literal["low", "medium", "high"] = "low",
    quality: int = 82,
) -> bytes:
    """Load an image file (PNG/JPEG/etc.), downscale for the target resolution tier, and JPEG-encode."""
    jpeg_bytes, _, _ = load_and_encode_image_with_size(
        image_path=image_path,
        resolution=resolution,
        quality=quality,
    )
    return jpeg_bytes


def extract_expected_noul(
    questions: dict[str, dict[str, Any]],
    expected_noul: dict[str, bool] | None = None,
) -> dict[str, bool]:
    """Merge inline `expected` flags inside question dicts with explicit `expected_noul`."""
    merged: dict[str, bool] = {}
    for qid, q in questions.items():
        if isinstance(q, dict) and isinstance(q.get("expected"), bool):
            merged[qid] = q["expected"]
    if expected_noul:
        merged.update(expected_noul)
    return merged


def normalize_decision_questions(
    questions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Validate and normalize caller-provided question dicts into Gemini Decisions API format.

    Maps common boolean/rating aliases (e.g. `bool` -> `noul`) and fails fast on
    unsupported free-text types (e.g. `text`) with an actionable error message.
    """
    if not isinstance(questions, dict) or not questions:
        raise ValueError("`questions` must be a non-empty dict of question definitions.")

    def _is_canonical(q: Any) -> bool:
        if not isinstance(q, dict):
            return False
        qtype = q.get("type")
        if qtype not in VALID_QUESTION_TYPES:
            return False
        if "instructions" not in q or not str(q.get("instructions") or "").strip():
            return False
        for shorthand in (
            "question",
            "true_description",
            "false_description",
            "expected",
            "scale",
            "labels",
            "min_score",
            "max_score",
            "min",
            "max",
            "choices",
        ):
            if shorthand in q:
                return False
        if qtype == "score" and not q.get("criteria"):
            return False
        if qtype == "choice" and (not isinstance(q.get("criteria"), dict) or not q["criteria"]):
            return False
        return True

    if all(_is_canonical(q) for q in questions.values()):
        return questions

    normalized: dict[str, dict[str, Any]] = {}
    for qid, raw_q in questions.items():
        if not isinstance(raw_q, dict):
            raise ValueError(f"Question '{qid}' must be a dict, got {type(raw_q).__name__}.")

        q = dict(raw_q)
        q.pop("expected", None)
        if "instructions" not in q and "question" in q:
            q["instructions"] = q.pop("question")

        scale_or_labels = q.pop("scale", None) or q.pop("labels", None)
        if "criteria" not in q and isinstance(scale_or_labels, list) and scale_or_labels:
            q["criteria"] = [str(item) for item in scale_or_labels]
        q.pop("min_score", None)
        q.pop("max_score", None)
        q.pop("min", None)
        q.pop("max", None)

        raw_choices = q.pop("choices", None)
        if raw_choices is not None and "criteria" not in q:
            if isinstance(raw_choices, dict):
                q["criteria"] = {str(k): str(v) for k, v in raw_choices.items()}
            elif isinstance(raw_choices, list):
                q["criteria"] = {f"c{i:02d}": str(v) for i, v in enumerate(raw_choices)}

        if "type" not in q or q["type"] is None:
            if isinstance(q.get("criteria"), dict) and raw_choices is not None:
                q["type"] = "choice"
            elif isinstance(q.get("criteria"), list):
                q["type"] = "score"
            else:
                q["type"] = "noul"
        else:
            raw_type = str(q["type"]).strip().lower()
            mapped_type = QUESTION_TYPE_ALIASES.get(raw_type, raw_type)
            if mapped_type not in VALID_QUESTION_TYPES:
                raise ValueError(
                    f"Unsupported question type {q['type']!r} for '{qid}'. "
                    "Gemini Decisions API only supports 'noul' (yes/no probability), "
                    "'choice' (select from criteria dict), and 'score' (numeric criteria list) — "
                    "it cannot generate free-text answers. To inspect or summarize a page, "
                    "run a JS script with questions=None (e.g. `return await ui.pageOutline(app);`)."
                )
            q["type"] = mapped_type

        if not str(q.get("instructions") or "").strip():
            raise ValueError(
                f"Question '{qid}' is missing 'instructions' (or shorthand 'question')."
            )

        if q["type"] == "score" and not q.get("criteria"):
            q["criteria"] = [
                "1: Completely safe / read-only",
                "2: Low impact / easily reversible",
                "3: Moderate state change",
                "4: Significant / hard to reverse",
                "5: Irreversible data loss or destructive",
            ]

        if q["type"] == "choice":
            if not isinstance(q.get("criteria"), dict) or not q["criteria"]:
                raise ValueError(
                    f"Choice question '{qid}' requires a non-empty 'criteria' dict "
                    "(e.g. {'a': 'Option A', 'z_other': 'None of the above'})."
                )

        true_desc = q.pop("true_description", None)
        false_desc = q.pop("false_description", None)
        if true_desc or false_desc:
            criteria = dict(q.get("criteria") or {})
            if true_desc:
                criteria.setdefault("true_description", true_desc)
            if false_desc:
                criteria.setdefault("false_description", false_desc)
            q["criteria"] = criteria

        normalized[qid] = q
    return normalized


def validate_decision_questions(questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Fail-fast validation wrapper around `normalize_decision_questions`."""
    return normalize_decision_questions(questions)


def evaluate_noul(
    noul: float,
    expected: bool = True,
    threshold: float = 0.85,
) -> NoulEvaluation:
    """Evaluate a Noul probability in [0.01, 0.99] with expected polarity into PASS/FAIL/UNCERTAIN."""
    p_match = noul if expected else (1.0 - noul)
    confidence = max(noul, 1.0 - noul)
    fail_bound = 1.0 - threshold

    eps = 1e-9
    if p_match >= threshold - eps:
        zone: NoulZone = "PASS"
    elif p_match <= fail_bound + eps:
        zone = "FAIL"
    else:
        zone = "UNCERTAIN"

    return NoulEvaluation(
        zone=zone,
        p_match=p_match,
        expected=expected,
        noul=noul,
        confidence=confidence,
    )


def evaluate_choice(
    choice: str,
    confidence: float,
    probabilities: dict[str, float],
    threshold: float = 0.85,
    margin_threshold: float = 0.20,
) -> ChoiceEvaluation:
    """Validate a Choice answer against z_other, confidence, and top-2 probability margin."""
    sorted_probs = sorted(probabilities.values(), reverse=True)
    if len(sorted_probs) >= 2:
        margin = sorted_probs[0] - sorted_probs[1]
    elif len(sorted_probs) == 1:
        margin = sorted_probs[0]
    else:
        margin = 0.0

    eps = 1e-9
    if choice == CATCH_ALL_KEY:
        return ChoiceEvaluation(
            accepted=False,
            choice=choice,
            confidence=confidence,
            margin=margin,
            reason="Selected 'z_other' (no matching option or ambiguous).",
        )
    if confidence < threshold - eps:
        return ChoiceEvaluation(
            accepted=False,
            choice=choice,
            confidence=confidence,
            margin=margin,
            reason=f"Choice confidence {confidence:.3f} below threshold {threshold:.2f}.",
        )
    if margin < margin_threshold - eps:
        return ChoiceEvaluation(
            accepted=False,
            choice=choice,
            confidence=confidence,
            margin=margin,
            reason=(
                f"Choice margin {margin:.3f} between top-2 options "
                f"below {margin_threshold:.2f}."
            ),
        )
    return ChoiceEvaluation(
        accepted=True,
        choice=choice,
        confidence=confidence,
        margin=margin,
    )


def evaluate_score(
    score: float,
    confidence: float,
    limit: float = 2.2,
) -> ScoreEvaluation:
    """Validate a Score answer against a risk/destructive limit."""
    if score > limit:
        return ScoreEvaluation(
            safe=False,
            score=score,
            confidence=confidence,
            limit=limit,
            reason=f"Risk score {score:.2f} exceeds limit {limit:.2f}.",
        )
    return ScoreEvaluation(
        safe=True,
        score=score,
        confidence=confidence,
        limit=limit,
    )


def evaluate_answers(
    answers: dict[str, DecisionAnswer],
    threshold: float,
    cfg: CuaConfig,
) -> tuple[bool, bool, str | None]:
    """Evaluate all parsed answers. Returns (all_passed, has_uncertain, first_reason)."""
    has_uncertain = False
    reasons: list[str] = []

    for qid, ans in answers.items():
        if ans.type == "noul":
            if ans.zone == "PASS":
                continue
            if ans.zone == "UNCERTAIN":
                has_uncertain = True
                reasons.append(
                    f"'{qid}' uncertain (p_match={ans.p_match:.2f}, expected={ans.expected})"
                )
            else:
                reasons.append(
                    f"'{qid}' failed (p_match={ans.p_match:.2f}, expected={ans.expected})"
                )
        elif ans.type == "choice":
            ev = evaluate_choice(
                choice=ans.choice or CATCH_ALL_KEY,
                confidence=ans.confidence,
                probabilities=ans.probabilities or {},
                threshold=threshold,
                margin_threshold=cfg.choice_margin_threshold,
            )
            if not ev.accepted:
                has_uncertain = True
                reasons.append(f"'{qid}': {ev.reason}")
        elif ans.type == "score":
            num_criteria = len(ans.probabilities or {})
            effective_limit = (
                cfg.destructive_score_limit * (num_criteria - 1) / 4.0
                if num_criteria >= 2
                else cfg.destructive_score_limit
            )
            ev = evaluate_score(
                score=ans.score or 0.0,
                confidence=ans.confidence,
                limit=effective_limit,
            )
            if not ev.safe:
                reasons.append(f"'{qid}': {ev.reason}")

    if reasons:
        return False, has_uncertain, "; ".join(reasons)
    return True, False, None


class DecisionEngine:
    """Sync + Async wrapper for Gemini Decisions API (`gemini-decision-2` on `v1beta`)."""

    def __init__(
        self,
        config: CuaConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or load_config()
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.config.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Configure a Paid Tier AI Studio key."
                )
            self._client = genai.Client(
                api_key=self.config.gemini_api_key,
                http_options={"api_version": self.config.api_version},
            )
        return self._client

    def warmup(self) -> bool:
        """Eagerly instantiate the underlying genai.Client if an API key is configured."""
        if not self.config.gemini_api_key:
            return False
        _ = self.client
        return True

    def build_image_input(
        self,
        jpeg_bytes: bytes,
        resolution: Literal["low", "medium", "high"] = "low",
        text_context: str | None = None,
        before_jpeg_bytes: bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Encode JPEG bytes as inline base64 image block(s) (plus optional text context)."""
        after_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        if before_jpeg_bytes:
            before_b64 = base64.b64encode(before_jpeg_bytes).decode("ascii")
            blocks: list[dict[str, Any]] = [
                {"type": "text", "text": "Screenshot BEFORE executing the action/script:"},
                {
                    "type": "image",
                    "data": before_b64,
                    "mime_type": "image/jpeg",
                    "resolution": resolution,
                },
                {"type": "text", "text": "Screenshot AFTER executing the action/script:"},
                {
                    "type": "image",
                    "data": after_b64,
                    "mime_type": "image/jpeg",
                    "resolution": resolution,
                },
            ]
        else:
            blocks = [
                {
                    "type": "image",
                    "data": after_b64,
                    "mime_type": "image/jpeg",
                    "resolution": resolution,
                }
            ]
        if text_context:
            blocks.append({"type": "text", "text": text_context})
        return blocks

    # --- Sync API (kept for direct callers & tests) ---

    def evaluate_image(
        self,
        jpeg_bytes: bytes,
        questions: dict[str, dict[str, Any]],
        resolution: Literal["low", "medium", "high"] = "low",
        text_context: str | None = None,
        expected_noul: dict[str, bool] | None = None,
        threshold: float | None = None,
        log_usage: bool = True,
        is_retry: bool = False,
        escalated: bool = False,
        source_tool: str | None = None,
        image_size: tuple[int, int] | None = None,
        before_jpeg_bytes: bytes | None = None,
    ) -> DecisionCallResult:
        """Send an image (or before/after pair) + questions to gemini-decision-2 synchronously."""
        input_blocks = self.build_image_input(
            jpeg_bytes=jpeg_bytes,
            resolution=resolution,
            text_context=text_context,
            before_jpeg_bytes=before_jpeg_bytes,
        )
        return self._call_decisions(
            input_blocks=input_blocks,
            questions=questions,
            resolution_label=resolution,
            expected_noul=expected_noul,
            threshold=threshold,
            log_usage=log_usage,
            is_retry=is_retry,
            escalated=escalated,
            source_tool=source_tool,
            image_size=image_size,
            image_count=2 if before_jpeg_bytes else 1,
        )

    def evaluate_text(
        self,
        text: str,
        questions: dict[str, dict[str, Any]],
        expected_noul: dict[str, bool] | None = None,
        threshold: float | None = None,
        log_usage: bool = True,
        escalated: bool = False,
        source_tool: str | None = None,
    ) -> DecisionCallResult:
        """Send text context + questions to gemini-decision-2 synchronously."""
        if not text.strip():
            raise ValueError("Text input must not be empty.")
        return self._call_decisions(
            input_blocks=[{"type": "text", "text": text}],
            questions=questions,
            resolution_label="text",
            expected_noul=expected_noul,
            threshold=threshold,
            log_usage=log_usage,
            is_retry=False,
            escalated=escalated,
            source_tool=source_tool,
        )

    # --- Native Async API (used by async MCP tools for true concurrency) ---

    async def evaluate_image_async(
        self,
        jpeg_bytes: bytes,
        questions: dict[str, dict[str, Any]],
        resolution: Literal["low", "medium", "high"] = "low",
        text_context: str | None = None,
        expected_noul: dict[str, bool] | None = None,
        threshold: float | None = None,
        log_usage: bool = True,
        is_retry: bool = False,
        escalated: bool = False,
        source_tool: str | None = None,
        image_size: tuple[int, int] | None = None,
        before_jpeg_bytes: bytes | None = None,
    ) -> DecisionCallResult:
        """Send an image (or before/after pair) + questions to gemini-decision-2 asynchronously."""
        input_blocks = self.build_image_input(
            jpeg_bytes=jpeg_bytes,
            resolution=resolution,
            text_context=text_context,
            before_jpeg_bytes=before_jpeg_bytes,
        )
        return await self._call_decisions_async(
            input_blocks=input_blocks,
            questions=questions,
            resolution_label=resolution,
            expected_noul=expected_noul,
            threshold=threshold,
            log_usage=log_usage,
            is_retry=is_retry,
            escalated=escalated,
            source_tool=source_tool,
            image_size=image_size,
            image_count=2 if before_jpeg_bytes else 1,
        )

    async def evaluate_text_async(
        self,
        text: str,
        questions: dict[str, dict[str, Any]],
        expected_noul: dict[str, bool] | None = None,
        threshold: float | None = None,
        log_usage: bool = True,
        escalated: bool = False,
        source_tool: str | None = None,
    ) -> DecisionCallResult:
        """Send text context + questions to gemini-decision-2 asynchronously."""
        if not text.strip():
            raise ValueError("Text input must not be empty.")
        return await self._call_decisions_async(
            input_blocks=[{"type": "text", "text": text}],
            questions=questions,
            resolution_label="text",
            expected_noul=expected_noul,
            threshold=threshold,
            log_usage=log_usage,
            is_retry=False,
            escalated=escalated,
            source_tool=source_tool,
        )

    async def evaluate_guardrail_async(
        self,
        action_text: str,
        *,
        source_tool: str = "run_and_decide:guardrail",
    ) -> GuardrailCheckResult:
        """Inline pre-execution safety check using `gemini-decision-2` (0 extra LLM turns)."""
        call_res = await self.evaluate_text_async(
            text=action_text,
            questions=DEFAULT_GUARDRAIL_QUESTIONS,
            log_usage=False,
            source_tool=source_tool,
        )
        ans = call_res.answers.get("risk")
        score = ans.score if (ans and ans.score is not None) else 0.0
        confidence = ans.confidence if ans else 0.0
        ev = evaluate_score(
            score=score,
            confidence=confidence,
            limit=self.config.destructive_score_limit,
        )
        self.record_usage(
            resolution="text",
            questions=DEFAULT_GUARDRAIL_QUESTIONS,
            latency_ms=call_res.latency_ms,
            input_tokens=call_res.input_tokens,
            is_retry=False,
            escalated=not ev.safe,
            source_tool=source_tool,
        )
        return GuardrailCheckResult(
            safe=ev.safe,
            score=ev.score,
            limit=ev.limit,
            reason=ev.reason,
            latency_ms=call_res.latency_ms,
            input_tokens=call_res.input_tokens,
        )

    def record_usage(
        self,
        *,
        resolution: str,
        questions: dict[str, dict[str, Any]],
        latency_ms: int,
        input_tokens: int,
        is_retry: bool = False,
        escalated: bool = False,
        source_tool: str | None = None,
        image_size: tuple[int, int] | None = None,
        image_count: int = 1,
    ) -> None:
        """Record usage to usage.jsonl via `record_decision_usage`."""
        normalized_questions = normalize_decision_questions(questions)
        img_w, img_h = image_size if image_size else (None, None)
        record_decision_usage(
            model=self.config.decision_model,
            resolution=resolution,
            questions=normalized_questions,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            is_retry=is_retry,
            escalated=escalated,
            source_tool=source_tool,
            image_width=img_w,
            image_height=img_h,
            image_count=image_count,
        )

    def _call_decisions(
        self,
        *,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
        resolution_label: str,
        expected_noul: dict[str, bool] | None,
        threshold: float | None,
        log_usage: bool = True,
        is_retry: bool = False,
        escalated: bool = False,
        source_tool: str | None = None,
        image_size: tuple[int, int] | None = None,
        image_count: int = 1,
    ) -> DecisionCallResult:
        if not questions:
            raise ValueError("At least one decision question must be provided.")

        merged_expected = extract_expected_noul(questions, expected_noul)
        normalized_questions = normalize_decision_questions(questions)

        start = time.perf_counter()
        response = self.client.decisions.create(
            model=self.config.decision_model,
            input=input_blocks,
            questions=normalized_questions,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        return self._finalize_response(
            response=response,
            latency_ms=latency_ms,
            merged_expected=merged_expected,
            normalized_questions=normalized_questions,
            resolution_label=resolution_label,
            threshold=threshold,
            log_usage=log_usage,
            is_retry=is_retry,
            escalated=escalated,
            source_tool=source_tool,
            image_size=image_size,
            image_count=image_count,
        )

    async def _call_decisions_async(
        self,
        *,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
        resolution_label: str,
        expected_noul: dict[str, bool] | None,
        threshold: float | None,
        log_usage: bool = True,
        is_retry: bool = False,
        escalated: bool = False,
        source_tool: str | None = None,
        image_size: tuple[int, int] | None = None,
        image_count: int = 1,
    ) -> DecisionCallResult:
        if not questions:
            raise ValueError("At least one decision question must be provided.")

        merged_expected = extract_expected_noul(questions, expected_noul)
        normalized_questions = normalize_decision_questions(questions)
        timeout_s = max(1.0, float(self.config.decisions_timeout_s))

        start = time.perf_counter()
        aio_decisions = getattr(getattr(self.client, "aio", None), "decisions", None)
        aio_create = getattr(aio_decisions, "create", None)
        try:
            if aio_create is not None and asyncio.iscoroutinefunction(aio_create):
                response = await asyncio.wait_for(
                    aio_create(
                        model=self.config.decision_model,
                        input=input_blocks,
                        questions=normalized_questions,
                    ),
                    timeout=timeout_s,
                )
            else:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.client.decisions.create,
                        model=self.config.decision_model,
                        input=input_blocks,
                        questions=normalized_questions,
                    ),
                    timeout=timeout_s,
                )
        except asyncio.TimeoutError as exc:
            raise RuntimeError(
                f"Gemini Decisions API timed out after {timeout_s:.1f}s."
            ) from exc

        latency_ms = int((time.perf_counter() - start) * 1000)
        return self._finalize_response(
            response=response,
            latency_ms=latency_ms,
            merged_expected=merged_expected,
            normalized_questions=normalized_questions,
            resolution_label=resolution_label,
            threshold=threshold,
            log_usage=log_usage,
            is_retry=is_retry,
            escalated=escalated,
            source_tool=source_tool,
            image_size=image_size,
            image_count=image_count,
        )

    def _finalize_response(
        self,
        *,
        response: Any,
        latency_ms: int,
        merged_expected: dict[str, bool],
        normalized_questions: dict[str, dict[str, Any]],
        resolution_label: str,
        threshold: float | None,
        log_usage: bool,
        is_retry: bool,
        escalated: bool,
        source_tool: str | None,
        image_size: tuple[int, int] | None,
        image_count: int,
    ) -> DecisionCallResult:
        thresh = (
            threshold
            if threshold is not None
            else self.config.default_confidence_threshold
        )
        answers = self._parse_response_answers(
            response=response,
            expected_noul=merged_expected,
            threshold=thresh,
        )
        input_tokens = self._extract_input_tokens(response)

        if log_usage:
            img_w, img_h = image_size if image_size else (None, None)
            record_decision_usage(
                model=self.config.decision_model,
                resolution=resolution_label,
                questions=normalized_questions,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                is_retry=is_retry,
                escalated=escalated,
                source_tool=source_tool,
                image_width=img_w,
                image_height=img_h,
                image_count=image_count,
            )

        return DecisionCallResult(
            answers=answers,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
        )

    @staticmethod
    def _extract_input_tokens(response: Any) -> int:
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0
        for attr in ("total_input_tokens", "initial_input_tokens", "total_tokens"):
            val = getattr(usage, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        return 0

    @staticmethod
    def _parse_response_answers(
        response: Any,
        expected_noul: dict[str, bool],
        threshold: float,
    ) -> dict[str, DecisionAnswer]:
        raw_answers = getattr(response, "answers", None) or {}
        parsed: dict[str, DecisionAnswer] = {}

        for qid, ans in raw_answers.items():
            ans_type = getattr(ans, "type", None)
            confidence = float(getattr(ans, "confidence", 0.0))

            if ans_type == "noul":
                noul_val = float(getattr(ans, "noul"))
                expected = expected_noul.get(qid, True)
                ev = evaluate_noul(
                    noul=noul_val,
                    expected=expected,
                    threshold=threshold,
                )
                parsed[qid] = DecisionAnswer(
                    type="noul",
                    confidence=ev.confidence,
                    noul=noul_val,
                    zone=ev.zone,
                    p_match=ev.p_match,
                    expected=expected,
                )
            elif ans_type == "choice":
                choice_val = str(getattr(ans, "choice"))
                probs = {
                    str(k): float(v)
                    for k, v in (getattr(ans, "probabilities", None) or {}).items()
                }
                parsed[qid] = DecisionAnswer(
                    type="choice",
                    confidence=confidence,
                    choice=choice_val,
                    probabilities=probs,
                )
            elif ans_type == "score":
                score_val = float(getattr(ans, "score"))
                probs = {
                    str(k): float(v)
                    for k, v in (getattr(ans, "probabilities", None) or {}).items()
                }
                legend = {
                    str(k): str(v)
                    for k, v in (getattr(ans, "legend", None) or {}).items()
                }
                parsed[qid] = DecisionAnswer(
                    type="score",
                    confidence=confidence,
                    score=score_val,
                    probabilities=probs,
                    legend=legend,
                )
            else:
                logger.warning("Unknown answer type for '%s': %r", qid, ans_type)

        return parsed


# --- Decisions-Guided Recovery & AX-Choice Grounding ---


async def attempt_auto_recovery_async(
    *,
    cua_client: CuaDriverClient,
    engine: DecisionEngine,
    cfg: CuaConfig,
    pid: int,
    window_id: int,
    failure_reason: str,
    confidence_threshold: float,
    session: str | None = None,
) -> tuple[bool, str | None]:
    """1-step local Sense -> Decide (`choice`) -> Act micro-loop to dismiss blocking modals/sheets.

    Runs entirely inside the MCP gateway (0 main-LLM turns). Returns `(acted, chosen_label)`.
    """
    list_script = (
        f"const app = await cua.getApp({{ pid: {int(pid)}, windowId: {int(window_id)} }});\n"
        "const btns = await app.query({ role: 'button' });\n"
        "const out = [], seen = new Set();\n"
        "for (const b of btns) {\n"
        "  const lbl = ui.text(b);\n"
        "  if (!lbl || seen.has(lbl) || !b.element_token) continue;\n"
        "  seen.add(lbl);\n"
        "  out.push({ token: b.element_token, label: lbl, role: b.role || 'button' });\n"
        "  if (out.length >= 12) break;\n"
        "}\n"
        "return out;"
    )
    eff_session = session if session else (None if cua_client.is_connected else f"_decisions_rec_{int(time.time() * 1000)}")
    probe = await run_cua_script_async(
        script=list_script,
        client=cua_client,
        max_calls=10,
        timeout_ms=5000,
        session=eff_session,
        inject_prelude=True,
    )
    if not probe.ok or not isinstance(probe.value, list) or not probe.value:
        return False, None

    candidates: list[dict[str, Any]] = [
        c for c in probe.value if isinstance(c, dict) and c.get("token") and c.get("label")
    ]
    if not candidates:
        return False, None

    criteria: dict[str, str] = {
        f"e{i:02d}": f"Click button: {c['label']}"
        for i, c in enumerate(candidates)
    }
    criteria[CATCH_ALL_KEY] = "None of these buttons safely resolves the issue or dismisses a blocking modal."

    choice_q = {
        "recover": {
            "type": "choice",
            "instructions": (
                f"Visual verification failed ({failure_reason}). "
                "Pick ONE button ONLY if clicking it clearly dismisses a blocking modal, "
                "save/open dialog, cookie banner, or alert. Otherwise choose z_other."
            ),
            "criteria": criteria,
        }
    }
    ax_summary = "\n".join(f"- e{i:02d}: [{c['role']}] {c['label']}" for i, c in enumerate(candidates))
    dec = await engine.evaluate_text_async(
        text=f"Visible buttons in target window:\n{ax_summary}",
        questions=choice_q,
        threshold=confidence_threshold,
        log_usage=True,
        source_tool="run_and_decide:auto_recover",
    )
    ans = dec.answers.get("recover")
    if ans is None or ans.type != "choice":
        return False, None

    ev = evaluate_choice(
        choice=ans.choice or CATCH_ALL_KEY,
        confidence=ans.confidence,
        probabilities=ans.probabilities or {},
        threshold=confidence_threshold,
        margin_threshold=cfg.choice_margin_threshold,
    )
    if not ev.accepted:
        return False, None

    idx = int(ev.choice[1:]) if ev.choice.startswith("e") and ev.choice[1:].isdigit() else -1
    if idx < 0 or idx >= len(candidates):
        return False, None

    chosen = candidates[idx]
    click_script = (
        f"const app = await cua.getApp({{ pid: {int(pid)}, windowId: {int(window_id)} }});\n"
        f"await app.click({json.dumps(chosen['token'])});\n"
        "await cua.sleep(200);\n"
        "return true;"
    )
    act_res = await run_cua_script_async(
        script=click_script,
        client=cua_client,
        max_calls=10,
        timeout_ms=5000,
        session=eff_session,
        inject_prelude=False,
    )
    return act_res.ok, str(chosen["label"])
