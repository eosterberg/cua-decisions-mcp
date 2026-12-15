"""Thin wrapper around google-genai v1beta Decisions API (gemini-decision-2)
with cua-driver script/window helpers, image resizing/encoding, question normalization,
and polarity/margin/risk evaluation.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from google import genai
from PIL import Image

from .config import CuaConfig, load_config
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
    """Structured result from invoking `cua-driver call run_script`."""

    ok: bool
    value: Any = None
    elapsed_ms: int = 0
    driver_calls: int = 0
    error: str | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)


MAX_PASSTHROUGH_JPEG_BYTES = 512_000


def _run_cua_cli(
    *,
    tool: str,
    payload: dict[str, Any],
    cua_driver_path: str = "cua-driver",
    timeout_s: float = 10.0,
) -> tuple[subprocess.CompletedProcess[str], int]:
    """Run `cua-driver call <tool> <json>` and return (CompletedProcess, elapsed_ms)."""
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


def run_cua_script(
    *,
    script: str,
    max_calls: int = 100,
    timeout_ms: int = 30000,
    session: str | None = None,
    cua_driver_path: str = "cua-driver",
) -> CuaScriptResult:
    """Execute a JavaScript automation flow through the running `cua-driver` daemon."""
    payload: dict[str, Any] = {
        "script": script,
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

    if parsed is not None:
        ok = bool(parsed.get("ok", proc.returncode == 0))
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
                parts.append(f"line {err_obj['line']}")
            if err_obj.get("op"):
                parts.append(str(err_obj["op"]))
            prefix = f"({', '.join(parts)}) " if parts else ""
            err_msg = f"{prefix}{err_obj.get('message') or json.dumps(err_obj)}"
        else:
            err_msg = str(err_obj or (proc.stderr or raw_out).strip() or "run_script failed")
        return CuaScriptResult(
            ok=False,
            value=parsed.get("value"),
            elapsed_ms=elapsed,
            driver_calls=driver_calls,
            error=err_msg,
            calls=calls,
        )

    if proc.returncode != 0:
        err = (proc.stderr or raw_out or f"exit {proc.returncode}").strip()
        return CuaScriptResult(
            ok=False,
            elapsed_ms=wall_ms,
            error=f"cua-driver run_script failed (exit {proc.returncode}): {err}",
        )

    return CuaScriptResult(ok=True, value=raw_out or None, elapsed_ms=wall_ms)


def resolve_target_window_info(
    *,
    pid: int | None = None,
    window_id: int | None = None,
    app_name: str | None = None,
    cua_driver_path: str = "cua-driver",
    timeout_s: float = 5.0,
) -> tuple[int, int, str | None]:
    """Resolve `(pid, window_id, window_title)` from explicit IDs or by looking up the frontmost window via `list_windows`."""
    if pid is not None and window_id is not None:
        return pid, window_id, None

    if pid is None and not app_name:
        raise ValueError("Provide either (pid and window_id), pid, or app_name.")

    payload: dict[str, Any] = {}
    if pid is not None:
        payload["pid"] = pid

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

    candidates: list[dict[str, Any]] = []
    target_lower = app_name.strip().lower() if app_name else None

    for w in windows:
        if not isinstance(w, dict):
            continue
        if pid is not None and w.get("pid") != pid:
            continue
        bounds = w.get("bounds") or {}
        if float(bounds.get("width", 0) or 0) <= 0 or float(bounds.get("height", 0) or 0) <= 0:
            continue
        if target_lower is not None:
            w_app = str(w.get("app_name") or "").strip().lower()
            if w_app != target_lower and target_lower not in w_app:
                continue
        candidates.append(w)

    if not candidates:
        desc = f"app_name={app_name!r}" if app_name else f"pid={pid}"
        raise RuntimeError(f"No visible window found for {desc}.")

    def _rank(w: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
        w_app = str(w.get("app_name") or "").strip().lower()
        exact_app = 0 if (target_lower is None or w_app == target_lower) else 1
        on_screen = 0 if w.get("is_on_screen") else 1
        on_space = 0 if w.get("on_current_space") else 1
        layer_val = 0 if w.get("layer", 0) == 0 else 1
        has_title = 0 if str(w.get("title") or "").strip() else 1
        z_raw = w.get("z_index")
        z_val = int(z_raw) if isinstance(z_raw, (int, float)) else 999999
        return (exact_app, on_screen, on_space, layer_val, has_title, z_val)

    best = min(candidates, key=_rank)
    res_pid = int(best["pid"])
    res_wid = int(best["window_id"])
    raw_title = best.get("title")
    res_title = str(raw_title).strip() if raw_title else None
    return res_pid, res_wid, (res_title or None)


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
    """Capture a single window screenshot via the running `cua-driver` daemon.

    Uses `include_accessibility_tree=False`, `display_only=True`, and an isolated
    session (`_decisions_capture`) so the caller's AX snapshots and element_tokens
    are never invalidated.
    """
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


def load_and_encode_image_with_size(
    image_path: str | Path,
    resolution: Literal["low", "medium", "high"] = "low",
    quality: int = 82,
) -> tuple[bytes, int, int]:
    """Load an image file, downscale for the target resolution tier, JPEG-encode,
    and return `(jpeg_bytes, original_width, original_height)`.

    Fast path: if the file is already an RGB/L JPEG within the tier's max width and size
    budget (e.g. written directly by `cua-driver` with `screenshot_format="jpeg"`), return
    the raw bytes without decoding or re-encoding pixels.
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
    """Merge inline `expected` flags inside question dicts with explicit `expected_noul`.

    Explicit `expected_noul` entries take precedence over inline `expected`.
    """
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
    """Normalize caller-provided question dicts into Gemini Decisions API format.

    Accepts canonical `{"type": "noul"|"choice"|"score", "instructions": "...", "criteria": ...}`
    as well as shorthand `{"question": "...", "true_description": "...", "false_description": "..."}`
    and optional inline `{"expected": false}` (stripped before API submission).
    """
    needs_norm = any(
        "type" not in q
        or ("instructions" not in q and "question" in q)
        or "true_description" in q
        or "false_description" in q
        or "expected" in q
        for q in questions.values()
    )
    if not needs_norm:
        return questions

    normalized: dict[str, dict[str, Any]] = {}
    for qid, raw_q in questions.items():
        q = dict(raw_q)
        q.pop("expected", None)
        if "instructions" not in q and "question" in q:
            q["instructions"] = q.pop("question")

        # Normalize common LLM shorthands for score questions
        scale_or_labels = q.pop("scale", None) or q.pop("labels", None)
        if "criteria" not in q and isinstance(scale_or_labels, list) and scale_or_labels:
            q["criteria"] = [str(item) for item in scale_or_labels]
        q.pop("min_score", None)
        q.pop("max_score", None)
        q.pop("min", None)
        q.pop("max", None)

        if "type" not in q:
            if "choices" in q:
                q["type"] = "choice"
            elif isinstance(q.get("criteria"), list):
                q["type"] = "score"
            else:
                q["type"] = "noul"

        if q.get("type") == "score" and not q.get("criteria"):
            q["criteria"] = [
                "1: Completely safe / read-only",
                "2: Low impact / easily reversible",
                "3: Moderate state change",
                "4: Significant / hard to reverse",
                "5: Irreversible data loss or destructive",
            ]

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
    """Wrapper for Gemini Decisions API (`gemini-decision-2` on `v1beta`)."""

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

    def build_image_input(
        self,
        jpeg_bytes: bytes,
        resolution: Literal["low", "medium", "high"] = "low",
        text_context: str | None = None,
        before_jpeg_bytes: bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Encode JPEG bytes as inline base64 image block(s) (plus optional text context).

        When `before_jpeg_bytes` is provided, emits explicitly labeled BEFORE and AFTER
        screenshot blocks for stateless 1-step visual comparison.
        """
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
        """Send an image (or before/after pair + optional text context) + questions to gemini-decision-2."""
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
        """Send text context (e.g. cua-driver AX tree) + questions to gemini-decision-2."""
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
