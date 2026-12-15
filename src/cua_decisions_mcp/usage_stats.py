"""Lightweight JSONL usage logger and terminal summary for Gemini Decisions API calls,
including estimated main-LLM vision/reasoning token and cost savings.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("cua_decisions_mcp.usage_stats")

# Paid Tier pricing for gemini-decision-2: $0.10 per 1M input tokens, $0 output
INPUT_COST_PER_1M_USD = 0.10

# Conservative frontier LLM reference pricing (e.g. Gemini Pro / Claude Sonnet class)
# Used to estimate cost avoided when Decisions handles verification instead of main LLM.
LLM_INPUT_COST_PER_1M_USD = 2.00
LLM_OUTPUT_COST_PER_1M_USD = 12.00

# Baseline token estimates avoided on the main LLM per non-escalated verification:
# - Typical macOS window screenshot sent to main LLM vision: ~1,120–2,048 tokens (default ~1,350)
# - Avoided prompt/tool-result input overhead for a visual check turn: ~350 input tokens
# - Avoided main-LLM reasoning + verification output tokens: ~250 output tokens
DEFAULT_LLM_VISION_TOKENS = 1350
LLM_VERIFY_TURN_INPUT_OVERHEAD = 350
LLM_VERIFY_TURN_OUTPUT_TOKENS = 250
# Conservative multiplier for rolling chat history retention (a screenshot sent to the main
# LLM stays in context for subsequent turns in the same conversation).
MULTI_TURN_CONTEXT_FACTOR = 3


def default_usage_log_path() -> Path:
    custom = os.environ.get("CUA_USAGE_LOG", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".local" / "share" / "cua-decisions-mcp" / "usage.jsonl"


def estimate_llm_vision_tokens(
    image_width: int | None = None,
    image_height: int | None = None,
) -> int:
    """Estimate vision tokens a frontier LLM would spend inspecting a screenshot directly."""
    if image_width and image_height and image_width > 0 and image_height > 0:
        pixels = image_width * image_height
        # ~750 px/token approximates tiled/high-detail vision token budgets (1120..2048).
        return max(1120, min(2048, int(round(pixels / 750.0))))
    return DEFAULT_LLM_VISION_TOKENS


def estimate_llm_tokens_saved(
    *,
    resolution: str,
    input_tokens: int = 0,
    is_retry: bool = False,
    escalated: bool = False,
    image_width: int | None = None,
    image_height: int | None = None,
    image_count: int = 1,
) -> tuple[int, int, int]:
    """Return (saved_input_tokens, saved_output_tokens, total_direct_saved_tokens).

    - Retries (`is_retry=True`) return (0, 0, 0) so a single verification isn't double-counted.
    - Escalations (`escalated=True`) return (0, 0, 0) because the main LLM still inspected the image.
    """
    if is_retry or escalated:
        return 0, 0, 0

    if resolution == "text":
        saved_in = max(300, input_tokens)
        saved_out = LLM_VERIFY_TURN_OUTPUT_TOKENS
    else:
        vision_tok = estimate_llm_vision_tokens(image_width, image_height) * max(1, image_count)
        saved_in = vision_tok + LLM_VERIFY_TURN_INPUT_OVERHEAD
        saved_out = LLM_VERIFY_TURN_OUTPUT_TOKENS

    return saved_in, saved_out, saved_in + saved_out


def record_decision_usage(
    *,
    model: str,
    resolution: str,
    questions: dict[str, dict[str, Any]],
    latency_ms: int,
    input_tokens: int,
    is_retry: bool = False,
    escalated: bool = False,
    source_tool: str | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    image_count: int = 1,
    log_path: Path | None = None,
) -> None:
    """Append a single compact JSONL record for a Decisions API call."""
    target = log_path or default_usage_log_path()
    q_summary = {
        qid: str(q.get("type", "unknown"))
        for qid, q in questions.items()
    }
    saved_in, saved_out, saved_total = estimate_llm_tokens_saved(
        resolution=resolution,
        input_tokens=input_tokens,
        is_retry=is_retry,
        escalated=escalated,
        image_width=image_width,
        image_height=image_height,
        image_count=image_count,
    )
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "resolution": resolution,
        "input_tokens": input_tokens,
        "latency_ms": latency_ms,
        "question_count": len(questions),
        "questions": q_summary,
        "is_retry": is_retry,
        "escalated": escalated,
        "est_llm_saved_input_tokens": saved_in,
        "est_llm_saved_output_tokens": saved_out,
        "est_llm_saved_tokens": saved_total,
    }
    if source_tool:
        record["source_tool"] = source_tool
    if image_width and image_height:
        record["image_width"] = image_width
        record["image_height"] = image_height
    if image_count > 1:
        record["image_count"] = image_count

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.debug("Failed to write usage log %s: %s", target, exc)


def _parse_ts(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        return None


def _compute_record_savings(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich records (including legacy rows without savings fields) with inferred retry & savings."""
    enriched: list[dict[str, Any]] = []
    prev_rec: dict[str, Any] | None = None
    prev_ts: datetime | None = None

    for raw in records:
        r = dict(raw)
        cur_ts = _parse_ts(r.get("ts"))

        if "is_retry" in r:
            is_retry = bool(r["is_retry"])
        else:
            # Heuristic for legacy rows: medium call within <= 4s of low call with same questions
            is_retry = False
            if (
                prev_rec is not None
                and r.get("resolution") == "medium"
                and prev_rec.get("resolution") == "low"
                and r.get("questions") == prev_rec.get("questions")
                and cur_ts is not None
                and prev_ts is not None
                and 0 <= (cur_ts - prev_ts).total_seconds() <= 4.0
            ):
                is_retry = True
        r["is_retry"] = is_retry

        escalated = bool(r.get("escalated", False))
        r["escalated"] = escalated

        if "est_llm_saved_input_tokens" in r and "est_llm_saved_output_tokens" in r:
            saved_in = int(r["est_llm_saved_input_tokens"])
            saved_out = int(r["est_llm_saved_output_tokens"])
            saved_total = int(r.get("est_llm_saved_tokens", saved_in + saved_out))
        else:
            saved_in, saved_out, saved_total = estimate_llm_tokens_saved(
                resolution=str(r.get("resolution", "low")),
                input_tokens=int(r.get("input_tokens", 0)),
                is_retry=is_retry,
                escalated=escalated,
                image_width=r.get("image_width"),
                image_height=r.get("image_height"),
                image_count=int(r.get("image_count", 1)),
            )
            r["est_llm_saved_input_tokens"] = saved_in
            r["est_llm_saved_output_tokens"] = saved_out
            r["est_llm_saved_tokens"] = saved_total

        enriched.append(r)
        prev_rec = r
        prev_ts = cur_ts

    return enriched


def _extract_latest_run(
    records: list[dict[str, Any]],
    gap_seconds: float = 60.0,
) -> list[dict[str, Any]]:
    """Group trailing records separated by at most `gap_seconds` into the latest task/run."""
    if not records:
        return []
    run: list[dict[str, Any]] = [records[-1]]
    anchor_ts = _parse_ts(records[-1].get("ts"))
    for rec in reversed(records[:-1]):
        rec_ts = _parse_ts(rec.get("ts"))
        if anchor_ts is not None and rec_ts is not None:
            if (anchor_ts - rec_ts).total_seconds() <= gap_seconds:
                run.append(rec)
                anchor_ts = rec_ts
            else:
                break
        else:
            break
    run.reverse()
    return run


@dataclass(frozen=True)
class SavingsAggregate:
    calls: int
    verifications: int
    decisions_input_tokens: int
    decisions_cost_usd: float
    est_llm_saved_input_tokens: int
    est_llm_saved_output_tokens: int
    est_llm_saved_tokens_direct: int
    est_llm_saved_tokens_multiturn: int
    est_llm_cost_avoided_usd: float
    est_net_cost_saved_usd: float
    avg_latency_ms: float


def _aggregate_records(records: list[dict[str, Any]]) -> SavingsAggregate:
    calls = len(records)
    verifications = sum(1 for r in records if not r.get("is_retry", False))
    dec_tokens = sum(int(r.get("input_tokens", 0)) for r in records)
    dec_cost = (dec_tokens / 1_000_000.0) * INPUT_COST_PER_1M_USD

    saved_in = sum(int(r.get("est_llm_saved_input_tokens", 0)) for r in records)
    saved_out = sum(int(r.get("est_llm_saved_output_tokens", 0)) for r in records)
    saved_direct = saved_in + saved_out
    # Multi-turn: input image/context stays in history for ~MULTI_TURN_CONTEXT_FACTOR turns
    saved_multiturn = (saved_in * MULTI_TURN_CONTEXT_FACTOR) + saved_out

    llm_cost_avoided = (
        (saved_in / 1_000_000.0) * LLM_INPUT_COST_PER_1M_USD
        + (saved_out / 1_000_000.0) * LLM_OUTPUT_COST_PER_1M_USD
    )
    net_saved = llm_cost_avoided - dec_cost
    total_lat = sum(int(r.get("latency_ms", 0)) for r in records)
    avg_lat = (total_lat / calls) if calls else 0.0

    return SavingsAggregate(
        calls=calls,
        verifications=verifications,
        decisions_input_tokens=dec_tokens,
        decisions_cost_usd=dec_cost,
        est_llm_saved_input_tokens=saved_in,
        est_llm_saved_output_tokens=saved_out,
        est_llm_saved_tokens_direct=saved_direct,
        est_llm_saved_tokens_multiturn=saved_multiturn,
        est_llm_cost_avoided_usd=llm_cost_avoided,
        est_net_cost_saved_usd=net_saved,
        avg_latency_ms=avg_lat,
    )


@dataclass(frozen=True)
class UsageSummary:
    total_calls: int
    total_input_tokens: int
    estimated_cost_usd: float
    avg_latency_ms: float
    total_questions: int
    by_question_type: dict[str, int]
    by_resolution: dict[str, int]
    recent_records: list[dict[str, Any]]
    all_time_savings: SavingsAggregate
    latest_run_savings: SavingsAggregate
    latest_run_records: list[dict[str, Any]]


def summarize_usage(
    log_path: Path | None = None,
    recent_n: int = 10,
    run_gap_seconds: float = 60.0,
) -> UsageSummary:
    """Read usage.jsonl and return aggregated statistics including LLM savings estimates."""
    target = log_path or default_usage_log_path()
    empty_agg = _aggregate_records([])
    if not target.exists():
        return UsageSummary(
            total_calls=0,
            total_input_tokens=0,
            estimated_cost_usd=0.0,
            avg_latency_ms=0.0,
            total_questions=0,
            by_question_type={},
            by_resolution={},
            recent_records=[],
            all_time_savings=empty_agg,
            latest_run_savings=empty_agg,
            latest_run_records=[],
        )

    raw_records: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw_records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    records = _compute_record_savings(raw_records)
    all_agg = _aggregate_records(records)
    latest_run = _extract_latest_run(records, gap_seconds=run_gap_seconds)
    latest_agg = _aggregate_records(latest_run)

    q_types: Counter[str] = Counter()
    res_counts: Counter[str] = Counter()
    total_questions = 0

    for r in records:
        res_counts[str(r.get("resolution", "unknown"))] += 1
        qs = r.get("questions") or {}
        total_questions += len(qs)
        for qtype in qs.values():
            q_types[str(qtype)] += 1

    return UsageSummary(
        total_calls=all_agg.calls,
        total_input_tokens=all_agg.decisions_input_tokens,
        estimated_cost_usd=all_agg.decisions_cost_usd,
        avg_latency_ms=all_agg.avg_latency_ms,
        total_questions=total_questions,
        by_question_type=dict(q_types),
        by_resolution=dict(res_counts),
        recent_records=records[-recent_n:],
        all_time_savings=all_agg,
        latest_run_savings=latest_agg,
        latest_run_records=latest_run,
    )


def main(argv: list[str] | None = None) -> None:
    """Print a compact Decisions API usage & LLM savings dashboard to stdout."""
    parser = argparse.ArgumentParser(
        description="Show Gemini Decisions API usage and estimated LLM token savings."
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=10,
        help="Number of recent API calls to display (default: 10).",
    )
    parser.add_argument(
        "--run-gap",
        type=float,
        default=60.0,
        help="Max gap in seconds between calls belonging to the latest run (default: 60).",
    )
    args = parser.parse_args(argv)

    path = default_usage_log_path()
    s = summarize_usage(path, recent_n=args.recent, run_gap_seconds=args.run_gap)
    all_s = s.all_time_savings
    run_s = s.latest_run_savings

    print(f"=== Gemini Decisions API Usage ({path}) ===")
    if run_s.calls > 0:
        print("\n--- Latest Run (grouped within " f"{int(args.run_gap)}s) ---")
        print(
            f"Decisions calls     : {run_s.calls} "
            f"({run_s.verifications} verification(s), avg {run_s.avg_latency_ms:.0f} ms)"
        )
        print(
            f"Decisions tokens    : {run_s.decisions_input_tokens:,} "
            f"(${run_s.decisions_cost_usd:.6f} @ $0.10/1M)"
        )
        print(
            f"Est. LLM tok saved  : ~{run_s.est_llm_saved_tokens_direct:,} direct "
            f"(~{run_s.est_llm_saved_input_tokens:,} in + ~{run_s.est_llm_saved_output_tokens:,} out)"
        )
        print(
            f"Est. multi-turn ctx : ~{run_s.est_llm_saved_tokens_multiturn:,} tok "
            f"(assuming {MULTI_TURN_CONTEXT_FACTOR}x history retention)"
        )
        print(
            f"Est. LLM cost saved : ~${run_s.est_llm_cost_avoided_usd:.6f} "
            f"(net ~${run_s.est_net_cost_saved_usd:.6f} vs $2/$12 frontier ref)"
        )

    print("\n--- All-Time Totals ---")
    print(
        f"Total API calls     : {s.total_calls} "
        f"({all_s.verifications} verification(s))"
    )
    print(f"Total questions     : {s.total_questions}")
    print(f"Total input tokens  : {s.total_input_tokens:,}")
    print(f"Estimated cost (USD): ${s.estimated_cost_usd:.6f} (@ $0.10 / 1M input tokens)")
    print(
        f"Est. LLM tok saved  : ~{all_s.est_llm_saved_tokens_direct:,} direct "
        f"(~{all_s.est_llm_saved_tokens_multiturn:,} incl. {MULTI_TURN_CONTEXT_FACTOR}x multi-turn ctx)"
    )
    print(
        f"Est. LLM cost saved : ~${all_s.est_llm_cost_avoided_usd:.6f} "
        f"(net ~${all_s.est_net_cost_saved_usd:.6f})"
    )
    print(f"Avg latency         : {s.avg_latency_ms:.0f} ms")
    print(f"By resolution       : {s.by_resolution}")
    print(f"By question type    : {s.by_question_type}")
    if s.recent_records:
        print("\nRecent calls:")
        for r in s.recent_records:
            qs = ", ".join(f"{k}:{v}" for k, v in (r.get("questions") or {}).items())
            tag = ""
            if r.get("is_retry"):
                tag = " [retry]"
            elif r.get("escalated"):
                tag = " [escalated]"
            else:
                tag = f" [saved~{int(r.get('est_llm_saved_tokens', 0)):,} LLM tok]"
            print(
                f"  {r.get('ts')} | res={r.get('resolution')} | "
                f"{r.get('latency_ms')} ms | {r.get('input_tokens')} tok{tag} | [{qs}]"
            )


if __name__ == "__main__":
    main()
