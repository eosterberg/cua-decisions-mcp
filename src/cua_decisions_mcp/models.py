"""Pydantic schemas for the Gemini Decisions API MCP gateway.

Models keep full typed fields for Python callers and tests, while `@model_serializer`
emits compact JSON over MCP (stripping `null` fields, rounding floats, omitting
redundant `legend` / passing `probabilities` / passing `image_path`) to minimize
compounding multi-turn LLM input tokens (~80% smaller tool results).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_serializer


def _r3(val: float) -> float:
    return round(val, 3)


def _compact_answer_dict(ans: DecisionAnswer, *, include_probs: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": ans.type,
        "confidence": _r3(ans.confidence),
    }
    if ans.type == "noul":
        if ans.zone is not None:
            out["zone"] = ans.zone
        if ans.zone != "PASS":
            if ans.p_match is not None:
                out["p_match"] = _r3(ans.p_match)
            if ans.expected is not None:
                out["expected"] = ans.expected
    elif ans.type == "choice":
        if ans.choice is not None:
            out["choice"] = ans.choice
        if include_probs and ans.probabilities:
            out["probabilities"] = {k: _r3(v) for k, v in ans.probabilities.items()}
    elif ans.type == "score":
        if ans.score is not None:
            out["score"] = _r3(ans.score)
        if include_probs and ans.probabilities:
            out["probabilities"] = {k: _r3(v) for k, v in ans.probabilities.items()}
    return out


class HealthCheckResult(BaseModel):
    """Status of the Gemini Decisions API MCP server."""

    api_key_present: bool
    model: str
    api_version: str
    default_confidence_threshold: float
    destructive_score_limit: float
    usage_log_path: str
    persistent_cua_driver: bool = False


class DecisionAnswer(BaseModel):
    """Normalized answer returned by Gemini Decisions API for a single question."""

    type: Literal["noul", "choice", "score"]
    confidence: float
    noul: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    score: float | None = None
    legend: dict[str, str] | None = None
    # Polarity / evaluation metadata
    zone: Literal["PASS", "FAIL", "UNCERTAIN"] | None = None
    p_match: float | None = None
    expected: bool | None = None

    @model_serializer(mode="plain")
    def _serialize_compact(self) -> dict[str, Any]:
        return _compact_answer_dict(self, include_probs=False)


class DecisionResult(BaseModel):
    """Result of decide_on_image, capture_and_decide, or decide_on_text."""

    passed: bool
    escalate_to_vision: bool
    escalation_reason: str | None = None
    model: str | None = None
    answers: dict[str, DecisionAnswer] = Field(default_factory=dict)
    resolution_used: Literal["low", "medium", "high", "text", "none"] = "low"
    latency_ms: int = 0
    capture_latency_ms: int = 0
    input_tokens: int = 0
    estimated_llm_tokens_saved: int = 0
    image_path: str | None = None
    before_image_path: str | None = None
    pid: int | None = None
    window_id: int | None = None
    window_title: str | None = None

    @model_serializer(mode="plain")
    def _serialize_compact(self) -> dict[str, Any]:
        return self._to_compact_dict()

    def _to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "passed": self.passed,
            "escalate_to_vision": self.escalate_to_vision,
        }
        if self.escalation_reason:
            out["escalation_reason"] = self.escalation_reason
        if self.answers:
            include_probs = not self.passed
            out["answers"] = {
                qid: _compact_answer_dict(ans, include_probs=include_probs)
                for qid, ans in self.answers.items()
            }
        if self.window_title:
            out["window_title"] = self.window_title
        if self.pid is not None:
            out["pid"] = self.pid
        if self.window_id is not None:
            out["window_id"] = self.window_id
        # Only expose screenshot paths when the main LLM actually needs to inspect them
        if self.escalate_to_vision and self.image_path:
            out["image_path"] = self.image_path
        if self.escalate_to_vision and self.before_image_path:
            out["before_image_path"] = self.before_image_path
        if self.latency_ms > 0:
            out["latency_ms"] = self.latency_ms
        return out


class RunAndDecideResult(DecisionResult):
    """Combined result of running a cua-driver JS script and optional Decisions verification."""

    script_ok: bool
    script_value: Any = None
    script_elapsed_ms: int = 0
    script_driver_calls: int = 0
    script_error: str | None = None
    total_elapsed_ms: int = 0
    guardrail_blocked: bool = False
    guardrail_score: float | None = None
    recovered: bool = False
    recovery_action: str | None = None

    @classmethod
    def from_decision(
        cls,
        decision: DecisionResult,
        *,
        script_ok: bool,
        script_value: Any = None,
        script_elapsed_ms: int = 0,
        script_driver_calls: int = 0,
        script_error: str | None = None,
        total_elapsed_ms: int = 0,
        guardrail_blocked: bool = False,
        guardrail_score: float | None = None,
        recovered: bool = False,
        recovery_action: str | None = None,
    ) -> RunAndDecideResult:
        return cls(
            passed=decision.passed,
            escalate_to_vision=decision.escalate_to_vision,
            escalation_reason=decision.escalation_reason,
            model=decision.model,
            answers=decision.answers,
            resolution_used=decision.resolution_used,
            latency_ms=decision.latency_ms,
            capture_latency_ms=decision.capture_latency_ms,
            input_tokens=decision.input_tokens,
            estimated_llm_tokens_saved=decision.estimated_llm_tokens_saved,
            image_path=decision.image_path,
            before_image_path=decision.before_image_path,
            pid=decision.pid,
            window_id=decision.window_id,
            window_title=decision.window_title,
            script_ok=script_ok,
            script_value=script_value,
            script_elapsed_ms=script_elapsed_ms,
            script_driver_calls=script_driver_calls,
            script_error=script_error,
            total_elapsed_ms=total_elapsed_ms,
            guardrail_blocked=guardrail_blocked,
            guardrail_score=guardrail_score,
            recovered=recovered,
            recovery_action=recovery_action,
        )

    @model_serializer(mode="plain")
    def _serialize_compact(self) -> dict[str, Any]:
        out = self._to_compact_dict()
        out["script_ok"] = self.script_ok
        if self.script_value is not None:
            out["script_value"] = self.script_value
        if self.script_error:
            out["script_error"] = self.script_error
        if self.guardrail_blocked:
            out["guardrail_blocked"] = True
        if self.guardrail_score is not None:
            out["guardrail_score"] = _r3(self.guardrail_score)
        if self.recovered:
            out["recovered"] = True
        if self.recovery_action:
            out["recovery_action"] = self.recovery_action
        if self.total_elapsed_ms > 0:
            out["total_elapsed_ms"] = self.total_elapsed_ms
        return out


class BatchDecisionResult(BaseModel):
    """Batched result from evaluating multiple texts concurrently in one `decide_on_text` call."""

    all_passed: bool
    results: list[DecisionResult] = Field(default_factory=list)
    total_latency_ms: int = 0
    total_input_tokens: int = 0

    @model_serializer(mode="plain")
    def _serialize_compact(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "results": [r._to_compact_dict() for r in self.results],
            "total_latency_ms": self.total_latency_ms,
        }


class FindAndActResult(BaseModel):
    """Result of 1-turn AX-choice element grounding + execution (+ optional visual verify)."""

    acted: bool
    passed: bool
    escalate_to_vision: bool = False
    chosen_label: str | None = None
    chosen_role: str | None = None
    choice_confidence: float | None = None
    reason: str | None = None
    candidates: list[str] | None = None
    pid: int | None = None
    window_id: int | None = None
    window_title: str | None = None
    verification: DecisionResult | None = None
    total_elapsed_ms: int = 0

    @model_serializer(mode="plain")
    def _serialize_compact(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "acted": self.acted,
            "passed": self.passed,
        }
        if self.escalate_to_vision:
            out["escalate_to_vision"] = True
        if self.chosen_label:
            out["chosen_label"] = self.chosen_label
        if self.chosen_role:
            out["chosen_role"] = self.chosen_role
        if self.choice_confidence is not None:
            out["choice_confidence"] = _r3(self.choice_confidence)
        if self.reason:
            out["reason"] = self.reason
        if self.candidates:
            out["candidates"] = self.candidates
        if self.window_title:
            out["window_title"] = self.window_title
        if self.pid is not None:
            out["pid"] = self.pid
        if self.window_id is not None:
            out["window_id"] = self.window_id
        if self.verification is not None:
            out["verification"] = self.verification._to_compact_dict()
        if self.total_elapsed_ms > 0:
            out["total_elapsed_ms"] = self.total_elapsed_ms
        return out
