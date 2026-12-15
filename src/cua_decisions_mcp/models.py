"""Pydantic schemas for the minimal Gemini Decisions API MCP wrapper."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthCheckResult(BaseModel):
    """Status of the Gemini Decisions API MCP server."""

    api_key_present: bool
    model: str
    api_version: str
    default_confidence_threshold: float
    destructive_score_limit: float
    usage_log_path: str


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


class DecisionResult(BaseModel):
    """Result of decide_on_image, capture_and_decide, or decide_on_text."""

    passed: bool
    escalate_to_vision: bool
    escalation_reason: str | None = None
    model: str | None = None
    answers: dict[str, DecisionAnswer] = Field(default_factory=dict)
    resolution_used: Literal["low", "medium", "high", "text"] = "low"
    latency_ms: int = 0
    capture_latency_ms: int = 0
    input_tokens: int = 0
    estimated_llm_tokens_saved: int = 0
    image_path: str | None = None
    before_image_path: str | None = None
    pid: int | None = None
    window_id: int | None = None
    window_title: str | None = None


class RunAndDecideResult(DecisionResult):
    """Combined result of running a cua-driver JS script and visually verifying with Decisions API."""

    script_ok: bool
    script_value: Any = None
    script_elapsed_ms: int = 0
    script_driver_calls: int = 0
    script_error: str | None = None
    total_elapsed_ms: int = 0
