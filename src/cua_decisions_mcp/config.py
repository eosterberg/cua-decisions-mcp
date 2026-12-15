"""Minimal configuration for the Gemini Decisions API MCP wrapper."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def _get_float_env(var_name: str, default: float) -> float:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _resolve_cua_driver_path() -> str:
    env_path = os.environ.get("CUA_DRIVER_PATH", "").strip()
    if env_path:
        return str(Path(env_path).expanduser())
    which_path = shutil.which("cua-driver")
    if which_path:
        return which_path
    local_bin = Path.home() / ".local" / "bin" / "cua-driver"
    if local_bin.is_file():
        return str(local_bin)
    return "cua-driver"


@dataclass(frozen=True)
class CuaConfig:
    """Immutable runtime configuration loaded from environment variables."""

    gemini_api_key: str = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY", "").strip()
    )
    decision_model: str = "gemini-decision-1"
    api_version: str = "v1beta"
    cua_driver_path: str = field(default_factory=_resolve_cua_driver_path)

    default_confidence_threshold: float = field(
        default_factory=lambda: _get_float_env("CUA_DEFAULT_CONFIDENCE", 0.85)
    )
    choice_margin_threshold: float = field(
        default_factory=lambda: _get_float_env("CUA_CHOICE_MARGIN", 0.20)
    )
    destructive_score_limit: float = field(
        default_factory=lambda: _get_float_env("CUA_DESTRUCTIVE_SCORE_LIMIT", 2.2)
    )


def load_config() -> CuaConfig:
    """Load fresh configuration from the current environment."""
    return CuaConfig()
