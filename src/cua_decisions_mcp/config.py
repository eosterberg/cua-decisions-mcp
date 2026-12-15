"""Minimal configuration for the Gemini Decisions API MCP wrapper."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_DECISION_MODEL = "gemini-decision-2"
SUPPORTED_DECISION_MODELS = ("gemini-decision-2", "gemini-decision-1")


def _load_dotenv_file(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    if not path.is_file():
        return
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ.setdefault(key, val)


def _load_dotenv_into_env(dotenv_path: Path | None = None) -> None:
    """Load .env from explicit path, cwd, or repo root (process env always takes precedence)."""
    if dotenv_path is not None:
        _load_dotenv_file(dotenv_path)
        return
    _load_dotenv_file(Path.cwd() / ".env")
    repo_env = Path(__file__).resolve().parents[2] / ".env"
    if repo_env != Path.cwd() / ".env":
        _load_dotenv_file(repo_env)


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


def _get_decision_model_env() -> str:
    raw = os.environ.get("CUA_DECISION_MODEL", "").strip()
    if not raw:
        return DEFAULT_DECISION_MODEL
    if raw.startswith("models/"):
        raw = raw[len("models/") :]
    return raw or DEFAULT_DECISION_MODEL


@dataclass(frozen=True)
class CuaConfig:
    """Immutable runtime configuration loaded from environment variables."""

    gemini_api_key: str = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY", "").strip()
    )
    decision_model: str = field(default_factory=_get_decision_model_env)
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


def load_config(dotenv_path: Path | None = None) -> CuaConfig:
    """Load fresh configuration from the current environment (and optional .env fallback)."""
    _load_dotenv_into_env(dotenv_path=dotenv_path)
    return CuaConfig()
