"""Configuration for the Gemini Decisions API MCP gateway."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_DECISION_MODEL = "gemini-decision-2"
_DOTENV_LOADED = False
_CACHED_CONFIG: tuple[tuple[str, ...], CuaConfig] | None = None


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
    global _DOTENV_LOADED
    if dotenv_path is not None:
        _load_dotenv_file(dotenv_path)
        return
    if _DOTENV_LOADED:
        return
    _load_dotenv_file(Path.cwd() / ".env")
    repo_env = Path(__file__).resolve().parents[2] / ".env"
    if repo_env != Path.cwd() / ".env":
        _load_dotenv_file(repo_env)
    _DOTENV_LOADED = True


def _get_float_env(var_name: str, default: float) -> float:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_bool_env(var_name: str, default: bool) -> bool:
    raw = os.environ.get(var_name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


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


def default_debug_log_path() -> Path:
    custom = os.environ.get("CUA_DEBUG_LOG", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".local" / "share" / "cua-decisions-mcp" / "debug.log"


def _env_fingerprint() -> tuple[str, ...]:
    return (
        os.environ.get("GEMINI_API_KEY", ""),
        os.environ.get("CUA_DRIVER_PATH", ""),
        os.environ.get("CUA_DEFAULT_CONFIDENCE", ""),
        os.environ.get("CUA_CHOICE_MARGIN", ""),
        os.environ.get("CUA_DESTRUCTIVE_SCORE_LIMIT", ""),
        os.environ.get("CUA_PERSISTENT_MCP", ""),
        os.environ.get("CUA_DECISIONS_TIMEOUT_S", ""),
        os.environ.get("CUA_RUN_AND_DECIDE_TIMEOUT_S", ""),
        os.environ.get("CUA_DEBUG_LOG", ""),
    )


@dataclass(frozen=True)
class CuaConfig:
    """Immutable runtime configuration loaded from environment variables."""

    gemini_api_key: str = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY", "").strip()
    )
    decision_model: str = DEFAULT_DECISION_MODEL
    api_version: str = "v1beta"
    cua_driver_path: str = field(default_factory=_resolve_cua_driver_path)
    persistent_cua_mcp: bool = field(
        default_factory=lambda: _get_bool_env("CUA_PERSISTENT_MCP", True)
    )

    default_confidence_threshold: float = field(
        default_factory=lambda: _get_float_env("CUA_DEFAULT_CONFIDENCE", 0.85)
    )
    choice_margin_threshold: float = field(
        default_factory=lambda: _get_float_env("CUA_CHOICE_MARGIN", 0.20)
    )
    destructive_score_limit: float = field(
        default_factory=lambda: _get_float_env("CUA_DESTRUCTIVE_SCORE_LIMIT", 2.2)
    )
    decisions_timeout_s: float = field(
        default_factory=lambda: _get_float_env("CUA_DECISIONS_TIMEOUT_S", 15.0)
    )
    run_and_decide_timeout_s: float = field(
        default_factory=lambda: _get_float_env("CUA_RUN_AND_DECIDE_TIMEOUT_S", 45.0)
    )


def load_config(dotenv_path: Path | None = None, reload: bool = False) -> CuaConfig:
    """Load configuration from the current environment (cached when env is unchanged)."""
    global _CACHED_CONFIG
    if dotenv_path is not None:
        _load_dotenv_into_env(dotenv_path=dotenv_path)
        return CuaConfig()

    if reload:
        _CACHED_CONFIG = None
    _load_dotenv_into_env()

    fp = _env_fingerprint()
    if _CACHED_CONFIG is not None and _CACHED_CONFIG[0] == fp:
        return _CACHED_CONFIG[1]

    cfg = CuaConfig()
    _CACHED_CONFIG = (fp, cfg)
    return cfg
