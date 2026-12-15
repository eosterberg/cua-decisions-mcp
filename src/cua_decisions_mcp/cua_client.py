"""Persistent async client for `cua-driver` via MCP stdio (with CLI fallback).

Keeping a single `cua-driver mcp` child process alive eliminates ~120ms of
process-spawn + daemon-handshake overhead per tool call (cutting `list_windows`
from ~124ms to ~45ms and `run_script` dispatch overhead to ~2ms).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import AsyncExitStack
from typing import Any

logger = logging.getLogger("cua_decisions_mcp.cua_client")


def _extract_mcp_result(result: Any) -> tuple[bool, dict[str, Any] | None, str]:
    """Normalize mcp 1.x / 2.x CallToolResult into (is_error, structured_dict, text)."""
    is_error = bool(
        getattr(result, "is_error", False) or getattr(result, "isError", False)
    )
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)

    text_parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        txt = getattr(item, "text", None)
        if isinstance(txt, str) and txt:
            text_parts.append(txt)
    text = "\n".join(text_parts).strip()

    parsed: dict[str, Any] | None = None
    if isinstance(structured, dict):
        parsed = structured
    elif text:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                parsed = data
        except json.JSONDecodeError:
            parsed = None

    return is_error, parsed, text


class CuaDriverClient:
    """Persistent async connection to `cua-driver mcp` with automatic reconnect & CLI fallback."""

    def __init__(
        self,
        cua_driver_path: str = "cua-driver",
        enable_persistent: bool | None = None,
    ) -> None:
        self.cua_driver_path = cua_driver_path
        if enable_persistent is None:
            raw = os.environ.get("CUA_PERSISTENT_MCP", "1").strip().lower()
            self._enable_persistent = raw not in ("0", "false", "no", "off")
        else:
            self._enable_persistent = enable_persistent
        self._stack: AsyncExitStack | None = None
        self._session: Any | None = None
        self._lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        return self._session is not None

    async def start(self) -> bool:
        """Start (or verify) the persistent `cua-driver mcp` stdio session."""
        if not self._enable_persistent:
            return False
        async with self._lock:
            if self._session is not None:
                return True
            try:
                from mcp import ClientSession
                from mcp.client.stdio import StdioServerParameters, stdio_client
            except Exception as exc:
                logger.warning("mcp.client.stdio unavailable, using CLI fallback: %s", exc)
                return False

            stack = AsyncExitStack()
            try:
                params = StdioServerParameters(
                    command=self.cua_driver_path,
                    args=["mcp"],
                )
                read_stream, write_stream = await stack.enter_async_context(
                    stdio_client(params)
                )
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await asyncio.wait_for(session.initialize(), timeout=10.0)
                self._stack = stack
                self._session = session
                logger.info(
                    "Connected persistent cua-driver MCP client (%s)",
                    self.cua_driver_path,
                )
                return True
            except Exception as exc:
                logger.warning(
                    "Failed to start persistent cua-driver MCP client (falling back to CLI): %s",
                    exc,
                )
                try:
                    await stack.aclose()
                except Exception:
                    pass
                self._stack = None
                self._session = None
                return False

    async def close(self) -> None:
        """Close the persistent `cua-driver mcp` session if open."""
        async with self._lock:
            stack = self._stack
            self._stack = None
            self._session = None
            if stack is not None:
                try:
                    await stack.aclose()
                except Exception as exc:
                    logger.debug("Ignoring error closing cua-driver MCP client: %s", exc)

    async def _reset_session(self) -> None:
        stack = self._stack
        self._stack = None
        self._session = None
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                pass

    async def call_tool(
        self,
        tool: str,
        payload: dict[str, Any],
        timeout_s: float = 15.0,
    ) -> tuple[bool, dict[str, Any] | None, str, int]:
        """Invoke a `cua-driver` tool over the persistent MCP session (with CLI fallback).

        Returns `(is_error, structured_dict, raw_text, elapsed_ms)`.
        """
        if self._enable_persistent:
            if self._session is None:
                await self.start()

            if self._session is not None:
                for attempt in range(2):
                    start = time.perf_counter()
                    try:
                        res = await asyncio.wait_for(
                            self._session.call_tool(tool, payload),
                            timeout=timeout_s,
                        )
                        elapsed_ms = int((time.perf_counter() - start) * 1000)
                        is_err, parsed, text = _extract_mcp_result(res)
                        return is_err, parsed, text, elapsed_ms
                    except asyncio.TimeoutError as exc:
                        raise RuntimeError(
                            f"cua-driver '{tool}' timed out after {timeout_s:.1f}s."
                        ) from exc
                    except Exception as exc:
                        logger.warning(
                            "Persistent cua-driver call '%s' failed (attempt %d): %s",
                            tool,
                            attempt + 1,
                            exc,
                        )
                        async with self._lock:
                            await self._reset_session()
                        if attempt == 0:
                            reconnected = await self.start()
                            if not reconnected:
                                break
                        else:
                            break

        # Fallback: async subprocess `cua-driver call <tool> <json>`
        return await self._call_cli_async(tool, payload, timeout_s=timeout_s)

    async def _call_cli_async(
        self,
        tool: str,
        payload: dict[str, Any],
        timeout_s: float = 15.0,
    ) -> tuple[bool, dict[str, Any] | None, str, int]:
        start = time.perf_counter()
        try:
            proc = await asyncio.create_subprocess_exec(
                self.cua_driver_path,
                "call",
                tool,
                json.dumps(payload),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"cua-driver binary not found at '{self.cua_driver_path}'. "
                "Set CUA_DRIVER_PATH or install cua-driver."
            ) from exc

        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            raise RuntimeError(
                f"cua-driver '{tool}' timed out after {timeout_s:.1f}s."
            ) from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()

        parsed: dict[str, Any] | None = None
        if stdout:
            try:
                data = json.loads(stdout)
                if isinstance(data, dict):
                    parsed = data
            except json.JSONDecodeError:
                parsed = None

        is_err = proc.returncode != 0
        raw_text = stdout or stderr
        return is_err, parsed, raw_text, elapsed_ms
