"""Persistent async client for `cua-driver` via MCP stdio (with CLI fallback).

Keeping a single `cua-driver mcp` child process alive eliminates ~120ms of
process-spawn + daemon-handshake overhead per tool call.

The stdio transport and `ClientSession` are owned by a single dedicated asyncio
task (`_session_loop`) so AnyIO cancel scopes are always entered and exited in
the exact same task, preventing cross-task `aclose()` deadlocks on reconnect or
shutdown. Timed-out calls immediately reset the session so wedged pipes cannot
poison subsequent tool invocations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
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
    """Persistent async connection to `cua-driver mcp` with task-safe reconnect & CLI fallback."""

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
        self._session: Any | None = None
        self._owner_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        return self._session is not None

    async def _session_loop(
        self,
        stop_event: asyncio.Event,
        ready_event: asyncio.Event,
    ) -> None:
        """Own `stdio_client` + `ClientSession` in one task for AnyIO cancel-scope safety."""
        try:
            from mcp import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client
        except Exception as exc:
            logger.warning("mcp.client.stdio unavailable, using CLI fallback: %s", exc)
            ready_event.set()
            return

        params = StdioServerParameters(
            command=self.cua_driver_path,
            args=["mcp"],
        )
        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await asyncio.wait_for(session.initialize(), timeout=10.0)
                    self._session = session
                    logger.info(
                        "Connected persistent cua-driver MCP client (%s)",
                        self.cua_driver_path,
                    )
                    ready_event.set()
                    await stop_event.wait()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning(
                "Persistent cua-driver MCP session ended (falling back to CLI): %s",
                exc,
            )
        finally:
            self._session = None
            ready_event.set()

    async def _reset_session_locked(self) -> None:
        """Signal the owner task to tear down cleanly inside its own AnyIO task."""
        task = self._owner_task
        stop_event = self._stop_event
        self._session = None
        self._owner_task = None
        self._stop_event = None
        if stop_event is not None:
            stop_event.set()
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=2.5)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass

    async def start(self) -> bool:
        """Start (or verify) the persistent `cua-driver mcp` stdio session."""
        if not self._enable_persistent:
            return False
        async with self._lock:
            if self._session is not None and self._owner_task is not None and not self._owner_task.done():
                return True
            if self._owner_task is not None:
                await self._reset_session_locked()

            stop_event = asyncio.Event()
            ready_event = asyncio.Event()
            task = asyncio.create_task(
                self._session_loop(stop_event, ready_event),
                name="cua-driver-mcp-owner",
            )
            self._stop_event = stop_event
            self._owner_task = task

            try:
                await asyncio.wait_for(ready_event.wait(), timeout=12.0)
            except asyncio.TimeoutError:
                logger.warning("Timed out starting persistent cua-driver MCP client; falling back to CLI")
                await self._reset_session_locked()
                return False

            if self._session is None:
                await self._reset_session_locked()
                return False
            return True

    async def close(self) -> None:
        """Close the persistent `cua-driver mcp` session if open."""
        async with self._lock:
            await self._reset_session_locked()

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

            session = self._session
            if session is not None:
                for attempt in range(2):
                    start = time.perf_counter()
                    try:
                        res = await asyncio.wait_for(
                            session.call_tool(tool, payload),
                            timeout=timeout_s,
                        )
                        elapsed_ms = int((time.perf_counter() - start) * 1000)
                        is_err, parsed, text = _extract_mcp_result(res)
                        return is_err, parsed, text, elapsed_ms
                    except asyncio.TimeoutError as exc:
                        logger.warning(
                            "Persistent cua-driver call '%s' timed out after %.1fs; resetting session",
                            tool,
                            timeout_s,
                        )
                        async with self._lock:
                            await self._reset_session_locked()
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
                            await self._reset_session_locked()
                        if attempt == 0:
                            reconnected = await self.start()
                            session = self._session
                            if not reconnected or session is None:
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
