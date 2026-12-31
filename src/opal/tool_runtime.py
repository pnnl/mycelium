"""Run synchronous request handlers with bounded concurrency and safe telemetry.

ToolRuntime turns ordinary synchronous callables into async entry points while
preserving their signatures for framework introspection. Separate capacity
classes keep long or compute-heavy work from starving lightweight operations.
Every invocation emits compact timing metadata without arguments, results, or
exception messages.

ToolRuntime.wrap is the public entry point. ToolRuntime.shutdown releases its
process-local worker threads during server shutdown or deterministic tests.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable

from opal.core_utils import llm_usage_context


log = logging.getLogger(__name__)

LIGHTWEIGHT = "lightweight"
LONG_RUNNING = "long_running"
CPU_HEAVY = "cpu_heavy"
AGENTIC = "agentic"
CAPACITY_CLASSES = frozenset({LIGHTWEIGHT, LONG_RUNNING, CPU_HEAVY, AGENTIC})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _positive_int(value: int, name: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1")
    return parsed


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


@dataclass
class _Invocation:
    operation_id: str
    tool: str
    capacity_class: str
    workspace_id: str | None
    user_id: str | None
    request_started_at: str
    request_started_ns: int
    handler_started_at: str
    handler_started_ns: int
    queue_entered_at: str | None = None
    queue_entered_ns: int | None = None
    worker_started_at: str | None = None
    worker_started_ns: int | None = None
    executor_started_at: str | None = None
    executor_started_ns: int | None = None
    executor_ended_at: str | None = None
    executor_ended_ns: int | None = None
    session_before: str | None = None
    session_after: str | None = None
    result_byte_count: int = 0
    error_type: str | None = None
    client_cancelled: bool = False
    emitted: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def _result_byte_count(result: Any) -> int:
    """Count serialized text bytes without copying the common ASCII result."""
    if isinstance(result, bytes):
        return len(result)
    text = result if isinstance(result, str) else str(result)
    if text.isascii():
        return len(text)
    return len(text.encode("utf-8"))


class ToolRuntime:
    """Own bounded worker lanes and wrap synchronous framework handlers.

    ``session_id_resolver`` is optional operational metadata only. Resolver and
    telemetry failures are swallowed so instrumentation can never break a call.
    ``llm_scope`` is not instrumentation: given a call's workspace_id, it
    returns the context that bills the call's LLM work to that workspace, and
    its failures fail the call. Set ``offload_enabled=False`` for a
    storage-neutral rollback to direct event-loop execution.
    """

    def __init__(
        self,
        *,
        lightweight_workers: int = 4,
        long_running_workers: int = 3,
        cpu_heavy_workers: int = 2,
        agentic_workers: int = 2,
        offload_enabled: bool = True,
        telemetry_sink: Callable[[dict[str, Any]], None] | None = None,
        session_id_resolver: Callable[[str, str], str | None] | None = None,
        llm_scope: Callable[[str | None], AbstractContextManager] | None = None,
    ):
        limits = {
            LIGHTWEIGHT: _positive_int(lightweight_workers, "lightweight_workers"),
            LONG_RUNNING: _positive_int(long_running_workers, "long_running_workers"),
            CPU_HEAVY: _positive_int(cpu_heavy_workers, "cpu_heavy_workers"),
            AGENTIC: _positive_int(agentic_workers, "agentic_workers"),
        }
        self._limits = limits
        self._offload_enabled = bool(offload_enabled)
        self._telemetry_sink = telemetry_sink or self._log_telemetry
        self._session_id_resolver = session_id_resolver
        self._llm_scope = llm_scope or (lambda _workspace_id: nullcontext())
        self._executors = {
            capacity_class: ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix=f"opal-mcp-{capacity_class.replace('_', '-')}",
            )
            for capacity_class, worker_count in limits.items()
        }

    @classmethod
    def from_environment(
        cls,
        *,
        telemetry_sink: Callable[[dict[str, Any]], None] | None = None,
        session_id_resolver: Callable[[str, str], str | None] | None = None,
        llm_scope: Callable[[str | None], AbstractContextManager] | None = None,
    ) -> "ToolRuntime":
        """Build the production limits and rollback switch from environment."""
        return cls(
            lightweight_workers=int(os.getenv("OPAL_MCP_LIGHTWEIGHT_WORKERS", "4")),
            long_running_workers=int(os.getenv("OPAL_MCP_LONG_RUNNING_WORKERS", "3")),
            cpu_heavy_workers=int(os.getenv("OPAL_MCP_CPU_HEAVY_WORKERS", "2")),
            agentic_workers=int(os.getenv("OPAL_MCP_AGENTIC_WORKERS", "2")),
            offload_enabled=_env_flag("OPAL_MCP_OFFLOAD_ENABLED", True),
            telemetry_sink=telemetry_sink,
            session_id_resolver=session_id_resolver,
            llm_scope=llm_scope,
        )

    @property
    def limits(self) -> dict[str, int]:
        return dict(self._limits)

    @property
    def offload_enabled(self) -> bool:
        return self._offload_enabled

    def wrap(
        self,
        tool_name: str,
        handler: Callable[..., Any],
        *,
        capacity_class: str = LIGHTWEIGHT,
    ) -> Callable[..., Any]:
        """Return an async handler with the original callable's public signature."""
        if inspect.iscoroutinefunction(handler):
            raise TypeError(
                f"ToolRuntime expects a synchronous implementation for {tool_name!r}"
            )
        if capacity_class not in CAPACITY_CLASSES:
            raise ValueError(f"Unknown capacity class: {capacity_class!r}")
        signature = inspect.signature(handler)

        @wraps(handler)
        async def wrapped(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs)
            workspace_id = bound.arguments.get("workspace_id")
            user_id = bound.arguments.get("user_id")
            return await self._invoke(
                tool_name,
                handler,
                args,
                kwargs,
                capacity_class,
                workspace_id if isinstance(workspace_id, str) else None,
                user_id if isinstance(user_id, str) else None,
            )

        return wrapped

    async def _invoke(
        self,
        tool_name: str,
        handler: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        capacity_class: str,
        workspace_id: str | None,
        user_id: str | None,
    ) -> Any:
        request_started_ns = time.monotonic_ns()
        invocation = _Invocation(
            operation_id=str(uuid.uuid4()),
            tool=tool_name,
            capacity_class=capacity_class,
            workspace_id=workspace_id,
            user_id=user_id,
            request_started_at=_utc_now(),
            request_started_ns=request_started_ns,
            handler_started_at=_utc_now(),
            handler_started_ns=time.monotonic_ns(),
        )
        if self._offload_enabled:
            invocation.queue_entered_at = _utc_now()
            invocation.queue_entered_ns = time.monotonic_ns()

        def execute() -> Any:
            with invocation.lock:
                invocation.worker_started_at = _utc_now()
                invocation.worker_started_ns = time.monotonic_ns()
                invocation.executor_started_at = invocation.worker_started_at
                invocation.executor_started_ns = invocation.worker_started_ns
                invocation.session_before = self._resolve_session(workspace_id, user_id)
            try:
                with self._llm_scope(workspace_id), llm_usage_context(
                    operation_id=invocation.operation_id,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    tool=tool_name,
                ):
                    result = handler(*args, **kwargs)
                with invocation.lock:
                    invocation.result_byte_count = _result_byte_count(result)
                return result
            except BaseException as error:
                with invocation.lock:
                    invocation.error_type = type(error).__name__
                raise
            finally:
                with invocation.lock:
                    invocation.session_after = self._resolve_session(workspace_id, user_id)
                    invocation.executor_ended_at = _utc_now()
                    invocation.executor_ended_ns = time.monotonic_ns()
                self._emit(invocation)

        context = copy_context()
        if self._offload_enabled:
            try:
                loop = asyncio.get_running_loop()
                worker_future = loop.run_in_executor(
                    self._executors[capacity_class],
                    context.run,
                    execute,
                )
            except Exception as error:
                with invocation.lock:
                    invocation.error_type = type(error).__name__
                self._emit(invocation)
                raise
            try:
                return await asyncio.shield(worker_future)
            except asyncio.CancelledError:
                with invocation.lock:
                    invocation.client_cancelled = True
                    invocation.error_type = "CancelledError"
                raise
        try:
            return context.run(execute)
        except BaseException:
            # execute() already emitted the finalized failure row.
            self._emit(invocation)
            raise

    def _resolve_session(
        self,
        workspace_id: str | None,
        user_id: str | None,
    ) -> str | None:
        if self._session_id_resolver is None or workspace_id is None or user_id is None:
            return None
        try:
            return self._session_id_resolver(workspace_id, user_id)
        except Exception:
            return None

    def _emit(self, invocation: _Invocation) -> None:
        with invocation.lock:
            if invocation.emitted:
                return
            invocation.emitted = True
            ended_at = invocation.executor_ended_at or _utc_now()
            ended_ns = invocation.executor_ended_ns or time.monotonic_ns()
            queue_ms = None
            execution_ms = None
            if invocation.queue_entered_ns is not None and invocation.worker_started_ns is not None:
                queue_ms = (invocation.worker_started_ns - invocation.queue_entered_ns) / 1_000_000
            if invocation.executor_started_ns is not None and invocation.executor_ended_ns is not None:
                execution_ms = (invocation.executor_ended_ns - invocation.executor_started_ns) / 1_000_000
            record = {
                "event": "mcp_tool_timing",
                "timing_scope": "fastmcp_handler",
                "operation_id": invocation.operation_id,
                "workspace_id": invocation.workspace_id,
                "user_id": invocation.user_id,
                "session_id": invocation.session_after or invocation.session_before,
                "tool": invocation.tool,
                "capacity_class": invocation.capacity_class,
                "capacity_limit": self._limits[invocation.capacity_class],
                "offloaded": self._offload_enabled,
                "request_started_at": invocation.request_started_at,
                "request_ended_at": ended_at,
                "handler_started_at": invocation.handler_started_at,
                "handler_ended_at": ended_at,
                "queue_entered_at": invocation.queue_entered_at,
                "worker_started_at": invocation.worker_started_at,
                "executor_started_at": invocation.executor_started_at,
                "executor_ended_at": invocation.executor_ended_at,
                "queue_ms": round(queue_ms, 3) if queue_ms is not None else None,
                "execution_ms": round(execution_ms, 3) if execution_ms is not None else None,
                "handler_ms": round((ended_ns - invocation.handler_started_ns) / 1_000_000, 3),
                "request_ms": round((ended_ns - invocation.request_started_ns) / 1_000_000, 3),
                "result_byte_count": invocation.result_byte_count,
                "client_cancelled": invocation.client_cancelled,
                "success": invocation.error_type is None and not invocation.client_cancelled,
                "error_type": invocation.error_type,
            }
        try:
            self._telemetry_sink(record)
        except Exception as error:
            log.warning("MCP telemetry sink failed non-fatally: %s", type(error).__name__)

    @staticmethod
    def _log_telemetry(record: dict[str, Any]) -> None:
        log.info("%s", json.dumps(record, separators=(",", ":"), sort_keys=True))

    def shutdown(self, *, wait: bool = True) -> None:
        """Cancel queued calls and release workers after active calls finish."""
        for executor in self._executors.values():
            executor.shutdown(wait=wait, cancel_futures=True)
