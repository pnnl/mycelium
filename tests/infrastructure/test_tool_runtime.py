"""Test contract: bounded MCP worker lanes keep lightweight calls responsive.

How: synthetic handlers exercise overlap, saturation, cancellation, telemetry,
request-scoped usage attribution, and concurrent flows through the production
ToolRuntime and durable workspace/session classes. Tests pass when excess work
queues in its own lane, fast work finishes independently, attribution reaches
the usage ledger, and every JSONL event remains complete.
Out of scope: live MCP transport and real model behavior.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

import opal.core_utils as core_utils
from opal.tool_runtime import AGENTIC, CPU_HEAVY, LIGHTWEIGHT, LONG_RUNNING, ToolRuntime
from opal.workspace import WorkspaceRegistry


pytestmark = pytest.mark.gate


class _ProjectConfig:
    pass


def _wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert predicate()


def test_lightweight_call_finishes_while_long_handler_is_running():
    """A fast call completes before an overlapping long call is released."""
    records = []
    runtime = ToolRuntime(telemetry_sink=records.append)
    slow_started = threading.Event()
    release_slow = threading.Event()

    def slow(workspace_id: str, user_id: str) -> str:
        slow_started.set()
        release_slow.wait(timeout=2.0)
        return "slow-done"

    def fast(workspace_id: str, user_id: str) -> str:
        return "fast-done"

    async def exercise() -> None:
        wrapped_slow = runtime.wrap("slow", slow, capacity_class=LONG_RUNNING)
        slow_call = asyncio.create_task(wrapped_slow("a", "u"))
        await asyncio.to_thread(_wait_until, slow_started.is_set)

        started = time.monotonic()
        fast_result = await asyncio.wait_for(
            runtime.wrap("fast", fast, capacity_class=LIGHTWEIGHT)("b", "u"),
            timeout=0.25,
        )

        assert fast_result == "fast-done"
        assert time.monotonic() - started < 0.25
        assert slow_call.done() is False
        release_slow.set()
        assert await slow_call == "slow-done"

    try:
        asyncio.run(exercise())
    finally:
        release_slow.set()
        runtime.shutdown()

    assert {record["tool"] for record in records} == {"fast", "slow"}


def test_long_lane_saturation_queues_excess_without_starving_fast_work():
    """Two long workers run, a third queues, and the lightweight lane still responds."""
    records = []
    runtime = ToolRuntime(
        long_running_workers=2,
        telemetry_sink=records.append,
    )
    lock = threading.Lock()
    release = threading.Event()
    active = 0
    maximum_active = 0
    started_ids: list[int] = []

    def long_call(call_id: int) -> str:
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
            started_ids.append(call_id)
        release.wait(timeout=2.0)
        with lock:
            active -= 1
        return str(call_id)

    def fast_call() -> str:
        return "ready"

    async def exercise() -> None:
        wrapped_long = runtime.wrap("long", long_call, capacity_class=LONG_RUNNING)
        tasks = [asyncio.create_task(wrapped_long(call_id)) for call_id in range(3)]
        await asyncio.to_thread(_wait_until, lambda: len(started_ids) == 2)

        assert sorted(started_ids) in ([0, 1], [0, 2], [1, 2])
        assert await asyncio.wait_for(
            runtime.wrap("fast", fast_call, capacity_class=LIGHTWEIGHT)(),
            timeout=0.25,
        ) == "ready"
        assert len(started_ids) == 2

        await asyncio.sleep(0.03)
        release.set()
        assert sorted(await asyncio.gather(*tasks)) == ["0", "1", "2"]

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        runtime.shutdown()

    long_records = [record for record in records if record["tool"] == "long"]
    assert maximum_active == 2
    assert len(long_records) == 3
    assert max(record["queue_ms"] for record in long_records) >= 20
    assert all(record["capacity_limit"] == 2 for record in long_records)


def test_investigation_saturation_does_not_queue_interactive_model_work():
    """Agentic calls use a separate lane from interactive schema-like work."""
    runtime = ToolRuntime(agentic_workers=2, long_running_workers=1)
    lock = threading.Lock()
    release = threading.Event()
    started = 0

    def investigation() -> str:
        nonlocal started
        with lock:
            started += 1
        release.wait(timeout=2.0)
        return "investigated"

    def schema() -> str:
        return "schema"

    async def exercise() -> None:
        wrapped = runtime.wrap("investigation", investigation, capacity_class=AGENTIC)
        investigations = [asyncio.create_task(wrapped()) for _ in range(3)]
        await asyncio.to_thread(_wait_until, lambda: started == 2)

        result = await asyncio.wait_for(
            runtime.wrap("schema", schema, capacity_class=LONG_RUNNING)(),
            timeout=0.25,
        )

        assert result == "schema"
        assert started == 2
        release.set()
        assert await asyncio.gather(*investigations) == ["investigated"] * 3

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        runtime.shutdown()


def test_cancelled_client_is_recorded_after_the_worker_finishes():
    """Cancellation produces one truthful row after unavoidable thread work ends."""
    records = []
    runtime = ToolRuntime(long_running_workers=1, telemetry_sink=records.append)
    started = threading.Event()
    release = threading.Event()

    def slow() -> str:
        started.set()
        release.wait(timeout=2.0)
        return "late result"

    async def exercise() -> None:
        call = asyncio.create_task(
            runtime.wrap("slow", slow, capacity_class=LONG_RUNNING)()
        )
        await asyncio.to_thread(_wait_until, started.is_set)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        assert records == []
        release.set()
        await asyncio.to_thread(_wait_until, lambda: len(records) == 1)

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        runtime.shutdown()

    row = records[0]
    assert row["client_cancelled"] is True
    assert row["success"] is False
    assert row["error_type"] == "CancelledError"
    assert row["executor_ended_at"]
    assert row["execution_ms"] is not None


def test_telemetry_is_complete_and_excludes_arguments_results_and_error_messages(caplog):
    """Timing rows and the process log carry operational fields but no scientific or secret payloads, whether the
    handler raises or returns. The payload repeats a three-letter marker that no operational field contains, so a
    row or log line holding any few characters of it fails."""
    caplog.set_level(logging.DEBUG)
    records = []
    runtime = ToolRuntime(telemetry_sink=records.append)
    marker = "zqx"
    secret = " ".join([marker] * 12)

    def fail(workspace_id: str, user_id: str, content: str) -> str:
        raise RuntimeError(f"do not log {content}")

    def measure(workspace_id: str, user_id: str, content: str) -> str:
        return f"{content} measured"

    async def exercise() -> None:
        with pytest.raises(RuntimeError, match="do not log"):
            await runtime.wrap("fail", fail)("pilot", "researcher", secret)
        assert await runtime.wrap("measure", measure)("pilot", "researcher", secret) == f"{secret} measured"

    try:
        asyncio.run(exercise())
    finally:
        runtime.shutdown()

    outcomes = [(row["tool"], row["success"], row["error_type"], row["result_byte_count"]) for row in records]
    assert outcomes == [
        ("fail", False, "RuntimeError", 0),
        ("measure", True, None, len(secret) + len(" measured")),
    ]
    for row in records:
        assert row["workspace_id"] == "pilot"
        assert row["user_id"] == "researcher"
        assert row["operation_id"]
        assert row["timing_scope"] == "fastmcp_handler"
        assert row["queue_entered_at"]
        assert row["worker_started_at"]
        assert row["executor_started_at"]
        assert row["executor_ended_at"]
        assert "arguments" not in row
        assert "result" not in row
    assert marker not in json.dumps(records)
    assert marker not in caplog.text


def test_operation_id_propagates_from_runtime_to_usage_ledger(tmp_path, monkeypatch):
    """A synthetic provider usage record written inside one wrapped handler
    carries the same operation, workspace, user, and tool identity as runtime
    telemetry. This proves deterministic context propagation, not a provider
    round-trip.
    """
    ledger = tmp_path / "llm_usage.jsonl"
    records = []
    runtime = ToolRuntime(telemetry_sink=records.append)
    monkeypatch.setattr(core_utils, "_usage_ledger_path_cache", ledger)

    def record_usage(workspace_id: str, user_id: str) -> str:
        usage = SimpleNamespace(input_tokens=3, output_tokens=2)
        core_utils._append_usage_ledger(usage, "low", "runtime_canary")
        return "recorded"

    async def exercise() -> str:
        wrapped = runtime.wrap("usage_canary", record_usage)
        return await wrapped("pilot-a", "lummy")

    try:
        result = asyncio.run(exercise())
    finally:
        runtime.shutdown()

    usage_row = json.loads(ledger.read_text())
    telemetry_row = records[0]
    assert result == "recorded"
    assert usage_row["operation_id"] == telemetry_row["operation_id"]
    assert usage_row["workspace_id"] == telemetry_row["workspace_id"] == "pilot-a"
    assert usage_row["user_id"] == telemetry_row["user_id"] == "lummy"
    assert usage_row["tool"] == telemetry_row["tool"] == "usage_canary"


def test_wrapped_handler_keeps_public_signature_and_becomes_async():
    """Framework introspection sees unchanged arguments on the async adapter."""
    runtime = ToolRuntime()

    def handler(workspace_id: str, user_id: str, value: int = 1) -> str:
        return str(value)

    wrapped = runtime.wrap("handler", handler)
    try:
        assert inspect.iscoroutinefunction(wrapped)
        assert inspect.signature(wrapped) == inspect.signature(handler)
    finally:
        runtime.shutdown()


def test_offload_rollback_executes_directly_without_queue_timing():
    """The rollback switch preserves results without worker-queue state."""
    records = []
    runtime = ToolRuntime(offload_enabled=False, telemetry_sink=records.append)

    async def exercise() -> str:
        return await runtime.wrap("direct", lambda: "result")()

    try:
        assert asyncio.run(exercise()) == "result"
    finally:
        runtime.shutdown()

    assert records[0]["offloaded"] is False
    assert records[0]["queue_entered_at"] is None
    assert records[0]["queue_ms"] is None


def test_every_public_fastmcp_tool_uses_the_async_runtime_adapter():
    """Registered MCP tools are async while retaining each implementation schema."""
    import server

    registered = server.mcp._tool_manager._tools
    assert set(registered) == set(server.PUBLIC_CAPABILITY_HANDLERS)
    for name, implementation in server.PUBLIC_CAPABILITY_HANDLERS.items():
        tool = registered[name]
        assert tool.is_async is True
        assert inspect.signature(tool.fn) == inspect.signature(implementation)
    assert server._capacity_class("run_investigation") == AGENTIC
    assert server._capacity_class("analyze_schema") == LONG_RUNNING
    assert server._capacity_class("literature_search") == LONG_RUNNING
    assert server._capacity_class("file_profile") != LIGHTWEIGHT
    assert server._capacity_class("inspect_image") == CPU_HEAVY
    assert server._capacity_class("inspect_document") == CPU_HEAVY
    assert set(server.CAPACITY_OVERRIDES).issubset(registered)


def test_image_fastmcp_schema_matches_bounded_capability_definition():
    """The public wire schema exposes the same image operation and selection bounds."""
    import server
    from opal.tool_executors import TOOL_DEFINITIONS

    properties = server.mcp._tool_manager._tools["inspect_image"].parameters[
        "properties"
    ]
    definitions = {
        definition["function"]["name"]: definition["function"]
        for definition in TOOL_DEFINITIONS
    }
    declared = definitions["inspect_image"]["parameters"]["properties"]

    assert properties["op"]["enum"] == declared["op"]["enum"]
    assert properties["series_index"]["minimum"] == declared["series_index"]["minimum"]
    assert properties["plane_index"]["minimum"] == declared["plane_index"]["minimum"]
    assert properties["thumbnail_size"]["minimum"] == declared["thumbnail_size"]["minimum"]
    assert properties["thumbnail_size"]["maximum"] == declared["thumbnail_size"]["maximum"]


def test_document_fastmcp_schema_matches_bounded_capability_definition():
    """The public wire schema exposes the same document operation and selection bounds."""
    import server
    from opal.tool_executors import TOOL_DEFINITIONS

    properties = server.mcp._tool_manager._tools["inspect_document"].parameters[
        "properties"
    ]
    definitions = {
        definition["function"]["name"]: definition["function"]
        for definition in TOOL_DEFINITIONS
    }
    declared = definitions["inspect_document"]["parameters"]["properties"]

    assert properties["op"]["enum"] == declared["op"]["enum"]
    assert properties["page_start"]["minimum"] == declared["page_start"]["minimum"]
    assert properties["page_end"]["minimum"] == declared["page_end"]["minimum"]
    assert properties["element_start"]["minimum"] == declared["element_start"]["minimum"]
    assert properties["element_end"]["minimum"] == declared["element_end"]["minimum"]


def test_session_telemetry_lookup_does_not_construct_a_workspace(tmp_path, monkeypatch):
    """Operational attribution cannot create workspace files or cached state."""
    import server

    registry = WorkspaceRegistry(
        data_root=tmp_path,
        build_tool_executors=lambda store, **kwargs: {},
        tool_definitions=[],
        project_config=_ProjectConfig(),
    )
    monkeypatch.setattr(server, "workspaces", registry)

    assert server._active_session_id("unused-workspace", "user") is None
    assert registry.known() == []
    assert list(tmp_path.iterdir()) == []


def test_four_workspace_flows_preserve_store_and_session_events(tmp_path):
    """Four flows on three workers each persist one attributed entry and one ordered log in their own workspace.
    The first three hold open sessions at the same time, and the fourth reuses a worker. Each of two users runs a
    flow in two workspaces, so state kept per user, per worker or per process would put a record in the wrong
    place."""
    registry = WorkspaceRegistry(
        data_root=tmp_path,
        build_tool_executors=lambda store, **kwargs: {},
        tool_definitions=[],
        project_config=_ProjectConfig(),
    )
    runtime = ToolRuntime(long_running_workers=3)
    flows = [("pilot-0", "ana"), ("pilot-1", "ben"), ("pilot-2", "ana"), ("pilot-3", "ben")]
    open_sessions: list[str] = []

    def flow(workspace_id: str, user_id: str) -> str:
        context = registry.get(workspace_id)
        context.session_mgr.start_session(user_id)
        open_sessions.append(workspace_id)
        _wait_until(lambda: len(open_sessions) >= 3, timeout=5.0)
        context.session_mgr.record_user_turn(user_id, f"question for {workspace_id}")
        entry_id = context.store.write_entry(
            "observation",
            f"result for {workspace_id}",
            user_id,
        )
        time.sleep(0.02)
        result = json.dumps({"entry_id": entry_id})
        context.session_mgr.log_tool_call(user_id, "simulated_work", {}, result, 20)
        context.session_mgr.record_assistant_turn(user_id, f"answer for {workspace_id}")
        return entry_id

    async def exercise() -> list[str]:
        wrapped = runtime.wrap("workspace_flow", flow, capacity_class=LONG_RUNNING)
        return await asyncio.gather(*[wrapped(*pair) for pair in flows])

    try:
        entry_ids = asyncio.run(exercise())
    finally:
        runtime.shutdown()

    assert len(set(entry_ids)) == 4
    for (workspace_id, user_id), entry_id in zip(flows, entry_ids):
        context = registry.get(workspace_id)
        entries = [(entry.entry_id, entry.content, entry.source_user) for entry in context.store.read_entries()]
        session_files = list(context.sessions_dir.rglob("*.jsonl"))
        events = [json.loads(line) for line in session_files[0].read_text().splitlines()]

        assert entries == [(entry_id, f"result for {workspace_id}", user_id)]
        assert [path.parent.name for path in session_files] == [user_id]
        assert [event["event"] for event in events] == [
            "session_start",
            "delivery_pull",
            "turn",
            "tool_call",
            "turn",
        ]
        assert (events[2]["role"], events[2]["content"]) == ("user", f"question for {workspace_id}")
        assert events[3]["tool_name"] == "simulated_work"
        assert json.loads(events[3]["result"])["entry_id"] == entry_id
        assert (events[4]["role"], events[4]["content"]) == ("assistant", f"answer for {workspace_id}")


def test_same_user_concurrent_tool_events_are_complete_and_completion_ordered(tmp_path):
    """Concurrent calls append atomic same-user events in completion order."""
    registry = WorkspaceRegistry(
        data_root=tmp_path,
        build_tool_executors=lambda store, **kwargs: {},
        tool_definitions=[],
        project_config=_ProjectConfig(),
    )
    context = registry.get("pilot")
    context.session_mgr.start_session("user")
    runtime = ToolRuntime()
    slow_started = threading.Event()
    release_slow = threading.Event()

    def slow() -> str:
        slow_started.set()
        release_slow.wait(timeout=2.0)
        context.store.write_entry("observation", "slow", "user")
        context.session_mgr.log_tool_call("user", "slow", {}, "slow", 20)
        return "slow"

    def fast() -> str:
        context.store.write_entry("observation", "fast", "user")
        context.session_mgr.log_tool_call("user", "fast", {}, "fast", 1)
        return "fast"

    async def exercise() -> None:
        slow_call = asyncio.create_task(runtime.wrap("slow", slow)())
        await asyncio.to_thread(_wait_until, slow_started.is_set)
        assert await runtime.wrap("fast", fast)() == "fast"
        release_slow.set()
        assert await slow_call == "slow"

    try:
        asyncio.run(exercise())
    finally:
        release_slow.set()
        runtime.shutdown()

    session_file = next((context.sessions_dir / "user").glob("*.jsonl"))
    events = [json.loads(line) for line in session_file.read_text().splitlines()]
    tool_events = [event for event in events if event["event"] == "tool_call"]

    assert [event["tool_name"] for event in tool_events] == ["fast", "slow"]
    assert [event["result"] for event in tool_events] == ["fast", "slow"]
    entries = context.store.read_entries(viewer="user")
    assert {entry.content for entry in entries} == {"fast", "slow"}
    assert {entry.source_user for entry in entries} == {"user"}


def test_overlapping_same_user_writes_neither_lose_nor_tear_a_record(tmp_path):
    """Four calls for one user are released together in each of ten rounds, and every call saves one entry and logs
    one tool result. Each result is 200,000 characters, long enough that appends made in pieces without a lock
    interleave. Every log line parses, and the store and the session log each hold all 40 results exactly once."""
    registry = WorkspaceRegistry(
        data_root=tmp_path,
        build_tool_executors=lambda store, **kwargs: {},
        tool_definitions=[],
        project_config=_ProjectConfig(),
    )
    context = registry.get("pilot")
    context.session_mgr.start_session("user")
    runtime = ToolRuntime(lightweight_workers=4)
    release = threading.Barrier(4)
    labels = [f"round {round_number} call {call} " for round_number in range(10) for call in range(4)]
    padding = "x" * 200_000

    def save(label: str) -> None:
        result = label + padding
        release.wait(timeout=5.0)
        context.store.write_entry("observation", result, "user")
        release.wait(timeout=5.0)
        context.session_mgr.log_tool_call("user", "save", {}, result, 1)

    async def exercise() -> None:
        wrapped = runtime.wrap("save", save)
        await asyncio.gather(*[wrapped(label) for label in labels])

    try:
        asyncio.run(exercise())
    finally:
        runtime.shutdown()

    [session_file] = (context.sessions_dir / "user").glob("*.jsonl")
    events = [json.loads(line) for line in session_file.read_text().splitlines()]
    logged = [event["result"].removesuffix(padding) for event in events if event["event"] == "tool_call"]
    stored = [entry.content.removesuffix(padding) for entry in context.store.read_entries(viewer="user")]

    assert sorted(logged) == sorted(labels)
    assert sorted(stored) == sorted(labels)
