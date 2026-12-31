"""
Server-side session capture, exercised end-to-end against the production
SessionManager / SessionFileWriter / KnowledgeStore stack.

Covered concerns (each with one or more tests):

  A. Workspace_id boundary — every MCP tool's first reference to a
     workspace_id flows through validate_workspace_id. A bad id at the
     front door means session capture never gets a chance to run.

  B. Auto-start + cascade — replaying turns through SessionManager's
     record_*_turn / log_tool_call must produce the right session JSONLs
     on disk, and start_session must cascade-close any prior session
     before minting a new one.

  C. Per-tenant isolation — two workspaces share nothing on disk.

  D. Robustness of session state — process-local routing points at the
     authoritative per-session JSONL. Legacy sidecars are ignored and
     directory deletion fails loudly rather than silently mis-routing writes.

The validate_workspace_id tests live here because a workspace_id failure
prevents any session capture from happening — the failure modes are
linked, so the assertions live together.
"""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from opal.workspace import (
    WorkspaceRegistry,
    validate_workspace_id,
)


# ---------------------------------------------------------------------------
# A. Workspace_id validation — the front-door boundary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "",                          # empty
    "/abs",                      # leading slash
    "trailing/",                 # trailing slash
    "..",                        # parent dir
    ".",                         # current dir
    "foo/..",                    # parent in segment
    "foo/../bar",                # parent mid-path
    "foo/./bar",                 # current-dir segment
    "-leading-dash",
    ".leading-dot",
    "_leading-underscore",
    "has space",
    "has\ttab",
    "has\nnewline",
    "weird*char",
    "weird?char",
    "weird:char",
    "weird;char",
    "back\\slash",
])
def test_validate_workspace_id_rejects(bad):
    with pytest.raises(ValueError):
        validate_workspace_id(bad)


def test_validate_workspace_id_rejects_none():
    with pytest.raises(ValueError):
        validate_workspace_id(None)  # type: ignore[arg-type]


def test_validate_workspace_id_rejects_non_string():
    with pytest.raises(ValueError):
        validate_workspace_id(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("good", [
    "prod",
    "demo-jeff-apr",
    "test_lipidomics_feature",
    "sim/jeff_lummy_week1_20260422T1700",
    "a.b.c",
    "Workspace1",
])
def test_validate_workspace_id_accepts(good):
    validate_workspace_id(good)


# ---------------------------------------------------------------------------
# B. Auto-start + cascade — the core capture contract
# ---------------------------------------------------------------------------

CONVERSATION_A = [
    ("user",      "Run differential on proteomics between Control and Oscillation at 24h."),
    ("tool_call", {"tool_name": "run_differential",
                   "arguments": {"file_path": "proteomics.csv"},
                   "result":    '{"top_hits": ["P1", "P2"]}',
                   "duration_ms": 12}),
    ("assistant", "Top hits: P1, P2."),
    ("user",      "Save that as a result."),
    ("assistant", "Saved."),
]

CONVERSATION_B = [
    ("user",      "New chat. Show me the lipidomics schema."),
    ("tool_call", {"tool_name": "analyze_schema",
                   "arguments": {"file_path": "lipidomics.xlsx"},
                   "result":    '{"sheets": ["default"]}',
                   "duration_ms": 8}),
    ("assistant", "One sheet, default."),
]


PROTEIN_IDS = [f"P{index:05d}" for index in range(20_000)]

# Every value here runs past 100,000 characters, so a cut anywhere in the capture path shows.
LONG_EXCHANGE = [
    ("user",      "Rerun with only these: " + " ".join(PROTEIN_IDS)),
    ("tool_call", {"tool_name": "run_pca",
                   "arguments": {"file_path": "proteomics.csv", "features": PROTEIN_IDS},
                   "result":    json.dumps({"loadings": PROTEIN_IDS}),
                   "duration_ms": 90}),
    ("assistant", "Loadings, in order: " + " ".join(PROTEIN_IDS)),
]


def _replay(manager: SessionManager, user_id: str, script: list) -> None:
    for role, payload in script:
        if role == "user":
            manager.record_user_turn(user_id, payload)
        elif role == "assistant":
            manager.record_assistant_turn(user_id, payload)
        elif role == "tool_call":
            manager.log_tool_call(user_id, **payload)
        else:
            raise ValueError(f"Unknown script role: {role!r}")


def _as_script(events: list[dict]) -> list:
    """The turns and tool calls a session log recorded, in the form _replay takes them."""
    script = []
    for event in events:
        if event["event"] == "turn":
            script.append((event["role"], event["content"]))
        elif event["event"] == "tool_call":
            call = {key: event[key] for key in ("tool_name", "arguments", "result", "duration_ms")}
            script.append(("tool_call", call))
    return script


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _session_files(sessions_dir: Path, user_id: str) -> list[Path]:
    return sorted((sessions_dir / user_id).glob("*.jsonl"))


@pytest.fixture
def manager(tmp_path, monkeypatch):
    """Real SessionManager backed by tmp paths.

    tool_executors / tool_definitions are empty — these tests never invoke
    BackgroundInvestigator.
    """
    from opal.intent_review import IntentReviewResult
    import opal.session_integration as integration
    monkeypatch.setattr(integration, 'review_user_intent', lambda **kwargs: IntentReviewResult())
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    sessions_dir = tmp_path / "sessions"
    manager = SessionManager(
        knowledge_store=store,
        tool_executors={},
        tool_definitions=[],
        sessions_dir=sessions_dir,
    )
    yield manager
    manager.wait_for_reviews(raise_errors=True)


def test_auto_start_creates_session_and_logs_full_conversation(manager):
    """Replaying without an explicit session_start must produce exactly one
    session JSONL containing every event in order, with each turn's role and
    text and each tool call's name, arguments, result and duration exactly as
    given, however long. The session was auto-started, so its first user turn
    is followed by that session's one delivery_pull; nothing is prepared, so
    the pull adds no assistant turn."""
    user_id = "jeff"
    script = CONVERSATION_A + LONG_EXCHANGE
    _replay(manager, user_id, script)

    files = _session_files(manager._sessions_dir, user_id)
    assert len(files) == 1, f"Expected one session file, got {files}"

    events = _read_jsonl(files[0])
    replayed_kinds = [
        "tool_call" if role == "tool_call" else "turn"
        for role, _ in script
    ]
    expected_kinds = ["session_start", replayed_kinds[0], "delivery_pull"] + replayed_kinds[1:]
    assert [e["event"] for e in events] == expected_kinds
    assert _as_script(events) == script

    assert manager.active_session_id(user_id) == events[0]["session_id"]
    assert not (manager._sessions_dir.parent / "active_sessions.json").exists()


def test_explicit_start_cascade_closes_prior_and_mints_new_session(manager):
    """An explicit start_session after a prior active session must
    cascade-close (session_end with empty summary_entry_id) and mint a
    fresh session_id. Two distinct session files end up on disk."""
    user_id = "jeff"

    _replay(manager, user_id, CONVERSATION_A)
    manager.start_session(user_id)
    _replay(manager, user_id, CONVERSATION_B)

    files = _session_files(manager._sessions_dir, user_id)
    assert len(files) == 2, f"Expected two session files, got {files}"

    first = _read_jsonl(files[0])
    lifecycle_events = [event for event in first if not event['event'].startswith('review_')]
    assert lifecycle_events[-1]["event"] == "session_end"
    assert lifecycle_events[-1]["summary_entry_id"] == "", (
        "Cascade close must leave summary_entry_id empty (no LLM ran)."
    )

    second = _read_jsonl(files[1])
    assert second[0]["event"] == "session_start"
    assert second[0]["session_id"] != first[0]["session_id"]

    assert manager.active_session_id(user_id) == second[0]["session_id"]
    assert not (manager._sessions_dir.parent / "active_sessions.json").exists()


def test_explicit_end_closes_capture_only_session_without_dispatching_review(manager):
    """A tool-only session gets a terminal event and cannot absorb later tool calls."""
    user_id = "jeff"
    manager.log_tool_call(user_id, "store_summary", {}, "{}", 1)

    review_dispatched = manager.end_session(user_id)
    first_file = _session_files(manager._sessions_dir, user_id)[0]
    first_events = _read_jsonl(first_file)

    assert review_dispatched is False
    assert manager.has_active_session(user_id) is False
    assert [event["event"] for event in first_events] == [
        "session_start",
        "tool_call",
        "session_end",
    ]

    manager.log_tool_call(user_id, "store_summary", {}, "{}", 1)
    assert len(_session_files(manager._sessions_dir, user_id)) == 2


# ---------------------------------------------------------------------------
# C. Per-tenant isolation
# ---------------------------------------------------------------------------

class _FakeProjectConfig:
    pass


def _make_registry(data_root):
    return WorkspaceRegistry(
        data_root=data_root,
        build_tool_executors=lambda store, **_: {},
        tool_definitions=[],
        project_config=_FakeProjectConfig(),
    )


def _recorded_turns(sessions_dir: Path, user_id: str) -> list[str]:
    """The text of every turn in the user's session logs under this directory."""
    turns = []
    for path in _session_files(sessions_dir, user_id):
        turns.extend(event["content"] for event in _read_jsonl(path) if event["event"] == "turn")
    return turns


def test_workspaces_do_not_share_state(tmp_path):
    """Two workspaces never share a knowledge store or session directory. The
    same user writes one entry and one turn in each. Each store must return
    only its own entry, from a file directly in its own workspace root, and
    each root's sessions directory must hold only its own turn."""
    reg = _make_registry(tmp_path)
    a = reg.get("tenant-a")
    b = reg.get("tenant-b")

    a.store.write_entry("observation", "secret-A", "jeff")
    b.store.write_entry("observation", "secret-B", "jeff")
    a.session_mgr.record_user_turn("jeff", "question for A")
    b.session_mgr.record_user_turn("jeff", "question for B")

    assert [entry.content for entry in a.store.read_entries()] == ["secret-A"]
    assert [entry.content for entry in b.store.read_entries()] == ["secret-B"]
    assert a.store_path.resolve().parent == (tmp_path / "tenant-a").resolve()
    assert b.store_path.resolve().parent == (tmp_path / "tenant-b").resolve()
    assert _recorded_turns(tmp_path / "tenant-a" / "sessions", "jeff") == ["question for A"]
    assert _recorded_turns(tmp_path / "tenant-b" / "sessions", "jeff") == ["question for B"]


# ---------------------------------------------------------------------------
# D. Robustness of the authoritative on-disk session log
# ---------------------------------------------------------------------------

def test_legacy_active_sessions_file_is_not_read_or_rewritten(manager):
    """A leftover active-session sidecar cannot affect the unified session log."""
    user_id = "jeff"
    _replay(manager, user_id, [("user", "hello")])

    active_path = manager._sessions_dir.parent / "active_sessions.json"
    active_path.write_text("{not valid json")

    manager.record_user_turn(user_id, "next turn")

    assert active_path.read_text() == "{not valid json"
    events = _read_jsonl(_session_files(manager._sessions_dir, user_id)[0])
    assert events[-1]["content"] == "next turn"


def test_workspace_dir_deleted_mid_session_fails_loudly(manager):
    """If the workspace directory is removed between two record_*_turn
    calls (admin error / disk wipe), the next write must fail loudly.
    SessionFileWriter holds a path to a now-missing parent directory;
    open(..., 'a') will raise FileNotFoundError. Silent recovery would
    mask data loss."""
    user_id = "jeff"
    _replay(manager, user_id, [("user", "hello"), ("assistant", "hi")])

    # Wipe the workspace root (parent of sessions_dir).
    shutil.rmtree(manager._sessions_dir.parent)

    with pytest.raises(FileNotFoundError):
        manager.record_user_turn(user_id, "after disaster")


def test_concurrent_turns_share_one_ordered_session_log(manager):
    """Concurrent first turns create one session and complete JSONL events."""
    user_id = "jeff"

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(
            lambda index: manager.record_user_turn(user_id, f"turn {index}"),
            range(8),
        ))

    files = _session_files(manager._sessions_dir, user_id)
    events = _read_jsonl(files[0])
    turns = [event for event in events if event["event"] == "turn"]

    assert len(files) == 1
    assert [event["index"] for event in turns] == list(range(8))
    assert {event["content"] for event in turns} == {f"turn {index}" for index in range(8)}


# ---------------------------------------------------------------------------
# session_start never consumes the background queue
# ---------------------------------------------------------------------------


def _enqueue_inv_task(store, description: str = "do thing") -> str:
    """Write a background_task entry shaped like intent_review writes."""
    return store.write_entry(
        entry_type="background_task",
        content=json.dumps({
            "pending_investigation": True,
            "scope": {
                "description":    description,
                "consumer":       "jeff",
                "benefit":        "",
                "required_data":  [],
                "estimated_cost": "light",
                "source":         "implicit",
            },
        }),
        source_user="system",
    )


def _record_client_requests(monkeypatch) -> list:
    """A list that gains one item whenever any model call asks for its client. No client is given."""
    requests = []

    def refuse():
        requests.append("client")
        raise RuntimeError("Session start asked for a model client")

    monkeypatch.setattr("opal.core_utils._get_client", refuse)
    return requests


def test_session_start_does_not_claim_pending_background_work(manager, monkeypatch):
    """Opening a session reports pending work without executing it: the task is
    neither claimed nor stale, the store file keeps its exact bytes, so not even
    a claim released again was written, and nothing asks for a model client."""
    eid = _enqueue_inv_task(manager._store, "first task")
    stored = manager._store.store_path.read_bytes()
    client_requests = _record_client_requests(monkeypatch)

    greeting = manager.start_session("jeff")
    entry = manager._store.get_entry(eid)
    assert "queued" in greeting
    assert entry.stale is False
    assert (entry.metadata or {}).get("investigation_status") is None
    assert manager._store.store_path.read_bytes() == stored
    assert client_requests == []


def _recording(reads: list, name: str, method):
    """The store method, adding its name and arguments to reads at each call."""
    def read(*args, **kwargs):
        reads.append((name, args, kwargs))
        return method(*args, **kwargs)
    return read


def test_session_start_reads_one_store_snapshot_and_has_no_reasoning_runtime(manager, monkeypatch):
    """With nothing stored, the greeting path calls the store's public read
    methods once, for the snapshot Jeff may see. It asks for no model client
    and owns no greeter or investigator agent."""
    reads = []
    for name in dir(manager._store):
        if name.startswith(("get_", "read_")):
            monkeypatch.setattr(manager._store, name, _recording(reads, name, getattr(manager._store, name)))
    client_requests = _record_client_requests(monkeypatch)

    greeting = manager.start_session("jeff")

    assert greeting == "Welcome back. Nothing new is ready for you."
    assert reads == [("read_entries", (), {"viewer": "jeff"})]
    assert client_requests == []
    assert not hasattr(manager, "_greeter")
    assert not hasattr(manager, "_investigator")
