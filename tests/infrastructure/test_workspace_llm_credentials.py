"""Test contract: a workspace that names its own LLM credential has every
server-side call billed to it, on every thread that does work for it, and
never falls back to the server's shared credential.

How: write workspace project.yaml files with `llm` blocks and credential files
in a temporary credentials directory, then ask core_utils._get_client() which
client it would build from inside the MCP tool runtime, a background worker
tick, a manual Pollinate run and an intent review. The clients are built but
never sent a request, so these tests prove which credential each path selects,
not that a provider accepts it. One test raises a provider refusal from a
stand-in client to check that the error names the workspace credential.
Out of scope: a real provider call with a workspace credential, which
check_llm.py --workspace makes when an owner runs it.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from anthropic import Anthropic, AnthropicBedrock, AuthenticationError

from opal import background_worker as background_worker_module
from opal import core_utils
from opal.background_worker import BackgroundWorker
from opal.knowledge_store import KnowledgeStore
from opal.llm_credentials import WorkspaceCredentialError, resolve_workspace_llm
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager
from opal.tool_runtime import ToolRuntime

pytestmark = pytest.mark.gate


@pytest.fixture(autouse=True)
def server_environment(tmp_path, monkeypatch):
    """Every test starts with a shared Anthropic API key on the server, no root
    auth settings, and an empty credentials directory."""
    monkeypatch.setattr(core_utils, "_root_auth_cached", {})
    monkeypatch.setenv("OPAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-shared-key")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "server-shared-token")
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    monkeypatch.setenv("OPAL_CREDENTIALS_DIR", str(credentials))
    return credentials


def _store_credential(credentials: Path, name: str, line: str, mode: int = 0o600) -> Path:
    path = credentials / f"{name}.env"
    path.write_text(line + "\n")
    path.chmod(mode)
    return path


def _workspace_config(tmp_path: Path, workspace_id: str, llm_block: str | None) -> ProjectConfig:
    folder = tmp_path / "distros" / workspace_id
    folder.mkdir(parents=True)
    text = "project:\n  name: test\npaths:\n  data_root: store\n"
    if llm_block is not None:
        text += llm_block
    (folder / "project.yaml").write_text(text)
    return ProjectConfig(str(folder))


def _selected_credential() -> tuple[str, str | None]:
    """Name the client _get_client() builds here and the bearer or API key it carries."""
    client = core_utils._get_client()
    kind = "anthropic" if isinstance(client, Anthropic) else "bedrock"
    return kind, client.api_key


ANTHROPIC_BLOCK = "llm:\n  provider: anthropic\n  credential: {name}\n"


# ---------------------------------------------------------------------------
# Choosing the client
# ---------------------------------------------------------------------------

def test_anthropic_workspace_uses_its_stored_key(tmp_path, server_environment):
    """Inside a workspace that names an Anthropic credential, the client carries
    the key from that credential's file, not the server's ANTHROPIC_API_KEY."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    config = _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a"))

    with core_utils.workspace_llm_scope("team-a", config):
        selected = _selected_credential()

    assert selected == ("anthropic", "team-a-key")


def test_bedrock_workspace_uses_its_stored_token_and_region(tmp_path, server_environment):
    """A Bedrock workspace with a stored bearer token gets a Bedrock client with
    that token and the workspace's region, even though the server runs the
    Anthropic API provider and has its own Bedrock token set."""
    _store_credential(server_environment, "team_b", "export AWS_BEARER_TOKEN_BEDROCK='team-b-token'")
    block = "llm:\n  provider: bedrock\n  credential: team_b\n  region: us-west-2\n"
    config = _workspace_config(tmp_path, "team-b", block)

    with core_utils.workspace_llm_scope("team-b", config):
        client = core_utils._get_client()

    assert isinstance(client, AnthropicBedrock)
    assert (client.api_key, client.aws_region) == ("team-b-token", "us-west-2")


def test_workspace_without_a_credential_uses_the_shared_one(tmp_path):
    """A workspace whose project.yaml has no llm block, and a call made outside
    any workspace, both use the server's shared credential as before."""
    config = _workspace_config(tmp_path, "legacy", None)

    with core_utils.workspace_llm_scope("legacy", config):
        inside = _selected_credential()
    outside = _selected_credential()

    assert inside == outside == ("anthropic", "server-shared-key")


def test_required_workspace_credential_refuses_the_shared_one(tmp_path, monkeypatch):
    """With auth.require_workspace_credential true, a workspace with no llm
    block and a call outside any workspace both fail before any client is
    built, and the credential checks report that none is configured."""
    monkeypatch.setattr(core_utils, "_root_auth_cached", {"require_workspace_credential": True})
    config = _workspace_config(tmp_path, "legacy", None)

    with core_utils.workspace_llm_scope("legacy", config):
        with pytest.raises(RuntimeError, match="'legacy' names no llm credential"):
            core_utils._get_client()
        assert core_utils.llm_credentials_configured() is False
    with pytest.raises(RuntimeError, match="outside any workspace"):
        core_utils._get_client()


# ---------------------------------------------------------------------------
# Failing closed
# ---------------------------------------------------------------------------

def test_missing_credential_file_fails_without_revealing_or_falling_back(tmp_path):
    """Naming a credential whose file does not exist fails when the workspace
    call begins, with an error naming the workspace and credential, so no call
    can quietly use the shared key."""
    config = _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a"))

    with pytest.raises(WorkspaceCredentialError, match="'team-a' names credential 'team_a'"):
        with core_utils.workspace_llm_scope("team-a", config):
            pass


def test_credential_file_readable_by_others_is_refused(server_environment):
    """A credential file that other accounts can read is refused, with the
    chmod that fixes it, and the error does not contain the key."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key", mode=0o644)
    declaration = {"provider": "anthropic", "credential": "team_a"}

    with pytest.raises(WorkspaceCredentialError, match="chmod 600") as raised:
        resolve_workspace_llm("team-a", declaration)

    assert "team-a-key" not in str(raised.value)


def test_credential_file_without_the_providers_variable_is_refused(server_environment):
    """A Bedrock credential whose file holds only an Anthropic key is refused by
    naming the variable it lacks."""
    _store_credential(server_environment, "team_b", "ANTHROPIC_API_KEY=wrong-kind")

    with pytest.raises(WorkspaceCredentialError, match="does not set AWS_BEARER_TOKEN_BEDROCK"):
        resolve_workspace_llm("team-b", {"provider": "bedrock", "credential": "team_b"})


@pytest.mark.parametrize(
    ("declaration", "phrase"),
    [
        ("not a mapping", "must be a mapping"),
        ({"provider": "anthropic", "credential": "a", "api_key": "x"}, "unknown keys"),
        ({"provider": "openai", "credential": "a"}, "anthropic or bedrock"),
        ({"provider": "anthropic"}, "must name a credential"),
        ({"provider": "anthropic", "credential": "a", "region": "us-west-2"}, "applies only to bedrock"),
        ({"provider": "bedrock"}, "must name a credential"),
        ({"provider": "bedrock", "credential": "a", "aws_profile": "p"}, "unknown keys"),
        ({"provider": "anthropic", "credential": "../etc/passwd"}, "may contain only"),
    ],
)
def test_malformed_declarations_are_refused(declaration, phrase):
    """Each parametrized case is an llm block that must be refused before any
    file is read, paired with a phrase its error must contain: not a mapping,
    an unknown key such as an inline api_key, an unsupported provider, a
    missing credential, a Bedrock-only setting on the Anthropic API, a Bedrock
    block with no credential, an AWS profile (not supported for a workspace),
    and a name that would leave the directory."""
    with pytest.raises(WorkspaceCredentialError, match=phrase):
        resolve_workspace_llm("team-a", declaration)


def test_resolved_credential_never_prints_its_value(server_environment):
    """The resolved credential's repr, which a log line or traceback could
    show, names the credential but not the key."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")

    resolved = resolve_workspace_llm("team-a", {"provider": "anthropic", "credential": "team_a"})

    assert "team_a" in repr(resolved)
    assert "team-a-key" not in repr(resolved)


class _RefusingClient:
    """Stands in for a provider client whose every request is refused with a 401."""

    class messages:
        @staticmethod
        def create(**_request):
            request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            raise AuthenticationError("invalid x-api-key", response=httpx.Response(401, request=request), body=None)


def test_provider_refusal_names_the_workspace_credential(tmp_path, server_environment):
    """When the provider refuses a request made with a workspace's own key, the
    error keeps the SDK's AuthenticationError class and 401 status but also names
    the workspace and credential, never the key. Outside a workspace the
    provider's error passes through unchanged. A stand-in client raises the
    refusal, so this does not show what a real provider returns."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    config = _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a"))

    with core_utils.workspace_llm_scope("team-a", config):
        with pytest.raises(AuthenticationError) as inside:
            core_utils._create_unbudgeted_message(_RefusingClient(), model="m", messages=[])
    with pytest.raises(AuthenticationError) as outside:
        core_utils._create_unbudgeted_message(_RefusingClient(), model="m", messages=[])

    assert inside.value.status_code == 401
    assert "'team-a'" in str(inside.value) and "'team_a'" in str(inside.value)
    assert "team-a-key" not in str(inside.value)
    assert str(outside.value) == "invalid x-api-key"


# ---------------------------------------------------------------------------
# Following the workspace into each thread
# ---------------------------------------------------------------------------

def test_tool_runtime_bills_each_call_to_its_workspace(tmp_path, server_environment):
    """Two MCP calls for two workspaces run on the runtime's worker threads, and
    each handler's client carries its own workspace's key."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    _store_credential(server_environment, "team_b", "ANTHROPIC_API_KEY=team-b-key")
    configs = {
        "team-a": _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a")),
        "team-b": _workspace_config(tmp_path, "team-b", ANTHROPIC_BLOCK.format(name="team_b")),
    }
    runtime = ToolRuntime(llm_scope=lambda ws: core_utils.workspace_llm_scope(ws, configs[ws]))

    def handler(workspace_id: str) -> str:
        return _selected_credential()[1]

    wrapped = runtime.wrap("probe", handler)
    try:
        keys = [asyncio.run(wrapped(workspace_id=ws)) for ws in ("team-a", "team-b")]
    finally:
        runtime.shutdown()

    assert keys == ["team-a-key", "team-b-key"]


class _Context:
    def __init__(self, workspace_id: str, root: Path, config: ProjectConfig):
        self.workspace_id = workspace_id
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
        self.project_config = config


class _Registry:
    def __init__(self, contexts):
        self._contexts = {context.workspace_id: context for context in contexts}

    def iter_contexts(self):
        yield from self._contexts.items()

    def get(self, workspace_id):
        return self._contexts[workspace_id]

    def reload_project_config(self, workspace_id):
        return self._contexts[workspace_id].project_config


class _RecordingInvestigator:
    """Writes a finding and records the key its thread's client would use."""

    def __init__(self, context, keys):
        self._context = context
        self._keys = keys

    def investigate(self, scope):
        self._keys[self._context.workspace_id] = _selected_credential()[1]
        return self._context.store.write_entry("finding", "Recorded test result", "system")


def _queue_investigation(store: KnowledgeStore) -> str:
    return store.write_entry(
        entry_type="background_task",
        content=json.dumps({
            "pending_investigation": True,
            "scope": {
                "description": "investigate", "consumer": "pilot-user", "benefit": "test",
                "required_data": [], "estimated_cost": "light", "source": "explicit",
            },
        }),
        source_user="system",
    )


def test_background_worker_bills_each_workspace_drain_to_its_own_key(tmp_path, server_environment):
    """One worker tick drains two workspaces on its thread pool; each queued
    investigation's client carries its own workspace's key."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    _store_credential(server_environment, "team_b", "ANTHROPIC_API_KEY=team-b-key")
    contexts = [
        _Context(ws, tmp_path / "store" / ws,
                 _workspace_config(tmp_path, ws, ANTHROPIC_BLOCK.format(name=name)))
        for ws, name in (("team-a", "team_a"), ("team-b", "team_b"))
    ]
    for context in contexts:
        _queue_investigation(context.store)
    keys: dict[str, str] = {}
    worker = BackgroundWorker(
        _Registry(contexts),
        build_investigator=lambda context: _RecordingInvestigator(context, keys),
    )

    worker.tick()

    assert keys == {"team-a": "team-a-key", "team-b": "team-b-key"}


def test_worker_skips_a_workspace_whose_credential_is_unusable(tmp_path):
    """A workspace naming a credential with no file is skipped: its queued
    investigation is neither run nor failed, so it waits for the owner."""
    context = _Context("team-a", tmp_path / "store" / "team-a",
                       _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a")))
    task_id = _queue_investigation(context.store)
    keys: dict[str, str] = {}
    worker = BackgroundWorker(
        _Registry([context]),
        build_investigator=lambda ctx: _RecordingInvestigator(ctx, keys),
    )

    ran = worker.tick()

    assert (ran, keys) == (0, {})
    assert context.store.get_entry(task_id).metadata.get("investigation_status") is None


def test_manual_pollinate_run_bills_its_workspace(tmp_path, server_environment, monkeypatch):
    """The operator's one-workspace Pollinate run dispatches its batch with the
    workspace's own key."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    context = _Context("team-a", tmp_path / "store" / "team-a",
                       _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a")))
    context.store.write_entry(
        entry_type="background_task",
        content=json.dumps({"pollinate_task_version": 3, "task_type": "pollinate",
                            "pending_pollination": True, "candidate_entry_ids": []}),
        source_user="system",
        metadata={"task_type": "pollinate"},
    )
    keys = []

    def recording_dispatch(**_kwargs):
        keys.append(_selected_credential()[1])
        return {"skipped": True, "reason": "test"}

    monkeypatch.setattr(background_worker_module.pollinate_mod, "dispatch_pollinate_task", recording_dispatch)
    worker = BackgroundWorker(_Registry([context]), build_investigator=lambda ctx: None)

    result = worker.run_pollination_once("team-a")

    assert (result["status"], keys) == ("completed", ["team-a-key"])


def test_intent_review_on_a_pool_thread_bills_its_workspace(tmp_path, server_environment, monkeypatch):
    """Intent review runs on its own thread after a session closes. Run on a
    fresh thread, outside any scope, the review's client still carries the
    workspace's key."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    config = _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a"))
    root = tmp_path / "store" / "team-a"
    (root / "sessions").mkdir(parents=True)
    manager = SessionManager(
        knowledge_store=KnowledgeStore(str(root / "knowledge_store.jsonl")),
        tool_executors={},
        tool_definitions=[],
        sessions_dir=root / "sessions",
        project_config=config,
        workspace_id="team-a",
        workspace_root=root,
    )
    keys = []

    def recording_review(**_kwargs):
        from opal.intent_review import IntentReviewResult
        keys.append(_selected_credential()[1])
        return IntentReviewResult()

    monkeypatch.setattr("opal.session_integration.review_user_intent", recording_review)
    transcript = [{"role": "user", "content": "hello"}]
    review = threading.Thread(target=manager._run_intent_review, args=("pilot-user", "s-1", transcript, set()))
    review.start()
    review.join()

    assert keys == ["team-a-key"]


# ---------------------------------------------------------------------------
# Development and setup work
# ---------------------------------------------------------------------------

def test_server_work_uses_the_shared_credential_even_when_required(tmp_path, server_environment, monkeypatch):
    """Development and setup work for a workspace that names its own key still
    uses the server's shared key, even with auth.require_workspace_credential
    true, and its usage records name the workspace and the credential "server"."""
    monkeypatch.setattr(core_utils, "_root_auth_cached", {"require_workspace_credential": True})
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")

    with core_utils.server_llm_scope("team-a"):
        selected = _selected_credential()
        configured = core_utils.llm_credentials_configured()
        fields = dict(core_utils._LLM_USAGE_CONTEXT.get())

    assert selected == ("anthropic", "server-shared-key")
    assert configured is True
    assert fields == {"workspace_id": "team-a", "credential": "server"}


def test_intent_review_follows_the_scope_that_closed_the_session(tmp_path, server_environment, monkeypatch):
    """Intent review runs on a pool thread after a session closes. A review
    dispatched from development work uses the server's shared key; one
    dispatched from a workspace's own work uses the workspace's key. The review
    call itself is replaced by a recorder, so no LLM call is made."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    manager = _session_manager(tmp_path, _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a")))
    keys = _record_review_keys(monkeypatch)
    transcript = [{"role": "user", "content": "hello"}]

    with core_utils.server_llm_scope("team-a"):
        manager._dispatch_async_review("pilot-user", "s-dev", transcript).result()
    with core_utils.workspace_llm_scope("team-a", manager._project_config):
        manager._dispatch_async_review("pilot-user", "s-team", transcript).result()

    assert keys == ["server-shared-key", "team-a-key"]


def test_simulated_session_runs_on_the_shared_credential(tmp_path, server_environment, monkeypatch):
    """SessionRunner plays the researcher's Claude for probes, the simulator and
    evals, so starting, running and ending its session all use the server's
    shared key even with auth.require_workspace_credential true. agent_loop is
    replaced by a recorder, so no LLM call is made."""
    import evals.session_runner as session_runner

    monkeypatch.setattr(core_utils, "_root_auth_cached", {"require_workspace_credential": True})
    keys = []
    manager = SimpleNamespace(
        enable_automatic_review=lambda: None,
        start_session=lambda user_id: keys.append(("start", _selected_credential()[1])),
        record_user_turn=lambda user_id, message: None,
        record_assistant_turn=lambda user_id, message: None,
        end_session=lambda user_id: keys.append(("end", _selected_credential()[1])),
    )
    workspace = SimpleNamespace(root=tmp_path, workspace_id="sim-test", store=object(), session_mgr=manager, project_config=None)
    monkeypatch.setattr(session_runner, "build_tool_executors", lambda *a, **k: {})
    monkeypatch.setattr(session_runner, "wrap_for_session", lambda raw, **k: raw)
    monkeypatch.setattr(session_runner, "agent_loop", lambda **_kwargs: keys.append(("turn", _selected_credential()[1])) or "ok")
    instructions = tmp_path / "project_instructions.md"
    instructions.write_text("workspace=FILL_IN_YOUR_WORKSPACE_ID\nuser=FILL_IN_YOUR_USER_ID\n")
    runner = session_runner.SessionRunner(
        workspace, user_id="jeff", data_dir=str(tmp_path), schema_dir=str(tmp_path), instructions_path=instructions,
    )

    runner.start()
    runner.turn("hello")
    runner.end()

    assert keys == [("start", "server-shared-key"), ("turn", "server-shared-key"), ("end", "server-shared-key")]


def _session_manager(tmp_path: Path, config: ProjectConfig) -> SessionManager:
    root = tmp_path / "store" / "team-a"
    (root / "sessions").mkdir(parents=True)
    return SessionManager(
        knowledge_store=KnowledgeStore(str(root / "knowledge_store.jsonl")),
        tool_executors={},
        tool_definitions=[],
        sessions_dir=root / "sessions",
        project_config=config,
        workspace_id="team-a",
        workspace_root=root,
    )


def _record_review_keys(monkeypatch) -> list:
    """Replace the review's LLM call with one that records the key its client would carry."""
    from opal.intent_review import IntentReviewResult

    keys = []

    def recording_review(**_kwargs):
        keys.append(_selected_credential()[1])
        return IntentReviewResult()

    monkeypatch.setattr("opal.session_integration.review_user_intent", recording_review)
    return keys


# ---------------------------------------------------------------------------
# Recording and configuration
# ---------------------------------------------------------------------------

def test_usage_records_name_the_workspace_and_credential(tmp_path, server_environment):
    """Inside a workspace scope the usage-ledger fields carry the workspace and
    the credential's name; a workspace with no credential records "server"."""
    _store_credential(server_environment, "team_a", "ANTHROPIC_API_KEY=team-a-key")
    own = _workspace_config(tmp_path, "team-a", ANTHROPIC_BLOCK.format(name="team_a"))
    shared = _workspace_config(tmp_path, "legacy", None)

    with core_utils.workspace_llm_scope("team-a", own):
        own_fields = dict(core_utils._LLM_USAGE_CONTEXT.get())
    with core_utils.workspace_llm_scope("legacy", shared):
        shared_fields = dict(core_utils._LLM_USAGE_CONTEXT.get())

    assert own_fields == {"workspace_id": "team-a", "credential": "team_a"}
    assert shared_fields == {"workspace_id": "legacy", "credential": "server"}


def test_changed_declaration_applies_without_reopening_the_workspace(tmp_path, server_environment):
    """ProjectConfig.llm re-reads project.yaml, so a config cached before the
    owner added an llm block already reports the new declaration."""
    config = _workspace_config(tmp_path, "team-a", None)
    assert config.llm is None

    with open(Path(config._root) / "project.yaml", "a") as f:
        f.write(ANTHROPIC_BLOCK.format(name="team_a"))

    assert config.llm == {"provider": "anthropic", "credential": "team_a"}
