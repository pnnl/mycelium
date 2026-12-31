"""Test contract: BackgroundInvestigator's helper methods and its
attribution policy behave correctly without any real LLM traffic.
_extract_entry_id parses the entry_id out of an agent message trail
containing one or more store_write tool calls; investigate() refuses to persist
a finding when agent_loop returns a final answer without store_write;
_build_goal renders a TaskScope into the prompt text the agent receives;
_execute_tool wraps unknown-tool and tool-exception cases as JSON errors
instead of crashing the loop; the investigate() attribution policy stamps
source_user, derived_from_user, pending_review, and system_generated correctly
based on whether the scope was user-explicit or system-inferred. The extended-
thinking propagation test pins that agent_loop actually sends the `thinking`
block + `temperature=1.0` to the Bedrock SDK when reasoning_effort is high —
without this, multi-step investigations regress silently.

How: call helpers directly against hand-built messages and FakeScope
inputs; stub agent_loop with a fake that injects a single store_write
result so investigate() reaches its metadata-stamping branch without an
LLM call; stub the Anthropic SDK client to capture the request body and
inspect what agent_loop sends.

Out of scope: the multi-step agent_loop investigation chains themselves
(those run in test_investigator_chain.py under the regression tier).
"""

import json
import re

import pytest

pytestmark = pytest.mark.gate
from dataclasses import dataclass

from opal.agentic_analysis.background_investigator import BackgroundInvestigator
from opal.capability_registry import (
    SPECIALIST_PACKS,
    background_capabilities,
    specialist_instructions,
)
from opal.core_utils import _MAX_ITERATIONS_NO_PROGRESS_SENTINEL
from opal.tool_executors import background_tool_instructions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@dataclass
class FakeScope:
    description: str = "Test investigation"
    benefit: str = "Testing"
    required_data: list = None
    consumer: str = "jeff"
    estimated_cost: str = "light"
    source: str = "explicit"

    def __post_init__(self):
        if self.required_data is None:
            self.required_data = []


def _tool_definition(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


def test_system_prompt_is_domain_neutral_with_workspace_constraints_injected():
    """The shared prompt quotes no whole specialist pack rule or semicolon-separated clause of one, however it is
    wrapped or capitalized, and names no tool that a pack adds. A configured prompt keeps the shared prompt and lists
    every workspace rule under the constraints heading. Whether a model obeys a rule, or whether other wording,
    including a shorter piece of a rule, leans toward one field, is outside this check."""
    generic = BackgroundInvestigator(
        tool_executors={},
        tool_definitions=[],
        knowledge_store=None,
    )._system_prompt
    workspace_rules = [*background_tool_instructions(), "Use the curated graph only."]
    configured = BackgroundInvestigator(
        tool_executors={},
        tool_definitions=[],
        knowledge_store=None,
        workspace_instructions=workspace_rules,
    )._system_prompt
    specialist_tools = background_capabilities(SPECIALIST_PACKS) - background_capabilities([])
    specialist_clauses = [
        clause.strip(" .").lower()
        for rule in specialist_instructions(SPECIALIST_PACKS)
        for clause in rule.split(";")
    ]
    generic_on_one_line = " ".join(generic.lower().split())
    _, _, constraints = configured.partition("Workspace-specific constraints")

    assert "Putida" not in generic
    assert "protein/lipid" not in generic
    assert 'include the word "pathway"' not in generic
    assert "enrichment" not in generic
    assert [clause for clause in specialist_clauses if clause in generic_on_one_line] == []
    assert specialist_tools.intersection(re.findall(r"\w+", generic)) == set()
    assert "enrichment" in configured
    assert generic in configured
    assert [rule for rule in workspace_rules if rule not in constraints] == []


# ---------------------------------------------------------------------------
# _extract_entry_id
# ---------------------------------------------------------------------------

def test_extract_entry_id_from_store_write():
    messages = [
        {"role": "user", "content": "investigate X"},
        {"role": "assistant", "tool_calls": [
            {"name": "analyze_differential", "arguments": {}, "id": "tc1",
             "result": json.dumps({"features": []})},
        ]},
        {"role": "assistant", "tool_calls": [
            {"name": "store_write", "arguments": {}, "id": "tc2",
             "result": json.dumps({"entry_id": "entry-042", "status": "stored"})},
        ]},
        {"role": "assistant", "content": "Done."},
    ]
    assert BackgroundInvestigator._extract_entry_id(messages) == "entry-042"


def test_extract_entry_id_no_store_write():
    messages = [
        {"role": "user", "content": "investigate X"},
        {"role": "assistant", "content": "I couldn't find anything."},
    ]
    assert BackgroundInvestigator._extract_entry_id(messages) is None


def test_extract_entry_id_malformed_result():
    messages = [
        {"role": "assistant", "tool_calls": [
            {"name": "store_write", "arguments": {}, "id": "tc1",
             "result": "not json"},
        ]},
    ]
    assert BackgroundInvestigator._extract_entry_id(messages) is None


def test_extract_entry_id_picks_last_store_write():
    messages = [
        {"role": "assistant", "tool_calls": [
            {"name": "store_write", "arguments": {}, "id": "tc1",
             "result": json.dumps({"entry_id": "entry-001", "status": "stored"})},
        ]},
        {"role": "assistant", "tool_calls": [
            {"name": "store_write", "arguments": {}, "id": "tc2",
             "result": json.dumps({"entry_id": "entry-002", "status": "stored"})},
        ]},
    ]
    assert BackgroundInvestigator._extract_entry_id(messages) == "entry-002"


# ---------------------------------------------------------------------------
# _build_goal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field, value, expected_substrings",
    [
        ("description",   "Compare ceramide recovery",             ["Compare ceramide recovery"]),
        ("benefit",       "Identifies non-recovering pathways",    ["Identifies non-recovering pathways"]),
        ("required_data", ["ds-001", "ds-002"],                    ["ds-001", "ds-002"]),
    ],
)
def test_build_goal_includes_each_scope_field(field, value, expected_substrings):
    """Build a FakeScope with one field set to a recognizable value, render
    it through BackgroundInvestigator._build_goal, and assert the value
    appears in the rendered prompt text. The test fails if any field is
    dropped from the goal that the investigator agent will read.
    """
    scope = FakeScope(**{field: value})
    goal = BackgroundInvestigator._build_goal(scope)
    for substring in expected_substrings:
        assert substring in goal


# ---------------------------------------------------------------------------
# _execute_tool error handling
# ---------------------------------------------------------------------------

def test_execute_tool_rejects_unadvertised_name():
    """A name absent from the advertised surface fails before executor lookup."""
    inv = BackgroundInvestigator(
        tool_executors={},
        tool_definitions=[],
        knowledge_store=None,
    )
    result = json.loads(inv._execute_tool("nonexistent", {}))
    assert result == {
        "error": "Tool is not enabled for this investigator: nonexistent"
    }


def test_execute_tool_exception():
    def _boom(**kw):
        raise ValueError("bad input")

    inv = BackgroundInvestigator(
        tool_executors={"boom": _boom},
        tool_definitions=[_tool_definition("boom")],
        knowledge_store=None,
    )
    result = json.loads(inv._execute_tool("boom", {}))
    assert "ValueError" in result["error"]


def test_execute_tool_injects_investigation_consumer_into_retrieval():
    """Read once with no user and once with another user's ID in the arguments. Both calls must reach the store as
    jeff, the viewer the investigation runs for, so the model's arguments cannot choose whose view is read."""
    calls = []

    def _store_get(**kwargs):
        calls.append(kwargs)
        return "{}"

    inv = BackgroundInvestigator(
        tool_executors={"store_get": _store_get},
        tool_definitions=[_tool_definition("store_get")],
        knowledge_store=None,
    )

    inv._execute_tool("store_get", {"entry_id": "entry-1"}, viewer="jeff")
    inv._execute_tool("store_get", {"entry_id": "entry-2", "user_id": "lummy"}, viewer="jeff")

    assert calls == [
        {"entry_id": "entry-1", "user_id": "jeff"},
        {"entry_id": "entry-2", "user_id": "jeff"},
    ]


# ---------------------------------------------------------------------------
# Reasoning mode propagates to the Bedrock request
# ---------------------------------------------------------------------------

def test_reasoning_mode_propagates_to_bedrock_request(monkeypatch):
    """Stub the Anthropic SDK client so agent_loop's outgoing request is
    captured instead of sent, run agent_loop with its default
    reasoning_effort='high', and assert the captured request body contains
    adaptive thinking with high output effort. The test fails if reasoning
    support silently stops being sent — multi-step investigations would
    regress without it.
    """
    captured: dict = {}

    class _StubResponse:
        stop_reason = "end_turn"
        class _TextBlock:
            type = "text"
            text = "done"
        content = [_TextBlock()]
        class _StubUsage:
            input_tokens = 0
            output_tokens = 0
        usage = _StubUsage()

    class _StubMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _StubResponse()

    class _StubClient:
        messages = _StubMessages()

    monkeypatch.setattr("opal.core_utils._get_client", lambda: _StubClient())

    from opal.core_utils import agent_loop
    msgs = [{"role": "user", "content": "test"}]
    agent_loop(
        system_prompt="sys",
        messages=msgs,
        tools=[],
        tool_executor=lambda n, a: "{}",
        max_iterations=1,
        verbose=False,
        # default reasoning_effort="high" — confirm it flips thinking on
    )

    assert "thinking" in captured, (
        f"agent_loop's request must include 'thinking' when reasoning_effort='high'. "
        f"Captured keys: {sorted(captured)}"
    )
    assert captured["thinking"]["type"] == "adaptive"
    assert captured["output_config"] == {"effort": "high"}
    assert "temperature" not in captured


# ---------------------------------------------------------------------------
# Attribution policy: how source_user, pending_review, system_generated,
# and derived_from_user get stamped on the finding investigate() returns.
# ---------------------------------------------------------------------------

def _stub_agent_loop_with_store_write(monkeypatch, entry_id: str):
    """Replace agent_loop with a fake that injects a single store_write
    tool-call result carrying the given entry_id, so investigate()'s
    metadata-stamping branch runs without an LLM call.
    """
    def _fake_agent_loop(*, system_prompt, messages, tools, tool_executor,
                        tool_log_path=None, max_iterations=15,
                        verbose=False, reasoning_effort="high"):
        messages.append({
            "role": "assistant",
            "tool_calls": [{
                "name": "store_write",
                "arguments": {},
                "id": "tc1",
                "result": json.dumps({"entry_id": entry_id, "status": "stored"}),
            }],
        })
        messages.append({"role": "assistant", "content": "Done."})
    monkeypatch.setattr("opal.agentic_analysis.background_investigator.agent_loop", _fake_agent_loop)


def _stub_agent_loop_with_final_answer(monkeypatch, answer: str):
    """Replace agent_loop with a fake that returns answer text only."""
    def _fake_agent_loop(*, system_prompt, messages, tools, tool_executor,
                        tool_log_path=None, max_iterations=15,
                        verbose=False, reasoning_effort="high"):
        messages.append({"role": "assistant", "content": answer})
        return answer

    monkeypatch.setattr("opal.agentic_analysis.background_investigator.agent_loop", _fake_agent_loop)


def test_investigate_does_not_persist_final_answer_without_store_write(monkeypatch, tmp_path):
    """Simulate agent_loop exhausting its tool budget and returning a final
    synthesized answer without a store_write call. investigate() must return
    None and leave the store without a finding, while still writing the
    notebook and exposing last_final_answer for the foreground caller.
    """
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    answer = "Stress panel result: katA and hmp are elevated in strain C."
    _stub_agent_loop_with_final_answer(monkeypatch, answer)

    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )
    scope = FakeScope(
        description="stress panel", source="explicit", consumer="erin",
    )

    returned = inv.investigate(scope, max_iterations=1, verbose=False)

    assert returned is None
    assert store.read_entries(entry_type="finding") == []
    assert inv.last_final_answer == answer
    assert inv.last_notebook_path
    assert inv.last_tool_chain == []
    assert inv.last_runtime_seconds is not None


def test_investigate_does_not_persist_iteration_sentinel(monkeypatch, tmp_path):
    """Simulate a run that truly made no progress and returned the historical
    max-iterations sentinel. investigate() must still return None and leave
    the store empty, because the sentinel is an operational failure rather than
    a scientific finding.
    """
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    _stub_agent_loop_with_final_answer(
        monkeypatch, _MAX_ITERATIONS_NO_PROGRESS_SENTINEL,
    )

    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )

    returned = inv.investigate(FakeScope(), max_iterations=1, verbose=False)

    assert returned is None
    assert store.read_entries(entry_type="finding") == []


def test_investigate_does_not_persist_malformed_tool_giveup(monkeypatch, tmp_path):
    """Simulate agent_loop giving up after repeated malformed tool-use blocks.
    investigate() must treat that apology as an operational failure, not as a
    scientific finding to attribute to the requesting user.
    """
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    giveup = (
        "I was unable to complete this turn: the model emitted a malformed "
        "tool-use block twice in a row."
    )
    _stub_agent_loop_with_final_answer(monkeypatch, giveup)

    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )

    scope = FakeScope(consumer="erin")
    returned = inv.investigate(scope, max_iterations=1, verbose=False)

    assert returned is None
    assert store.read_entries(entry_type="finding") == []


def test_investigate_implicit_source_keeps_system_attribution(monkeypatch, tmp_path):
    """Build a FakeScope with source='inferred' (system spotted the task, not
    user-asked) and consumer='lummy', run investigate(), then read the
    resulting entry. The test passes when source_user stays 'system' (the
    system genuinely made the call), metadata.derived_from_user is 'lummy'
    (records whose session it came from), and metadata.pending_review is
    True (the user must clear the finding before downstream code consumes
    it). system_generated must NOT be set — that flag is reserved for the
    explicit-source branch.
    """
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    eid = store.write_entry(
        entry_type="finding", content="system-synthesized finding",
        source_user="system",
    )
    _stub_agent_loop_with_store_write(monkeypatch, eid)

    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )
    scope = FakeScope(
        description="auto-generated task", source="inferred", consumer="lummy",
    )
    returned = inv.investigate(scope, max_iterations=1, verbose=False)
    assert returned == eid

    entry = store.get_entry(eid)
    assert entry.source_user == "system"
    assert entry.metadata.get("pending_review") is True
    assert entry.metadata.get("derived_from_user") == "lummy"
    assert "system_generated" not in (entry.metadata or {})


def test_investigate_explicit_source_attributes_to_consumer(monkeypatch, tmp_path):
    """Build a FakeScope with source='explicit' (user-asked, e.g. via the
    run_investigation MCP tool) and consumer='jeff', run investigate(),
    then read the resulting entry. The test passes when source_user flips
    to 'jeff' (the user who asked gets intellectual credit) and
    metadata.system_generated is True (transparency that the system
    actually executed it). pending_review and derived_from_user must NOT
    be set — the user consented by asking, so no review gate is needed.
    """
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    eid = store.write_entry(
        entry_type="finding", content="user-requested finding",
        source_user="system",
    )
    _stub_agent_loop_with_store_write(monkeypatch, eid)

    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )
    scope = FakeScope(
        description="user asked", source="explicit", consumer="jeff",
    )
    inv.investigate(scope, max_iterations=1, verbose=False)

    entry = store.get_entry(eid)
    assert entry.source_user == "jeff"
    assert entry.metadata.get("system_generated") is True
    assert "pending_review" not in (entry.metadata or {})
    assert "derived_from_user" not in (entry.metadata or {})


def test_investigate_explicit_no_consumer_falls_back_to_system(monkeypatch, tmp_path):
    """Build a FakeScope with source='explicit' but consumer='' (a defensive
    case that should not happen in practice), run investigate(), then read
    the resulting entry. The test passes when source_user stays 'system'
    (no silent attribution to an empty string) and metadata.pending_review
    is True (the implicit-source safety net still applies when no real
    consumer is identified).
    """
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    eid = store.write_entry(
        entry_type="finding", content="explicit no consumer",
        source_user="system",
    )
    _stub_agent_loop_with_store_write(monkeypatch, eid)

    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )
    scope = FakeScope(description="explicit no consumer", source="explicit", consumer="")
    inv.investigate(scope, max_iterations=1, verbose=False)

    entry = store.get_entry(eid)
    assert entry.source_user == "system"
    # Empty consumer means no explicit user; ADR-008 still applies for safety.
    assert entry.metadata.get("pending_review") is True


def test_finding_content_is_normalized_before_store_write():
    """The configured specialist normalizer changes immutable content before write."""
    seen = {}

    def store_write(**arguments):
        seen.update(arguments)
        return '{"entry_id": "finding-1"}'

    investigator = BackgroundInvestigator(
        tool_executors={"store_write": store_write},
        tool_definitions=[_tool_definition("store_write")],
        knowledge_store=None,
        finding_content_normalizer=lambda content: content.replace(
            "GO terms", "Gene Ontology (GO) terms"
        ),
    )

    investigator._execute_tool(
        "store_write",
        {"entry_type": "finding", "content": "Top GO terms were enriched."},
    )

    assert seen["content"] == "Top Gene Ontology (GO) terms were enriched."


def test_raw_source_filename_is_not_forwarded_as_derived_from(tmp_path):
    """A raw workspace filename remains content provenance and cannot masquerade as an entry ID."""
    seen = {}

    def store_write(**arguments):
        seen.update(arguments)
        return '{"entry_id": "finding-1"}'

    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "ks.jsonl"))
    investigator = BackgroundInvestigator(
        tool_executors={"store_write": store_write},
        tool_definitions=[_tool_definition("store_write")],
        knowledge_store=store,
    )

    result = json.loads(investigator._execute_tool(
        "store_write",
        {
            "entry_type": "finding",
            "source_user": "system",
            "content": "Values came from results.xlsx.",
            "derived_from": "results.xlsx",
        },
    ))

    assert seen["derived_from"] == ""
    assert result["entry_id"] == "finding-1"
    assert result["ignored_non_entry_source_files"] == ["results.xlsx"]


def test_investigator_refuses_executor_outside_advertised_surface():
    """An installed but unadvertised capability cannot execute a side effect."""
    called = False

    def hidden_executor(**_arguments):
        nonlocal called
        called = True
        return "should not run"

    investigator = BackgroundInvestigator(
        tool_executors={"biocyc_query": hidden_executor},
        tool_definitions=[_tool_definition("run_differential")],
        knowledge_store=None,
    )

    result = json.loads(investigator._execute_tool("biocyc_query", {}))

    assert result == {
        "error": "Tool is not enabled for this investigator: biocyc_query"
    }
    assert called is False


@pytest.fixture(autouse=True)
def _isolate_optional_context_model(monkeypatch):
    """These helper tests isolate investigator behavior; real preflight selection is covered by retrieval regressions."""
    import opal.agentic_analysis.context_execution as context_execution
    monkeypatch.setattr(context_execution, 'get_network_context', lambda *args, **kwargs: dict(
        status='completed_empty', entries=[], routes=[], trace=dict(retrieved=[], injected=[], used=[], model_calls=0)))
