"""Test contract: apply_review_result validates a hand-built review JSON
before writing it, applies each valid mutation exactly once, and leaves
the knowledge store unchanged when validation fails. The file also
checks that SessionManager.mark_idle flips a user's session state to
idle and dispatches the async review with the correct transcript.

How: build a SessionManager over a real KnowledgeStore in tmp_path.
The apply tests construct a parsed-dict by hand (no LLM) and call
apply_review_result directly. The mark_idle tests swap the manager's
ThreadPoolExecutor for a CapturingExecutor that records submissions
without running them, so the dispatch path is observable without any
LLM traffic.

Out of scope: LLM-driven correctness of review_user_intent — covered
in test_intent_review_evals.py.
"""

import json
from concurrent.futures import Future
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

import opal.session_integration as session_integration_mod
from opal.intent_review import apply_review_result, _build_user_prompt
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.review_journal import SessionReviewJournal
from opal.session_integration import (
    SessionManager,
    _extract_referenced_entry_ids,
    _load_referenced_store_entries,
)


class _ReferenceProjectConfig:
    @property
    def datasets(self):
        return {
            "proteomics_results": {
                "file": "example_results_protein_adjusted_pvalues.xlsx",
                "type": "proteomics_results",
            },
        }


# ---------------------------------------------------------------------------
# Shared fixture: real SessionManager + KnowledgeStore, tmp paths
# ---------------------------------------------------------------------------

@pytest.fixture
def manager(tmp_path):
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    sessions_dir = tmp_path / "sessions"
    return SessionManager(
        knowledge_store=store,
        tool_executors={},
        tool_definitions=[],
        sessions_dir=sessions_dir,
    )


def _empty_review(**overrides) -> dict:
    review = {
        "new_statements": [],
        "resolutions": [],
        "merges": [],
        "implicit_intents": [],
        "task_scopes": [],
        "cross_user_links": [],
        "no_new_work": False,
    }
    review.update(overrides)
    return review


def _valid_task_scope(**overrides) -> dict:
    scope = {
        "description": "Test oxidative-stress proteins against citrate at 24h.",
        "benefit": "Clarifies whether the DO oscillation hypothesis is actionable.",
        "required_data": ["proteomics dataset", "citrate metabolomics measurements"],
        "estimated_cost": "moderate",
        "source": "explicit",
    }
    scope.update(overrides)
    return scope


def _write_reference_schema(schema_dir: Path) -> None:
    schema_dir.mkdir()
    schema = {
        "file": "example_results_protein_adjusted_pvalues.xlsx",
        "sheets": [{
            "conditions": ["Glucose"],
            "timepoints": ["24 hr"],
            "feature_names_sample": ["SOD1"],
        }],
    }
    (schema_dir / "schema__proteomics.json").write_text(json.dumps(schema))


# ---------------------------------------------------------------------------
# 1. mark_idle flips state and is reversed by the next turn
# ---------------------------------------------------------------------------

class _CapturingExecutor:
    """Stand-in for ThreadPoolExecutor that records every submit() call
    in self.submissions and never runs the submitted callable. Lets the
    mark_idle tests observe the dispatch payload without firing the
    async review (which would hit the LLM).
    """
    def __init__(self):
        self.submissions: list[tuple] = []

    def submit(self, fn, *args, **kwargs) -> Future:
        self.submissions.append((fn, args, kwargs))
        f: Future = Future()
        f.set_result(None)
        return f

    def shutdown(self, wait: bool = True) -> None:
        pass


def test_mark_idle_records_boundary_without_closing_session(manager):
    """Idle is durable in the unified log and the next turn uses the same session."""
    user_id = "jeff"
    manager.start_session(user_id)
    manager.record_user_turn(user_id, "hello")
    # Replace executor before mark_idle so review never tries to run for real.
    manager._review_executor = _CapturingExecutor()

    manager.mark_idle(user_id)

    sid_before = manager.active_session_id(user_id)
    session_path = next((manager._sessions_dir / user_id).glob("*.jsonl"))
    events = [json.loads(line) for line in session_path.read_text().splitlines()]
    assert events[-1]["event"] == "session_idle"

    manager.record_user_turn(user_id, "I'm back")
    assert manager.active_session_id(user_id) == sid_before
    assert not (manager._sessions_dir.parent / "active_sessions.json").exists()


# ---------------------------------------------------------------------------
# 2. mark_idle dispatches review with the right (user_id, session_id, transcript)
# ---------------------------------------------------------------------------

def test_mark_idle_dispatches_review_when_transcript_nonempty(manager):
    """Record one user turn and one assistant turn, swap the manager's
    review executor for a CapturingExecutor, then call mark_idle. The
    test passes when exactly one review submission was captured and
    its positional args are (user_id, session_id, transcript_snapshot)
    with the two turns in order.
    """
    user_id = "jeff"
    manager.start_session(user_id)
    manager.record_user_turn(user_id, "first user line")
    manager.record_assistant_turn(user_id, "first assistant reply")

    capturing = _CapturingExecutor()
    manager._review_executor = capturing

    manager.mark_idle(user_id)

    assert len(capturing.submissions) == 1, (
        f"Expected exactly one review submission, got {len(capturing.submissions)}"
    )
    fn, args, kwargs = capturing.submissions[0]
    # SessionManager._dispatch_async_review submits self._run_intent_review with
    # positional (user_id, session_id, transcript_snapshot).
    assert args[0] == user_id
    assert args[1] == manager._active_sessions[user_id]._file_writer.session_id
    transcript = args[2]
    assert transcript == [
        {"role": "user",      "content": "first user line"},
        {"role": "assistant", "content": "first assistant reply"},
    ]


def test_wait_for_reviews_can_raise_worker_failures(monkeypatch, manager):
    """Eval callers use raise_errors=True so a failed intent_review cannot
    look like a legitimate session with no captured store entries. The
    default production callback still logs asynchronously, but this path
    must re-raise the worker exception after the pool drains."""
    def failing_review(**kwargs):
        raise ValueError("intent json broke")

    monkeypatch.setattr(
        session_integration_mod, "review_user_intent", failing_review,
    )

    manager._dispatch_async_review(
        "jeff",
        "sess-fail",
        [{"role": "user", "content": "hello"}],
    )

    with pytest.raises(ValueError, match="intent json broke"):
        manager.wait_for_reviews(raise_errors=True)


# ---------------------------------------------------------------------------
# 3. apply step writes one entry per new_statement with structured fields
# ---------------------------------------------------------------------------

def test_review_apply_writes_new_statements(manager):
    """Hand-build a parsed review JSON with one new_statement of each
    tag (hypothesis, result, issue) and call apply_review_result. The
    test passes when three entries land in the store with the right
    entry_type per tag (hypothesis, finding, open_question), the right
    content field per tag (statement / statement / need), and the right
    per-tag metadata (tests / driver+computation / success).
    """
    parsed = {
        "new_statements": [
            {
                "tag":       "idea",
                "statement": "DO oscillation triggers oxidative stress at 24h.",
                "tests":     "Run pathway enrichment on Oscillation 24h proteomics differential.",
            },
            {
                "tag":         "result",
                "statement":  "ROS-response proteins are upregulated under Oscillation at 24h.",
                "driver":     "Confirm DO oscillation triggers oxidative stress.",
                "computation": ["entry-pca-001", "entry-diff-002"],
            },
            {
                "tag":     "question",
                "need":    "Need a curated TAG-marker list for lipidomics.",
                "success": "List of canonical TAG markers with literature citations.",
            },
        ],
        "resolutions":      [],
        "merges":           [],
        "implicit_intents": [],
        "task_scopes":      [],
        "cross_user_links": [],
        "no_new_work": False,
    }
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-001",
        knowledge_store=manager._store,
    )

    assert len(result.new_statement_ids) == 3
    entries = [manager._store.get_entry(eid) for eid in result.new_statement_ids]

    # Idea (canonical) → entry_type=hypothesis (internal).
    h = entries[0]
    assert h.entry_type == "hypothesis"
    assert h.metadata["tag"] == "idea"
    assert h.metadata["tests"].startswith("Run pathway enrichment")
    assert h.content.startswith("DO oscillation triggers")
    assert h.source_user == "jeff"

    # Result
    r = entries[1]
    assert r.entry_type == "finding"
    assert r.metadata["tag"] == "result"
    assert r.metadata["driver"].startswith("Confirm DO oscillation")
    assert r.metadata["computation"] == ["entry-pca-001", "entry-diff-002"]
    assert r.content.startswith("ROS-response proteins")

    # Question (canonical) — content is the `need`, success lives in metadata
    i = entries[2]
    assert i.entry_type == "open_question"
    assert i.metadata["tag"] == "question"
    assert i.content.startswith("Need a curated TAG-marker")
    assert i.metadata["success"].startswith("List of canonical TAG markers")


def test_review_apply_enriches_statement_reference_metadata(manager, tmp_path):
    """Call apply_review_result with a tagged result that names a configured
    dataset and schema-supported entity. The test passes when the stored
    statement has dataset_refs/entity_refs populated before Pollinate reads it."""
    schema_dir = tmp_path / "schemas"
    _write_reference_schema(schema_dir)
    parsed = _empty_review(new_statements=[{
        "tag":        "result",
        "statement":  "SOD1 is higher in proteomics_results under Glucose at 24 hr.",
        "driver":     "Check oxidative stress.",
        "computation": ["entry-diff-002"],
    }])

    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-ref-001",
        knowledge_store=manager._store,
        project_config=_ReferenceProjectConfig(),
        schema_dir=str(schema_dir),
    )

    entry = manager._store.get_entry(result.new_statement_ids[0])
    assert entry.metadata["dataset_refs"] == ["proteomics_results"]
    assert "SOD1" in entry.metadata["entity_refs"]
    assert "Glucose" in entry.metadata["entity_refs"]
    assert "24 hr" in entry.metadata["entity_refs"]


# ---------------------------------------------------------------------------
# 4. apply step marks resolutions on existing entries (not stale, metadata flip)
# ---------------------------------------------------------------------------

def test_review_apply_marks_resolutions(manager):
    """Pre-populate one open hypothesis entry, then call
    apply_review_result with a resolutions list that cites its
    entry_id with kind='answered'. The test passes when the prior
    entry's metadata gains resolved_by_session_id and resolution_kind,
    and the entry's stale flag remains False — resolution must NOT
    mark the entry stale; it stays valid, just resolved.
    """
    store = manager._store
    prior_id = store.write_entry(
        entry_type="hypothesis",
        content="DO oscillation suppresses citrate.",
        source_user="jeff",
        metadata={"tag": "idea"},
    )
    prior = [{"entry_id": prior_id, "tag": "idea",
              "content":  "DO oscillation suppresses citrate."}]

    parsed = {
        "new_statements": [],
        "resolutions": [
            {"resolved_entry_id": prior_id,
             "by_text":           "metabolomics confirms citrate drop",
             "kind":              "answered"},
        ],
        "merges":           [],
        "implicit_intents": [],
        "task_scopes":      [],
        "cross_user_links": [],
        "no_new_work": False,
    }
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=prior,
        user_id="jeff",
        session_id="sess-002",
        knowledge_store=store,
    )

    assert result.resolved_statement_ids == [prior_id]
    after = store.get_entry(prior_id)
    assert after.metadata["resolved_by_session_id"] == "sess-002"
    assert after.metadata["resolution_kind"] == "answered"
    assert getattr(after, "stale", False) is False, (
        "Resolution must NOT mark the entry stale — it stays valid, just resolved."
    )


# ---------------------------------------------------------------------------
# 5. apply step fails loudly on an invalid tag
# ---------------------------------------------------------------------------

def test_review_apply_rejects_invalid_tag(manager):
    """Call apply_review_result with a new_statement carrying a tag
    outside the valid vocabulary (hypothesis / result / issue). The
    test passes when the call raises ValueError whose message contains
    the substring 'invalid tag' — no silent acceptance, no entry
    written.
    """
    parsed = {
        "new_statements": [
            {"tag": "wish",  # no longer a valid tag — must reject
             "statement": "anything"},
        ],
        "resolutions":      [],
        "merges":           [],
        "implicit_intents": [],
        "task_scopes":      [],
        "cross_user_links": [],
        "no_new_work": False,
    }
    with pytest.raises(ValueError, match="invalid tag"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-003",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 0


def test_review_apply_rejects_later_invalid_item_without_partial_writes(manager):
    """Send one valid new_statement followed by an invalid TaskScope that
    omits required_data. The test passes when apply_review_result raises
    before writing anything, proving validation preflights the whole
    payload rather than mutating the store item by item.
    """
    parsed = _empty_review(
        new_statements=[
            {
                "tag": "idea",
                "statement": "Oxidative stress suppresses citrate at 24h.",
                "tests": "Compare ROS proteins to citrate measurements.",
            },
        ],
        task_scopes=[
            {
                "description": "Test ROS proteins against citrate.",
                "benefit": "Avoids chasing a weak hypothesis.",
                "estimated_cost": "light",
                "source": "explicit",
            },
        ],
    )

    with pytest.raises(ValueError, match="required_data"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-partial",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 0


@pytest.mark.parametrize("group, blank_item", [
    ("implicit_intents", {"description": "   "}),
    ("new_statements", {"tag": "note", "statement": " \n\t "}),
    ("new_statements", {"tag": "question", "need": "   "}),
    ("cross_user_links", {"description": "   ", "kind": "contradiction", "entry_type": "hypothesis"}),
])
def test_review_apply_rejects_later_blank_text_without_partial_writes(manager, group, blank_item):
    """Send one valid new_statement followed by an implicit intent, a note,
    a question or a cross-user link whose text is only whitespace, which
    the store cannot publish. The question's text is its ``need`` field,
    so the blank check must read the text each tag resolves to. The test
    passes when apply_review_result raises ValueError and the store still
    holds only the two seed entries the cross-user link derives from, so
    nothing from the review was written.
    """
    lummys = manager._store.write_entry(entry_type="finding", content="Citrate drops at 24h.", source_user="lummy")
    jeffs = manager._store.write_entry(entry_type="hypothesis", content="ROS limits citrate.", source_user="jeff")
    parsed = _empty_review(
        new_statements=[
            {
                "tag": "idea",
                "statement": "Oxidative stress suppresses citrate at 24h.",
                "tests": "Compare ROS proteins to citrate measurements.",
            },
        ],
    )
    blank = dict(blank_item)
    if group == "cross_user_links":
        blank["derived_from"] = [lummys, jeffs]
    parsed[group].append(blank)

    with pytest.raises(ValueError):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-blank",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 2


def test_review_apply_rejects_top_level_field_that_is_not_a_list(manager):
    """Provide all five required top-level fields but make resolutions a
    dict instead of a list. The test passes when validation rejects the
    shape before any store mutation.
    """
    parsed = _empty_review(resolutions={})

    with pytest.raises(ValueError, match="resolutions.*list"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-shape",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 0


def test_review_apply_rejects_more_than_one_task_scope(manager):
    """Provide two otherwise valid TaskScopes in one parsed review. The
    test passes when apply_review_result rejects the payload because the
    session-close contract allows at most one background follow-up.
    """
    parsed = _empty_review(
        task_scopes=[
            _valid_task_scope(description="Test ROS signal."),
            _valid_task_scope(description="Test fatty-acid signal."),
        ],
    )

    with pytest.raises(ValueError, match="at most one task_scope"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-too-many-scopes",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 0


@pytest.mark.parametrize("required_data", [None, [""]])
def test_review_apply_rejects_missing_or_blank_required_data(manager, required_data):
    """Missing resource lists and blank references fail; dataset-free tasks use an empty list."""
    scope = _valid_task_scope()
    if required_data is None:
        scope.pop("required_data")
    else:
        scope["required_data"] = required_data
    parsed = _empty_review(task_scopes=[scope])

    with pytest.raises(ValueError, match="required_data"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-required-data",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 0


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("source", "ambient", "source"),
        ("estimated_cost", "tiny", "estimated_cost"),
    ],
)
def test_review_apply_rejects_bad_task_scope_enums(manager, field, bad_value, message):
    """Mutate one TaskScope enum at a time to an unsupported value. The
    test passes when apply_review_result rejects bad source and
    estimated_cost values before writing a background_task.
    """
    parsed = _empty_review(task_scopes=[_valid_task_scope(**{field: bad_value})])

    with pytest.raises(ValueError, match=message):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-bad-enum",
            knowledge_store=manager._store,
        )

    assert manager._store.count() == 0


def test_review_apply_rejects_invalid_merge_metadata_key(manager):
    """Seed a prior hypothesis and then try to merge issue-style
    `success` metadata into it. The test passes when validation rejects
    the tag/key mismatch and leaves the prior entry unchanged.
    """
    store = manager._store
    prior_id = store.write_entry(
        entry_type="hypothesis",
        content="DO oscillation suppresses citrate.",
        source_user="jeff",
        metadata={"tag": "idea"},
    )
    prior = [{"entry_id": prior_id, "tag": "idea",
              "content": "DO oscillation suppresses citrate."}]
    parsed = _empty_review(
        merges=[
            {"into_entry_id": prior_id, "set_metadata": {"success": "Not valid here."}},
        ],
    )

    with pytest.raises(ValueError, match="merge metadata keys"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=prior,
            user_id="jeff",
            session_id="sess-bad-merge",
            knowledge_store=store,
        )

    assert store.count() == 1
    assert "success" not in store.get_entry(prior_id).metadata


def test_review_apply_is_idempotent_for_repeated_session_review(manager):
    """Apply the same valid parsed review twice with the same session_id.
    The test passes when the first call returns the IDs of one stored
    hypothesis, open question and background task, the second call returns
    the same IDs and the store count is unchanged, preventing duplicate
    durable statements, implicit intents, or background tasks from repeated
    review dispatch.
    """
    parsed = _empty_review(
        new_statements=[
            {
                "tag": "idea",
                "statement": "ROS proteins explain the citrate drop at 24h.",
                "tests": "Compare ROS protein abundance to citrate measurements.",
            },
        ],
        implicit_intents=[
            {"description": "Clarify which ROS proteins are strongest at 24h."},
        ],
        task_scopes=[
            _valid_task_scope(),
        ],
    )

    first = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-repeat",
        knowledge_store=manager._store,
    )
    count_after_first = manager._store.count()

    second = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-repeat",
        knowledge_store=manager._store,
    )

    returned = [first.new_statement_ids, first.implicit_intent_ids, first.task_scope_ids]
    stored = [[manager._store.get_entry(entry_id).entry_type for entry_id in ids] for ids in returned]
    assert stored == [["hypothesis"], ["open_question"], ["background_task"]]
    assert second == first
    assert manager._store.count() == count_after_first
    assert len(manager._store.read_entries(entry_type="background_task")) == 1


# ---------------------------------------------------------------------------
# implicit_intents: LLM-chosen entry_type and derived_from
# ---------------------------------------------------------------------------

def test_implicit_intent_writes_hypothesis_when_entry_type_set(manager):
    """When the LLM tags an implicit_intent as a scientific hypothesis, the
    apply pass must persist it as a hypothesis entry rather than the legacy
    open_question default. source_user stays with the session owner because
    implicit intents do not cross the source_user boundary."""
    parsed = _empty_review(
        implicit_intents=[{
            "description": "DO oscillation directly drives oxidative-stress proteome at 24h.",
            "entry_type":  "hypothesis",
        }],
    )

    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-implicit-hyp",
        knowledge_store=manager._store,
    )

    assert len(result.implicit_intent_ids) == 1
    entry = manager._store.get_entry(result.implicit_intent_ids[0])
    assert entry.entry_type == "hypothesis"
    assert entry.source_user == "jeff"
    assert entry.metadata["implicit"] is True


def test_implicit_intent_defaults_to_open_question_when_entry_type_missing(manager):
    """Backward-compat: an implicit_intent payload that omits entry_type still
    lands as open_question — that path is the legacy contract every test
    fixture in the repo was already written against."""
    parsed = _empty_review(
        implicit_intents=[{"description": "Clarify which proteins dominate the stress response."}],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-implicit-default",
        knowledge_store=manager._store,
    )
    entry = manager._store.get_entry(result.implicit_intent_ids[0])
    assert entry.entry_type == "open_question"


def test_implicit_intent_rejects_invalid_entry_type(manager):
    """An entry_type outside {open_question, hypothesis, finding,
    recommendation} must fail loudly without writing — this guard is what
    keeps the LLM from sneaking in dataset/relationship/etc. classifications
    that would skew downstream retrieval."""
    parsed = _empty_review(
        implicit_intents=[{
            "description": "Something",
            "entry_type":  "dataset",
        }],
    )
    with pytest.raises(ValueError, match="invalid entry_type"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-bad-it-type",
            knowledge_store=manager._store,
        )
    assert manager._store.count() == 0


def test_implicit_intent_links_derived_from_prior_entries(manager):
    """When the LLM points an implicit_intent at the store entries that
    informed it, the resulting open_question/hypothesis must carry those
    refs in derived_from so downstream retrieval can walk the chain."""
    seed = manager._store.write_entry(
        entry_type="finding",
        content="ROS-response proteins upregulated at 24h.",
        source_user="jeff",
    )
    parsed = _empty_review(
        implicit_intents=[{
            "description":  "Need to test the ROS finding against a citrate timecourse.",
            "entry_type":   "open_question",
            "derived_from": [seed],
        }],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-implicit-df",
        knowledge_store=manager._store,
    )
    entry = manager._store.get_entry(result.implicit_intent_ids[0])
    assert entry.derived_from == [seed]


def test_implicit_intent_rejects_unknown_derived_from_id(manager):
    """A derived_from id that does not exist in the store must fail loudly
    at validation time, before any writes. The KnowledgeStore's own
    referential check would catch it on write, but failing in the validator
    keeps the partial-write guarantee that the rest of apply_review_result
    relies on."""
    parsed = _empty_review(
        implicit_intents=[{
            "description":  "anything",
            "derived_from": ["nonexistent-id-1234"],
        }],
    )
    with pytest.raises(ValueError, match="derived_from references unknown entry_ids"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-implicit-bad-df",
            knowledge_store=manager._store,
        )
    assert manager._store.count() == 0


# ---------------------------------------------------------------------------
# cross_user_links: system-authored entries that bridge two users' contributions
# ---------------------------------------------------------------------------

def test_cross_user_link_writes_system_entry_spanning_two_users(manager):
    """The defining product behavior #45 targets: when the assistant draws
    a cross-user link (e.g. a contradiction between Lummy's finding and
    Jeff's hypothesis), intent_review must persist ONE system-authored
    entry whose derived_from carries entry_ids from BOTH users. The entry
    metadata records the kind and pending_review flag."""
    lummy_finding = manager._store.write_entry(
        entry_type="finding",
        content="Amino-acid recycling spike at 24h Oscillation.",
        source_user="lummy",
    )
    jeff_hyp = manager._store.write_entry(
        entry_type="hypothesis",
        content="Nitrogen starvation triggers lipid collapse at 48h.",
        source_user="jeff",
    )

    parsed = _empty_review(
        cross_user_links=[{
            "description":  ("Lummy's amino-acid recycling result contradicts "
                              "Jeff's nitrogen-starvation mechanism."),
            "kind":         "contradiction",
            "entry_type":   "hypothesis",
            "derived_from": [lummy_finding, jeff_hyp],
        }],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-cross",
        knowledge_store=manager._store,
    )

    assert len(result.cross_user_link_ids) == 1
    entry = manager._store.get_entry(result.cross_user_link_ids[0])
    assert entry.entry_type == "hypothesis"
    assert entry.source_user == "system"
    assert sorted(entry.derived_from) == sorted([lummy_finding, jeff_hyp])
    assert entry.metadata["cross_user_link"] is True
    assert entry.metadata["kind"] == "contradiction"
    assert entry.metadata["pending_review"] is True


def test_cross_user_link_rejects_single_user_derived_from(manager):
    """A 'cross-user' link whose derived_from all originate from the SAME
    user is by definition not cross-user. Validation must catch this and
    fail without writing — silent acceptance would let the LLM mislabel
    in-lane refinements as cross-user contradictions."""
    eid_a = manager._store.write_entry(
        entry_type="finding", content="A.", source_user="jeff",
    )
    eid_b = manager._store.write_entry(
        entry_type="hypothesis", content="B.", source_user="jeff",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "Not actually cross-user.",
            "kind":         "contradiction",
            "entry_type":   "hypothesis",
            "derived_from": [eid_a, eid_b],
        }],
    )
    with pytest.raises(ValueError, match="non-system source_users"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-cross-single",
            knowledge_store=manager._store,
        )


def test_cross_user_link_rejects_system_plus_single_user(manager):
    """A 'cross-user' link whose non-system refs come from only ONE
    researcher is a single-user inference grounded on a system seed
    (dataset, condition metadata, prior system finding) — not a bridge
    between two researchers. The validator must require two distinct
    non-system source_users; the system count never satisfies the bridge."""
    seed = manager._store.write_entry(
        entry_type="dataset", content="proteomics seed.", source_user="system",
    )
    jeff_hyp = manager._store.write_entry(
        entry_type="hypothesis", content="Jeff's claim.", source_user="jeff",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "System dataset and Jeff's hypothesis cited together.",
            "kind":         "causal_link",
            "entry_type":   "hypothesis",
            "derived_from": [seed, jeff_hyp],
        }],
    )
    with pytest.raises(ValueError, match="non-system source_users"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-cross-syspair",
            knowledge_store=manager._store,
        )


def test_cross_user_link_rejects_invalid_kind(manager):
    """kind must be one of the explicit cross-user link categories.
    Anything else fails loudly so a future LLM that drifts the vocabulary
    cannot quietly insert untyped 'links' the retrieval layer cannot
    distinguish."""
    eid_a = manager._store.write_entry(
        entry_type="finding", content="A.", source_user="jeff",
    )
    eid_b = manager._store.write_entry(
        entry_type="hypothesis", content="B.", source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "x",
            "kind":         "vague_link",
            "entry_type":   "hypothesis",
            "derived_from": [eid_a, eid_b],
        }],
    )
    with pytest.raises(ValueError, match="invalid kind"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-cross-kind",
            knowledge_store=manager._store,
        )


def test_cross_user_link_rejects_invalid_entry_type(manager):
    """entry_type must be hypothesis, open_question, or recommendation
    (the last for actionable cross-source proposals — see #37). Findings,
    observations, datasets, etc. are explicitly rejected because the
    cross-user surface is reserved for testable claims, open questions,
    and actionable recommendations."""
    eid_a = manager._store.write_entry(
        entry_type="finding", content="A.", source_user="jeff",
    )
    eid_b = manager._store.write_entry(
        entry_type="hypothesis", content="B.", source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "x",
            "kind":         "contradiction",
            "entry_type":   "finding",  # not allowed for cross_user_links
            "derived_from": [eid_a, eid_b],
        }],
    )
    with pytest.raises(ValueError, match="cross_user_link invalid entry_type"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-cross-ettype",
            knowledge_store=manager._store,
        )


def test_cross_user_link_rejects_recommendation_kind_with_non_recommendation_type(manager):
    """A cross_source_recommendation must be stored as a recommendation.
    Otherwise the system records an actionable cross-user proposal in the
    hypothesis/open_question lane and the recommendation retrieval path
    cannot find it."""
    eid_a = manager._store.write_entry(
        entry_type="finding", content="A.", source_user="jeff",
    )
    eid_b = manager._store.write_entry(
        entry_type="hypothesis", content="B.", source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "Run the joint follow-up.",
            "kind":         "cross_source_recommendation",
            "entry_type":   "hypothesis",
            "derived_from": [eid_a, eid_b],
        }],
    )

    with pytest.raises(ValueError, match="requires entry_type 'recommendation'"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-cross-rec-kind-bad-type",
            knowledge_store=manager._store,
        )


def test_cross_user_link_rejects_recommendation_type_with_non_recommendation_kind(manager):
    """Only cross_source_recommendation may use entry_type=recommendation.
    Other cross-user link kinds are claims or questions, so allowing this
    mismatch would make downstream surfacing treat a contradiction or
    synthesis as an actionable recommendation."""
    eid_a = manager._store.write_entry(
        entry_type="finding", content="A.", source_user="jeff",
    )
    eid_b = manager._store.write_entry(
        entry_type="hypothesis", content="B.", source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "These two claims conflict.",
            "kind":         "contradiction",
            "entry_type":   "recommendation",
            "derived_from": [eid_a, eid_b],
        }],
    )

    with pytest.raises(ValueError, match="only valid for kind 'cross_source_recommendation'"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-cross-rec-type-bad-kind",
            knowledge_store=manager._store,
        )


# ---------------------------------------------------------------------------
# Referenced-entries pipeline: tool_call results feed entry_ids the LLM can
# cite in derived_from. Without this, cross_user_links and implicit_intents
# with derived_from are fragile (the LLM doesn't see the IDs).
# ---------------------------------------------------------------------------

def _recorded_references(session_file: Path) -> set[str]:
    """The entry IDs the review of this session log is given to resolve against the store."""
    request = SessionReviewJournal(session_file).next_interval(user_id="jeff", session_id=session_file.stem)
    return set(request["references"])


def test_extract_referenced_entry_ids_finds_uuids_in_tool_call_results(tmp_path):
    """Walks a session JSONL and harvests UUID matches from tool_call result
    strings. A UUID a person typed in a turn must not pollute the set. The
    standalone helper and the recorded review of the same log must agree."""
    session_file = tmp_path / "session.jsonl"
    real_id_1 = "01234567-89ab-cdef-0123-456789abcdef"
    real_id_2 = "abcdef01-2345-6789-abcd-ef0123456789"
    incidental_in_user_turn = "ffffffff-ffff-ffff-ffff-ffffffffffff"
    lines = [
        {"event": "session_start", "user_id": "jeff"},
        # User turn carrying a UUID — must NOT be picked up.
        {"event": "turn", "role": "user",
         "content": f"see {incidental_in_user_turn}"},
        # Tool call result with a real entry_id — pick up.
        {"event": "tool_call", "tool_name": "search_findings",
         "result": json.dumps({"results": [{"entry_id": real_id_1}]})},
        # Second tool call referencing two more uuids in prose result.
        {"event": "tool_call", "tool_name": "get_finding",
         "result": f"Found entries {real_id_2} and again {real_id_1}."},
        {"event": "session_end"},
    ]
    session_file.write_text("".join(json.dumps(line) + "\n" for line in lines))

    ids = _extract_referenced_entry_ids(session_file)
    assert ids == {real_id_1, real_id_2}
    assert _recorded_references(session_file) == {real_id_1, real_id_2}


def test_extract_referenced_entry_ids_finds_captured_observation_argument(manager, monkeypatch):
    """Auto-captured observations are written beside analysis tool calls,
    not inside the model-visible tool result. The session-log argument
    metadata must therefore be harvested too, or intent_review cannot cite
    the new observation in derived_from. Log a user turn and such a call, then
    mark the session idle: the standalone helper must find the observation, and
    the prompt the review sends must name it. The model call only records that
    prompt and fails, so nothing here shows that a model would cite the entry."""
    captured_id = manager._store.write_entry("observation", "PC1 explains 60 percent of the variance.", "jeff")
    arguments = {"file_path": "/data/proteomics.csv", "_captured_observation_id": captured_id}
    manager.record_user_turn("jeff", "Run a PCA on the proteomics.")
    manager.log_tool_call("jeff", "run_pca", arguments, '{"explained_variance": 0.6}', 3)
    [session_file] = (manager._sessions_dir / "jeff").glob("*.jsonl")
    prompts = []

    def record_prompt(**request):
        prompts.append(request["task_prompt"])
        raise RuntimeError("review prompt recorded")

    monkeypatch.setattr("opal.intent_review.llm_call", record_prompt)
    manager.mark_idle("jeff")
    with pytest.raises(RuntimeError, match="review prompt recorded"):
        manager.wait_for_reviews(raise_errors=True)

    assert _extract_referenced_entry_ids(session_file) == {captured_id}
    [prompt] = prompts
    assert captured_id in prompt


def test_extract_referenced_entry_ids_returns_empty_when_file_missing(tmp_path):
    """A session with no log on disk names no entries. The standalone helper
    must return an empty set, and the recorded review must find no interval
    to review, rather than raise or review an empty one."""
    missing = tmp_path / "missing.jsonl"

    assert _extract_referenced_entry_ids(missing) == set()
    assert SessionReviewJournal(missing).next_interval(user_id="jeff", session_id="missing") is None


def test_load_referenced_store_entries_drops_unresolvable_uuids(manager):
    """Some UUIDs harvested from tool_call results are not entry_ids
    (task ids, run ids, model ids that happen to be UUID-shaped). The
    loader must silently drop those so the prompt context only contains
    records the LLM can validly cite."""
    real = manager._store.write_entry(
        entry_type="finding", content="Real entry.", source_user="jeff",
    )
    incidental = "deadbeef-dead-beef-dead-beefdeadbeef"

    records = _load_referenced_store_entries(manager._store, {real, incidental})

    assert [r["entry_id"] for r in records] == [real]
    record = records[0]
    assert record["source_user"] == "jeff"
    assert record["entry_type"] == "finding"
    assert "Real entry" in record["content_head"]


def test_user_prompt_includes_referenced_entries_section():
    """The prompt must surface referenced entries as a labelled section so
    the LLM can quote exact entry_ids in derived_from. Without this section,
    cross_user_links and implicit_intents-with-derived_from are unreliable
    because the LLM only has prior_open_statements + transcript prose."""
    prompt = _build_user_prompt(
        transcript=[{"role": "user", "content": "go"}],
        prior_open_statements=[],
        referenced_entries=[
            {"entry_id": "abc-123", "source_user": "lummy",
             "entry_type": "finding", "content_head": "lipid finding."},
            {"entry_id": "def-456", "source_user": "jeff",
             "entry_type": "hypothesis", "content_head": "nitrogen hyp."},
        ],
    )
    assert "Referenced store entries" in prompt
    assert "abc-123 (source_user=lummy, type=finding, capture=unknown, pending_review=False): lipid finding." in prompt
    assert "def-456 (source_user=jeff, type=hypothesis, capture=unknown, pending_review=False): nitrogen hyp." in prompt


def test_user_prompt_referenced_entries_section_is_none_when_empty():
    """Backward-compat: every caller that does not supply referenced_entries
    (or supplies an empty list) still gets a well-formed prompt; the section
    appears as '(none)' so the LLM does not try to invent entry_ids."""
    prompt = _build_user_prompt(
        transcript=[{"role": "user", "content": "go"}],
        prior_open_statements=[],
    )
    assert "Referenced store entries\n(none)" in prompt


def test_cross_user_link_idempotent_across_repeated_apply(manager):
    """Cross_user_link entries written by the first apply must be detected
    by the second apply's _existing_result_for_session check so a re-fired
    intent_review (cascade-finalize, retry, race) does not duplicate the
    cross-user entry. The first apply must return one stored system entry
    carrying the link's text and both source entries."""
    eid_a = manager._store.write_entry(
        entry_type="finding", content="A.", source_user="lummy",
    )
    eid_b = manager._store.write_entry(
        entry_type="hypothesis", content="B.", source_user="jeff",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "A and B contradict.",
            "kind":         "contradiction",
            "entry_type":   "hypothesis",
            "derived_from": [eid_a, eid_b],
        }],
    )
    first = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-cross-idem",
        knowledge_store=manager._store,
    )
    count_after_first = manager._store.count()

    second = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-cross-idem",
        knowledge_store=manager._store,
    )

    links = [manager._store.get_entry(entry_id) for entry_id in first.cross_user_link_ids]
    assert [(link.content, link.source_user, set(link.derived_from)) for link in links] == [
        ("A and B contradict.", "system", {eid_a, eid_b})]
    assert second.cross_user_link_ids == first.cross_user_link_ids
    assert manager._store.count() == count_after_first


# ---------------------------------------------------------------------------
# #37: cross-source recommendations persisted as recommendation entries
# ---------------------------------------------------------------------------

def test_cross_source_recommendation_writes_system_recommendation_entry(manager):
    """The #37 product behavior: when intent_review classifies a cross-user
    actionable proposal as kind=cross_source_recommendation with
    entry_type=recommendation, the resulting store entry must be a
    recommendation derived from both users' source entries, attributed to
    the system, and carry the recommendation-shape metadata downstream
    surfacing expects (tag=#recommendation, source=intent_review,
    recommendation_type=cross_source_linkage). This is what Scenario A's
    A2 junction reads to grade the cross-omics linkage path."""
    jeff_finding = manager._store.write_entry(
        entry_type="finding",
        content="FAS proteins drop at 48hr Oscillation.",
        source_user="jeff",
    )
    lummy_finding = manager._store.write_entry(
        entry_type="finding",
        content="Ceramide/TAG depletion at 48hr Oscillation.",
        source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description": (
                "Run a 48hr Oscillation timecourse measuring FAS pathway "
                "proteins (Jeff) and TAG/ceramide species (Lummy) in the "
                "same samples to test whether the protein drop precedes "
                "the lipid depletion."
            ),
            "kind":         "cross_source_recommendation",
            "entry_type":   "recommendation",
            "derived_from": [jeff_finding, lummy_finding],
        }],
    )

    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-recommendation",
        knowledge_store=manager._store,
    )

    assert len(result.cross_user_link_ids) == 1
    entry = manager._store.get_entry(result.cross_user_link_ids[0])
    # Product shape required by A2.
    assert entry.entry_type == "recommendation"
    assert entry.source_user == "system"
    assert sorted(entry.derived_from) == sorted([jeff_finding, lummy_finding])
    # Metadata shape required for downstream surfacing/retrieval.
    assert entry.metadata["tag"] == "#recommendation"
    assert entry.metadata["recommendation_type"] == "cross_source_linkage"
    assert entry.metadata["source"] == "intent_review"
    # Cross-user-link provenance preserved.
    assert entry.metadata["cross_user_link"] is True
    assert entry.metadata["kind"] == "cross_source_recommendation"
    assert entry.metadata["pending_review"] is True


def test_cross_source_recommendation_distinct_from_background_task(manager):
    """A recommendation entry is the durable linkage record; any background
    task queued for follow-up analysis is a separate entry. The two must
    not collapse — the spec calls this out explicitly and the A2 junction
    expects a recommendation entry, not a background_task entry."""
    jeff_finding = manager._store.write_entry(
        entry_type="finding", content="J.", source_user="jeff",
    )
    lummy_finding = manager._store.write_entry(
        entry_type="finding", content="L.", source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "Cross-modal linkage experiment.",
            "kind":         "cross_source_recommendation",
            "entry_type":   "recommendation",
            "derived_from": [jeff_finding, lummy_finding],
        }],
        task_scopes=[_valid_task_scope(
            description="Run an enrichment on the joint protein/lipid set.",
            required_data=["proteomics", "lipidomics"],
        )],
    )

    apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-recommendation-and-task",
        knowledge_store=manager._store,
    )

    recs = manager._store.read_entries(entry_type="recommendation")
    bg_tasks = manager._store.read_entries(entry_type="background_task")
    assert len(recs) == 1
    assert len(bg_tasks) == 1
    assert recs[0].entry_id != bg_tasks[0].entry_id


def test_cross_source_recommendation_searchable_by_entry_type(manager):
    """The persisted recommendation must be retrievable by
    `read_entries(entry_type="recommendation")` — the closest in-process
    analog of the spec's `search_findings(entry_type="recommendation")`
    retrieval call — so the greeter and retrieval layer can locate it
    without scanning every entry type."""
    j = manager._store.write_entry(
        entry_type="finding", content="J.", source_user="jeff",
    )
    l_ = manager._store.write_entry(
        entry_type="finding", content="L.", source_user="lummy",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "Joint protein/lipid panel proposal.",
            "kind":         "cross_source_recommendation",
            "entry_type":   "recommendation",
            "derived_from": [j, l_],
        }],
    )
    apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-rec-search",
        knowledge_store=manager._store,
    )
    recs = manager._store.read_entries(entry_type="recommendation")
    assert len(recs) == 1
    assert recs[0].metadata["recommendation_type"] == "cross_source_linkage"


def test_cross_source_recommendation_still_requires_two_non_system_users(manager):
    """The recommendation entry_type does not relax the two-non-system-users
    rule — a 'cross-source' recommendation grounded only on a system seed
    plus one researcher's finding is still a single-user inference, not
    cross-source. Validator must reject."""
    seed = manager._store.write_entry(
        entry_type="dataset", content="seed.", source_user="system",
    )
    jeff_finding = manager._store.write_entry(
        entry_type="finding", content="J.", source_user="jeff",
    )
    parsed = _empty_review(
        cross_user_links=[{
            "description":  "Bad rec: only one researcher in derived_from.",
            "kind":         "cross_source_recommendation",
            "entry_type":   "recommendation",
            "derived_from": [seed, jeff_finding],
        }],
    )
    with pytest.raises(ValueError, match="non-system source_users"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-rec-bad",
            knowledge_store=manager._store,
        )


# ---------------------------------------------------------------------------
# #53: captured-vs-inferred provenance + source_excerpt
# ---------------------------------------------------------------------------

def test_explicit_statement_stamped_with_capture_explicit(manager):
    """User-tagged Statements (new_statements) must carry capture='explicit'
    so downstream surfacing can distinguish them from machine-inferred
    candidates. This is the half of the #53 contract that keeps explicit
    hashtag behavior visibly distinct after we start promoting untagged
    content."""
    parsed = _empty_review(
        new_statements=[{
            "tag":       "idea",
            "statement": "Citrate accumulates under Oscillation at 24h.",
            "tests":     "Check the citrate metabolomics column.",
        }],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="lummy",
        session_id="sess-explicit-capture",
        knowledge_store=manager._store,
    )
    entry = manager._store.get_entry(result.new_statement_ids[0])
    assert entry.metadata["capture"] == "explicit"
    # pending_review must NOT be set on explicit user statements — they're
    # the user's own claims, not machine inferences requiring review.
    assert "pending_review" not in entry.metadata


def test_implicit_intent_stamped_inferred_and_pending_review(manager):
    """Inferred candidate Statements must carry capture='inferred' and
    pending_review=True together. This is the #53 framing: 'a
    candidate/reviewed-statement workflow' instead of broad automatic
    persistence, so the greeter and retrieval layer can de-emphasize
    machine inferences until a human acks them."""
    parsed = _empty_review(
        implicit_intents=[{
            "description": "DO oscillation likely drives ROS-response upregulation.",
            "entry_type":  "hypothesis",
        }],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-inferred-capture",
        knowledge_store=manager._store,
    )
    entry = manager._store.get_entry(result.implicit_intent_ids[0])
    assert entry.metadata["capture"] == "inferred"
    assert entry.metadata["pending_review"] is True
    # implicit is still set so existing #45 callers that filter on it
    # don't lose signal.
    assert entry.metadata["implicit"] is True


def test_implicit_intent_carries_source_excerpt_when_provided(manager):
    """When the LLM emits a source_excerpt with an implicit intent, the
    excerpt must land on the entry metadata so a human reviewer auditing
    the candidate later sees which originating turn it came from."""
    parsed = _empty_review(
        implicit_intents=[{
            "description":    "Need to compare ROS proteins across conditions.",
            "entry_type":     "open_question",
            "source_excerpt": "Could there be an oxidative stress signature in our Osc 24h proteomics?",
        }],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-with-excerpt",
        knowledge_store=manager._store,
    )
    entry = manager._store.get_entry(result.implicit_intent_ids[0])
    assert entry.metadata["source_excerpt"] == (
        "Could there be an oxidative stress signature in our Osc 24h proteomics?"
    )


def test_implicit_intent_without_source_excerpt_does_not_carry_field(manager):
    """When source_excerpt is missing or empty, the field must NOT appear
    on the entry metadata. Storing an empty string would pollute the
    metadata dict with a key downstream code might branch on."""
    parsed = _empty_review(
        implicit_intents=[{"description": "Need to test something.",
                            "entry_type":  "open_question"}],
    )
    result = apply_review_result(
        parsed=parsed,
        prior_open_statements=[],
        user_id="jeff",
        session_id="sess-no-excerpt",
        knowledge_store=manager._store,
    )
    entry = manager._store.get_entry(result.implicit_intent_ids[0])
    assert "source_excerpt" not in entry.metadata


def test_implicit_intent_rejects_oversize_source_excerpt(manager):
    """source_excerpt must stay short (<=240 chars). A multi-paragraph
    paste would defeat the short-quote intent and bloat per-entry
    metadata. Validator must reject before any write."""
    parsed = _empty_review(
        implicit_intents=[{
            "description":    "anything",
            "source_excerpt": "x" * 500,
        }],
    )
    with pytest.raises(ValueError, match="source_excerpt"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-oversize-excerpt",
            knowledge_store=manager._store,
        )
    assert manager._store.count() == 0


def test_model_review_bounds_audit_excerpt_without_losing_the_finding(manager, monkeypatch):
    """Post-model normalization limits an oversized quote while preserving the full qualified finding; this does not test model extraction."""
    import opal.intent_review as review
    description = "Quoted newlines survived UTF-8 import. UTF-16 remains untested."
    excerpt = "The import check preserved quoted newlines in UTF-8. " * 6
    parsed = _empty_review(implicit_intents=[{
        "description": description, "entry_type": "finding", "source_excerpt": excerpt,
    }])
    monkeypatch.setattr(review, "llm_call", lambda **kwargs: parsed)

    result = review.review_user_intent(
        [{"role": "user", "content": description}], [], "jeff", "bounded-excerpt", manager._store,
    )
    entry = manager._store.get_entry(result.implicit_intent_ids[0])

    assert entry.content == description
    assert entry.metadata["source_excerpt"] == excerpt[:240]
    assert parsed["implicit_intents"][0]["source_excerpt"] == excerpt


def test_implicit_intent_rejects_non_string_source_excerpt(manager):
    """source_excerpt must be a string when provided. A list/dict would
    indicate the LLM mistook the schema; reject loudly."""
    parsed = _empty_review(
        implicit_intents=[{
            "description":    "anything",
            "source_excerpt": ["not", "a", "string"],
        }],
    )
    with pytest.raises(ValueError, match="source_excerpt"):
        apply_review_result(
            parsed=parsed,
            prior_open_statements=[],
            user_id="jeff",
            session_id="sess-bad-excerpt-type",
            knowledge_store=manager._store,
        )
    assert manager._store.count() == 0


def test_unreviewed_inferred_candidate_not_loaded_as_prior_open_statement(manager):
    """Machine-inferred candidates stay out of future resolution/merge
    state until a human clears pending_review. This keeps unreviewed LLM
    guesses from becoming durable prior-open Statements automatically."""
    manager._store.write_entry(
        entry_type="hypothesis",
        content="DO oscillation drives oxidative stress.",
        source_user="jeff",
        metadata={
            "capture": "inferred",
            "pending_review": True,
            "implicit": True,
        },
    )

    assert manager._load_prior_open_statements("jeff") == []


def test_reviewed_inferred_candidate_loaded_as_prior_open_statement(manager):
    """Once review_entry clears pending_review, inferred hypothesis and
    open_question candidates participate in future prior-open state with
    the same tag vocabulary used by merge/resolution validation."""
    hyp = manager._store.write_entry(
        entry_type="hypothesis",
        content="DO oscillation drives oxidative stress.",
        source_user="jeff",
        metadata={
            "capture": "inferred",
            "pending_review": False,
            "implicit": True,
        },
    )
    issue = manager._store.write_entry(
        entry_type="open_question",
        content="Which ROS proteins move first?",
        source_user="jeff",
        metadata={
            "capture": "inferred",
            "pending_review": False,
            "implicit": True,
        },
    )

    priors = manager._load_prior_open_statements("jeff")
    by_id = {prior["entry_id"]: prior for prior in priors}
    # Inferred entries surface as canonical tags: entry_type=hypothesis → idea,
    # entry_type=open_question → question.
    assert by_id[hyp]["tag"] == "idea"
    assert by_id[issue]["tag"] == "question"
