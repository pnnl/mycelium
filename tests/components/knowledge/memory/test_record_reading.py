"""Test contract: a record is read as it now stands. A hypothesis or open question its
author reworded is read in its new wording, and the links by which later evidence
challenges or refines a record are found for any viewer who may see them.

How: first call the two knowledge-store functions that read a merge's rewording
from a record's type and metadata, for revised, unrevised and malformed metadata.
Then, for each reader that hands such a record to a model, revise a record with a
real merge through apply_review_result and check what that reader produces; a
record with no revision and no plan is checked to render as a single plain line.
Last, write relationship records to a real store and check which links the
scientific model's qualification index returns to each viewer, how get_context,
get_finding and store_get present them as qualified_by, and which rows the
starting lists and the session review flag as qualified. Two tests append a
migrated record straight to the JSONL, because the store refuses on write the
hidden ancestry those tests need.
Out of scope: how a model uses the new wording or the links once it is shown them.
"""

import json
import uuid

import pytest

from opal.knowledge.context_retrieval import get_context
from opal.core_utils import _context_attribution_from_result
from opal.intent_review import _build_user_prompt, apply_review_result
from opal.knowledge.knowledge_store import KnowledgeStore, current_plan, revised_text
from opal.knowledge.mycelium_model import build_model_view, qualification_index, render_reconciliation_prompt
from opal.knowledge.mycelium_model_runtime import _full_record
from opal.knowledge.network_context import discover, read_context_entries
from opal.networking.pollinate_batch import build_evidence_batch
from opal.networking.pollinate_delivery_work import _DeliveryThread
from opal.networking.pollinate_delivery import _thread_payload, build_recipient_contexts
from opal.knowledge.project_memory import build_project_memory_view
from opal.session_integration import SessionManager, _load_referenced_store_entries
from opal.knowledge.thread_memory import candidate_thread_states
from opal.tool_executors import build_tool_executors
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import publish_thread, thread_version_id

pytestmark = pytest.mark.gate


def test_hypothesis_revision_reads_statement_and_tests():
    """A hypothesis whose merge set `statement` and `tests` returns that statement as its wording and those tests as its plan."""
    metadata = {"statement": "Complex I is absent from the genome.", "tests": "Scan the assembly for nuo genes."}

    assert revised_text("hypothesis", metadata) == "Complex I is absent from the genome."
    assert current_plan("hypothesis", metadata) == "Scan the assembly for nuo genes."


def test_question_revision_reads_need_and_success():
    """An open question whose merge set `need` and `success` returns that need as its wording and that criterion as its plan."""
    metadata = {"need": "Which oxygen level lowers FDH?", "success": "FDH transcript differs by twofold."}

    assert revised_text("open_question", metadata) == "Which oxygen level lowers FDH?"
    assert current_plan("open_question", metadata) == "FDH transcript differs by twofold."


@pytest.mark.parametrize("entry_type, wording_key, wording", [
    ("hypothesis", "statement", "Complex I is absent from the genome."),
    ("open_question", "need", "Which oxygen level lowers FDH?"),
])
def test_revision_without_a_plan_has_wording_and_no_plan(entry_type, wording_key, wording):
    """A merge that reworded the record but set no plan, for a hypothesis and for an open question, returns the wording and an empty plan."""
    metadata = {wording_key: wording}

    assert revised_text(entry_type, metadata) == wording
    assert current_plan(entry_type, metadata) == ""


@pytest.mark.parametrize("entry_type, plan_key", [("hypothesis", "tests"), ("open_question", "success")])
def test_plan_without_a_rewording_has_plan_and_no_wording(entry_type, plan_key):
    """A record whose metadata holds a plan but no new wording, whether the plan was set at creation or by a merge, returns that plan and an empty wording, for a hypothesis and for an open question."""
    metadata = {plan_key: "Measure it twice."}

    assert revised_text(entry_type, metadata) == ""
    assert current_plan(entry_type, metadata) == "Measure it twice."


def test_finding_with_revision_keys_is_not_revised():
    """A finding is never reworded by a merge, so a `statement` or `tests` key in its metadata returns empty wording and an empty plan."""
    metadata = {"statement": "Some unrelated statement.", "tests": "Some unrelated tests."}

    assert revised_text("finding", metadata) == ""
    assert current_plan("finding", metadata) == ""


def test_each_type_reads_only_its_own_keys():
    """A hypothesis carrying an open question's `need` and `success`, or an open question carrying a hypothesis's `statement` and `tests`, returns empty wording and an empty plan, because each type reads only its own two keys."""
    question_keys = {"need": "Which oxygen level lowers FDH?", "success": "A twofold change."}
    hypothesis_keys = {"statement": "Complex I is absent.", "tests": "Scan for nuo genes."}

    assert revised_text("hypothesis", question_keys) == ""
    assert current_plan("hypothesis", question_keys) == ""
    assert revised_text("open_question", hypothesis_keys) == ""
    assert current_plan("open_question", hypothesis_keys) == ""


@pytest.mark.parametrize("value", ["", "   ", None, 7, ["a list"], {"a": "dict"}])
def test_empty_or_non_string_value_is_not_a_revision(value):
    """A wording or plan that is empty, whitespace, or not a string at all returns "" for both a hypothesis and an open question."""
    assert revised_text("hypothesis", {"statement": value, "tests": value}) == ""
    assert current_plan("hypothesis", {"statement": value, "tests": value}) == ""
    assert revised_text("open_question", {"need": value, "success": value}) == ""
    assert current_plan("open_question", {"need": value, "success": value}) == ""


@pytest.mark.parametrize("metadata", [None, {}])
def test_missing_metadata_is_not_a_revision(metadata):
    """A hypothesis or open question with no metadata, as None or as an empty dict, returns empty wording and an empty plan."""
    assert revised_text("hypothesis", metadata) == ""
    assert current_plan("hypothesis", metadata) == ""
    assert revised_text("open_question", metadata) == ""
    assert current_plan("open_question", metadata) == ""


# ---------------------------------------------------------------------------
# The next session review: prior open statements and referenced records
# ---------------------------------------------------------------------------

ORIGINAL_HYPOTHESIS = "Complex I is missing because no nuo KO term was found."
REVISED_HYPOTHESIS = "The KO-column search establishes neither absence nor presence of Complex I."
REVISED_TESTS = "Scan the genome assembly for nuoA-N with HMMs."
ORIGINAL_QUESTION = "Does oxygen matter for FDH?"
REVISED_QUESTION = "Which oxygen level lowers FDH transcript?"
REVISED_SUCCESS = "A twofold difference in FDH transcript between oxygen levels."
CREATION_SUCCESS = "FDH transcript measured at both oxygen levels."


@pytest.fixture
def manager(tmp_path):
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    return SessionManager(knowledge_store=store, tool_executors={}, tool_definitions=[],
                          sessions_dir=tmp_path / "sessions")


def _write_tagged(store, entry_type: str, tag: str, content: str, **metadata) -> str:
    return store.write_entry(entry_type=entry_type, content=content, source_user="jeff",
                             metadata={"tag": tag, "capture": "explicit", **metadata})


def _merge(store, entry_id: str, tag: str, content: str, set_metadata: dict) -> None:
    """Revise a prior open statement the way a session review does, through apply_review_result."""
    prior = [{"entry_id": entry_id, "tag": tag, "content": content}]
    parsed = {"new_statements": [], "resolutions": [], "implicit_intents": [], "task_scopes": [],
              "cross_user_links": [], "no_new_work": False, "merges": [{"into_entry_id": entry_id, "set_metadata": set_metadata}]}
    apply_review_result(parsed=parsed, prior_open_statements=prior, user_id="jeff",
                        session_id="sess-revise", knowledge_store=store)


def _review_prompt(manager) -> str:
    return _build_user_prompt(transcript=[{"role": "user", "content": "go"}],
                              prior_open_statements=manager._load_prior_open_statements("jeff"))


def test_revised_hypothesis_reaches_the_review_prompt_with_its_plan(manager):
    """A hypothesis whose merge set `statement` and `tests` is listed in the
    next review's prompt in its revised wording, with the new tests on a Plan
    line beneath it, and its original wording no longer appears anywhere."""
    store = manager._store
    entry_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, tests="")
    _merge(store, entry_id, "idea", ORIGINAL_HYPOTHESIS,
           {"statement": REVISED_HYPOTHESIS, "tests": REVISED_TESTS})

    prompt = _review_prompt(manager)

    assert f"- {entry_id} (idea): {REVISED_HYPOTHESIS}\n  Plan: {REVISED_TESTS}" in prompt
    assert ORIGINAL_HYPOTHESIS not in prompt


def test_revised_question_reaches_the_review_prompt_with_its_plan(manager):
    """An open question whose merge set `need` and `success` is listed in the
    next review's prompt in its revised wording, with the new success criterion
    on a Plan line beneath it, and its original wording no longer appears."""
    store = manager._store
    entry_id = _write_tagged(store, "open_question", "question", ORIGINAL_QUESTION, success="")
    _merge(store, entry_id, "question", ORIGINAL_QUESTION,
           {"need": REVISED_QUESTION, "success": REVISED_SUCCESS})

    prompt = _review_prompt(manager)

    assert f"- {entry_id} (question): {REVISED_QUESTION}\n  Plan: {REVISED_SUCCESS}" in prompt
    assert ORIGINAL_QUESTION not in prompt


def test_plan_written_at_creation_is_shown_with_the_original_wording(manager):
    """A question created with a success criterion and never merged keeps its
    original wording in the review prompt and shows that criterion on a Plan
    line, because the plan is shown whenever the record has one, not only
    after a merge replaced it."""
    entry_id = _write_tagged(manager._store, "open_question", "question", ORIGINAL_QUESTION,
                             success=CREATION_SUCCESS)

    prompt = _review_prompt(manager)

    assert f"- {entry_id} (question): {ORIGINAL_QUESTION}\n  Plan: {CREATION_SUCCESS}" in prompt


@pytest.mark.parametrize("entry_type, tag, content, empty_plan", [
    ("hypothesis", "idea", ORIGINAL_HYPOTHESIS, {"tests": ""}),
    ("open_question", "question", ORIGINAL_QUESTION, {"success": ""}),
])
def test_statement_without_revision_or_plan_renders_as_one_plain_line(
        manager, entry_type, tag, content, empty_plan):
    """A hypothesis or open question with no revision and an empty plan renders
    as the single line `- <id> (<tag>): <content>`, with nothing between it and
    the next section of the prompt. This holds with or without the revision
    reading, so it guards the unrevised case rather than proving the change."""
    entry_id = _write_tagged(manager._store, entry_type, tag, content, **empty_plan)

    prompt = _review_prompt(manager)

    assert f"## Prior open statements\n- {entry_id} ({tag}): {content}\n\n## Referenced" in prompt


def test_referenced_record_shows_its_revised_wording(manager):
    """A hypothesis the session touched, once its merge set `statement`, is
    handed to the review as a referenced record whose content_head is the
    revised wording, while an unrevised finding keeps its own content."""
    store = manager._store
    hypothesis_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS)
    _merge(store, hypothesis_id, "idea", ORIGINAL_HYPOTHESIS, {"statement": REVISED_HYPOTHESIS})
    finding_id = store.write_entry(entry_type="finding", content="NuoA is detected at 24h.", source_user="lummy")

    records = _load_referenced_store_entries(store, {hypothesis_id, finding_id}, viewer="jeff")
    content_by_id = {record["entry_id"]: record["content_head"] for record in records}

    assert content_by_id == {hypothesis_id: REVISED_HYPOTHESIS, finding_id: "NuoA is detected at 24h."}


def test_referenced_record_cuts_its_revised_wording_to_1200_characters(manager):
    """A referenced hypothesis whose revised wording is 1,500 characters long
    is handed to the review as the first 1,200 characters of that revision,
    the same bound an unrevised content_head gets."""
    store = manager._store
    long_revision = "R" * 1500
    hypothesis_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS)
    _merge(store, hypothesis_id, "idea", ORIGINAL_HYPOTHESIS, {"statement": long_revision})

    records = _load_referenced_store_entries(store, {hypothesis_id}, viewer="jeff")

    assert records[0]["content_head"] == long_revision[:1200]


# ---------------------------------------------------------------------------
# Routing: a person's active targets
# ---------------------------------------------------------------------------

def _active_targets(store) -> tuple[str, ...]:
    entries = store.read_entries()
    return build_recipient_contexts(entries, {"jeff": {"role": "scientist"}}, {}, notes={})[0].active_targets


def test_revised_hypothesis_is_routed_in_its_new_wording_with_its_plan(manager):
    """A hypothesis whose merge set `statement` and `tests` appears among its
    author's active targets as the revised wording followed by `Plan:` and the
    new tests, and the original wording is not among them."""
    store = manager._store
    entry_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, tests="")
    _merge(store, entry_id, "idea", ORIGINAL_HYPOTHESIS,
           {"statement": REVISED_HYPOTHESIS, "tests": REVISED_TESTS})

    assert _active_targets(store) == (f"{REVISED_HYPOTHESIS} Plan: {REVISED_TESTS}",)


def test_routed_target_bounds_its_wording_and_its_plan(manager):
    """A revised question whose new wording is 500 characters and whose new
    success criterion is 300 characters is routed as the first 400 characters
    of the wording, then `Plan:` and the first 200 characters of the criterion."""
    store = manager._store
    entry_id = _write_tagged(store, "open_question", "question", ORIGINAL_QUESTION, success="")
    _merge(store, entry_id, "question", ORIGINAL_QUESTION, {"need": "N" * 500, "success": "S" * 300})

    assert _active_targets(store) == (f"{'N' * 400} Plan: {'S' * 200}",)


def test_unrevised_target_without_a_plan_is_routed_as_its_content(manager):
    """A hypothesis with no revision and an empty plan is routed as its content
    alone, cut to 400 characters with its whitespace collapsed. This holds with
    or without the revision reading, so it guards the unrevised case rather
    than proving the change."""
    store = manager._store
    _write_tagged(store, "hypothesis", "idea", "Complex I   is missing.\n" + "x" * 500, tests="")

    assert _active_targets(store) == (("Complex I is missing. " + "x" * 500)[:400],)


def test_plan_written_at_creation_is_routed_with_the_original_wording(manager):
    """A hypothesis created with a test plan and never merged is routed as its
    original content followed by `Plan:` and that plan, because the plan is
    shown whenever the record has one, not only after a merge replaced it."""
    store = manager._store
    _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, tests=REVISED_TESTS)

    assert _active_targets(store) == (f"{ORIGINAL_HYPOTHESIS} Plan: {REVISED_TESTS}",)


def test_revision_without_a_plan_is_routed_without_a_plan(manager):
    """A hypothesis whose merge set only `statement`, with its plan still empty,
    is routed as the revised wording alone, with no `Plan:` suffix."""
    store = manager._store
    entry_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, tests="")
    _merge(store, entry_id, "idea", ORIGINAL_HYPOTHESIS, {"statement": REVISED_HYPOTHESIS})

    assert _active_targets(store) == (REVISED_HYPOTHESIS,)


def test_task_with_revision_keys_is_routed_as_its_content(manager):
    """A task is never reworded by a merge, so one whose metadata happens to
    carry `statement` and `tests` is routed as its content alone."""
    store = manager._store
    store.write_entry(entry_type="task", content="Run the nuo HMM scan.", source_user="jeff",
                      metadata={"statement": "Unrelated wording.", "tests": "Unrelated tests."})

    assert _active_targets(store) == ("Run the nuo HMM scan.",)


# ---------------------------------------------------------------------------
# The synthesis call: Pollinate's evidence items
# ---------------------------------------------------------------------------

def _evidence_summary(store, entry_id: str) -> str:
    items = build_evidence_batch(store.read_entries())
    return next(item.summary for item in items if item.entry_id == entry_id)


@pytest.mark.parametrize("stored_summary", [{"tldr": "Complex I absent."}, {"summary_text": "Complex I absent."}],
                         ids=["tldr", "summary_text"])
def test_revision_comes_before_a_stored_summary_in_the_synthesis(manager, stored_summary):
    """A hypothesis that carries a stored `tldr` or `summary_text`, written from
    its original wording, and whose merge later set `statement`, is handed to
    the synthesis with the revised wording as its summary."""
    store = manager._store
    entry_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, **stored_summary)
    _merge(store, entry_id, "idea", ORIGINAL_HYPOTHESIS, {"statement": REVISED_HYPOTHESIS})

    assert _evidence_summary(store, entry_id) == REVISED_HYPOTHESIS


@pytest.mark.parametrize("metadata, expected", [
    ({"tldr": "Complex I absent."}, "Complex I absent."),
    ({"summary_text": "Short summary.", "tldr": "Complex I absent."}, "Short summary."),
    ({}, ORIGINAL_HYPOTHESIS),
], ids=["tldr", "summary_text_over_tldr", "content"])
def test_unrevised_record_keeps_its_summary_order_in_the_synthesis(manager, metadata, expected):
    """A hypothesis with no revision is summarized for the synthesis by its
    `summary_text`, else its `tldr`, else its content. This holds with or
    without the revision reading, so it guards the unrevised case rather than
    proving the change."""
    entry_id = _write_tagged(manager._store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, **metadata)

    assert _evidence_summary(manager._store, entry_id) == expected


def test_revised_question_without_a_stored_summary_reaches_the_synthesis(manager):
    """An open question with no stored summary, whose merge set `need`, is
    handed to the synthesis with the revised need as its summary instead of
    its original content."""
    store = manager._store
    entry_id = _write_tagged(store, "open_question", "question", ORIGINAL_QUESTION)
    _merge(store, entry_id, "question", ORIGINAL_QUESTION, {"need": REVISED_QUESTION})

    assert _evidence_summary(store, entry_id) == REVISED_QUESTION


def test_finding_with_a_statement_key_keeps_its_summary_in_the_synthesis(manager):
    """A finding is never reworded by a merge, so one whose metadata carries a
    `statement` key is still summarized for the synthesis by its `tldr`."""
    store = manager._store
    entry_id = store.write_entry(entry_type="finding", content="NuoA is detected at 24h.", source_user="lummy",
                                 metadata={"tldr": "NuoA detected.", "statement": "Unrelated wording."})

    assert _evidence_summary(store, entry_id) == "NuoA detected."


# ---------------------------------------------------------------------------
# The chat agent and the investigator: Project Memory, provenance, discovery, reads
# ---------------------------------------------------------------------------

def _revised_hypothesis(store) -> str:
    """Write a hypothesis with a stored tldr from its original wording, then revise it through a merge."""
    entry_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS, tldr="Complex I absent.")
    _merge(store, entry_id, "idea", ORIGINAL_HYPOTHESIS, {"statement": REVISED_HYPOTHESIS})
    return entry_id


def test_project_memory_row_shows_the_revised_wording(manager):
    """A hypothesis revised by a merge appears in its author's Project Memory
    with the revised wording as its row summary, ahead of the tldr that was
    written from the original wording."""
    store = manager._store
    entry_id = _revised_hypothesis(store)

    rows = build_project_memory_view(store, "jeff")["records"]

    assert [row["summary"] for row in rows if row["context_id"] == f"ctx:{entry_id}"] == [REVISED_HYPOTHESIS]


def test_provenance_neighbor_shows_the_revised_wording(manager):
    """When a finding derived from a revised hypothesis is opened with
    provenance, its parent is summarized in the revised wording."""
    store = manager._store
    hypothesis_id = _revised_hypothesis(store)
    finding_id = store.write_entry(entry_type="finding", content="NuoA is detected at 24h.",
                                   source_user="jeff", derived_from=[hypothesis_id])

    result = get_context(store, "jeff", f"ctx:{finding_id}", include_provenance=True)

    assert [parent["summary"] for parent in result["provenance"]["parents"]] == [REVISED_HYPOTHESIS]


def test_discovery_preview_shows_the_revised_wording(manager):
    """A revised hypothesis that discovery returns for a matching task is
    previewed with the revised wording as its summary, ahead of its tldr."""
    store = manager._store
    entry_id = _revised_hypothesis(store)

    result = discover(store, "jeff", "Complex I nuo KO term")

    assert [entry["summary"] for entry in result["entries"] if entry["entry_id"] == entry_id] == [REVISED_HYPOTHESIS]


def test_read_entries_carries_the_revision_beside_the_original_content(manager):
    """Reading a revised hypothesis by its key returns its original content
    unchanged, its summary in the new wording, and `revised` with the new
    wording, while an unrevised finding read in the same call has no
    `revised` key."""
    store = manager._store
    hypothesis_id = _revised_hypothesis(store)
    finding_id = store.write_entry(entry_type="finding", content="NuoA is detected at 24h.", source_user="jeff")

    entries = read_context_entries(store, "jeff", [f"ctx:{hypothesis_id}", f"ctx:{finding_id}"])["entries"]
    by_id = {entry["entry_id"]: entry for entry in entries}

    assert by_id[hypothesis_id]["content"] == ORIGINAL_HYPOTHESIS
    assert by_id[hypothesis_id]["summary"] == REVISED_HYPOTHESIS
    assert by_id[hypothesis_id]["revised"] == REVISED_HYPOTHESIS
    assert "revised" not in by_id[finding_id]


def test_project_memory_row_shows_a_revised_question_cut_to_500_characters(manager):
    """An open question whose merge set a 600-character `need` appears in
    Project Memory as the first 500 characters of that need, the same cap
    every row summary has."""
    store = manager._store
    entry_id = _write_tagged(store, "open_question", "question", ORIGINAL_QUESTION)
    _merge(store, entry_id, "question", ORIGINAL_QUESTION, {"need": "N" * 600})

    rows = build_project_memory_view(store, "jeff")["records"]

    assert [row["summary"] for row in rows if row["context_id"] == f"ctx:{entry_id}"] == ["N" * 500]


# ---------------------------------------------------------------------------
# The scientific model: questions, record summaries, full records for reconciliation
# ---------------------------------------------------------------------------

def _prompt_context(prompt: str) -> dict:
    context_text = prompt.split("Context (JSON):\n", 1)[1]
    return json.JSONDecoder().raw_decode(context_text)[0]


def test_scientific_model_question_shows_the_revised_need(manager):
    """An open question whose merge set `need` is listed in the scientific
    model's view, and in the reconciliation prompt's question list, with the
    revised need as its text, and its original wording appears in neither."""
    store = manager._store
    entry_id = _write_tagged(store, "open_question", "question", ORIGINAL_QUESTION)
    _merge(store, entry_id, "question", ORIGINAL_QUESTION, {"need": REVISED_QUESTION})

    view = build_model_view(store, None, "jeff")
    prompt = render_reconciliation_prompt(view, [], {})

    assert [question["text"] for question in view.questions] == [REVISED_QUESTION]
    assert _prompt_context(prompt)["questions"] == [{"entry_id": entry_id, "text": REVISED_QUESTION}]
    assert ORIGINAL_QUESTION not in prompt


def test_reconciliation_record_shows_the_revised_wording(manager):
    """A revised hypothesis sent to reconciliation is sent in its revised
    wording, both as a full record and as a summary-only record whose stored
    tldr predates the revision, and neither is marked truncated."""
    store = manager._store
    entry_id = _revised_hypothesis(store)

    full = _full_record(store, entry_id, "claim")
    summary = _full_record(store, entry_id, "claim", summary_only=True)

    assert (full["content"], summary["content"]) == (REVISED_HYPOTHESIS, REVISED_HYPOTHESIS)
    assert "truncated" not in full and "truncated" not in summary


def test_short_revision_of_a_long_record_is_not_marked_truncated(manager):
    """A hypothesis whose 900-character original is revised to one short
    sentence is sent to reconciliation in full as that sentence, and is not
    marked truncated, because the revision is the whole of its current text."""
    store = manager._store
    long_original = "Complex I may be missing. " + "x" * 874
    entry_id = _write_tagged(store, "hypothesis", "idea", long_original)
    _merge(store, entry_id, "idea", long_original, {"statement": REVISED_HYPOTHESIS})

    full = _full_record(store, entry_id, "claim")

    assert full["content"] == REVISED_HYPOTHESIS
    assert "truncated" not in full


def test_long_revision_sent_as_a_summary_is_marked_truncated(manager):
    """A hypothesis revised to 600 characters and sent to reconciliation as a
    summary-only record is cut to the view's 500-character summary and marked
    truncated, because the summary is shorter than the revised wording."""
    store = manager._store
    entry_id = _write_tagged(store, "hypothesis", "idea", ORIGINAL_HYPOTHESIS)
    _merge(store, entry_id, "idea", ORIGINAL_HYPOTHESIS, {"statement": "R" * 600})

    summary = _full_record(store, entry_id, "claim", summary_only=True)

    assert summary["content"] == "R" * 500
    assert summary["truncated"] is True


# ---------------------------------------------------------------------------
# Search: search_findings, the attribution label, the index, and Pollinate's thread selection
# ---------------------------------------------------------------------------

def test_search_findings_matches_and_returns_the_revised_wording(manager):
    """search_findings finds a revised hypothesis by a word only its revised
    wording contains and returns that wording as `revised` beside the tldr,
    while an unrevised finding in the same result has no `revised` key."""
    store = manager._store
    hypothesis_id = _revised_hypothesis(store)
    store.write_entry(entry_type="finding", content="KO-column search is complete.", source_user="jeff")
    executors = build_tool_executors(store, data_dir=None, schema_dir=None)

    rows = json.loads(executors["search_findings"](user_id="jeff", entry_type="", contains="establishes"))
    all_rows = json.loads(executors["search_findings"](user_id="jeff", entry_type="", contains="KO-column"))

    assert [(row["entry_id"], row["revised"]) for row in rows] == [(hypothesis_id, REVISED_HYPOTHESIS)]
    assert [("revised" in row) for row in all_rows if row["entry_id"] != hypothesis_id] == [False]


def test_attribution_label_shows_the_revised_wording(manager):
    """The label that credits a cited record's author in a reply summarizes a
    revised hypothesis by its revised wording rather than its stored tldr."""
    store = manager._store
    entry_id = _revised_hypothesis(store)
    result = json.dumps(get_context(store, "jeff", f"ctx:{entry_id}"))

    context_id, attribution = _context_attribution_from_result(result)

    assert (context_id, attribution["summary"]) == (f"ctx:{entry_id}", REVISED_HYPOTHESIS)


def test_index_finds_a_revised_record_by_its_new_wording(manager):
    """Full-text search over the index finds a revised hypothesis by a word
    that appears only in its revised wording."""
    store = manager._store
    entry_id = _revised_hypothesis(store)

    with store.locked():
        rows = store._index.search("establishes", viewer="jeff")

    assert [row["id"] for row in rows] == [entry_id]


def test_thread_selection_searches_by_the_revised_wording(manager, tmp_path):
    """A revised hypothesis whose original wording shares no word with a
    thread, but whose revised wording does, selects that thread as a
    candidate for the synthesis. Before the revision it selects no thread, and
    afterwards a second thread on another subject is still left out."""
    store = manager._store
    evidence_id = store.write_entry(entry_type="finding", content="HMM scan of the genome assembly.",
                                    source_user="lummy")
    thread = publish_thread(store, tmp_path, evidence_ids=[evidence_id], key="assembly",
                            question="Does the genome assembly HMM scan find nuoA?",
                            synthesis="Genome assembly HMM scan for nuoA.")
    acetate_id = store.write_entry(entry_type="finding", content="Acetate rises with glucose.", source_user="lummy")
    publish_thread(store, tmp_path, evidence_ids=[acetate_id], key="acetate",
                   question="Does acetate overflow limit ethanol yield?",
                   synthesis="Acetate overflow at high glucose.")
    entry_id = _write_tagged(store, "hypothesis", "idea", "Complex I is missing, judging by KO terms.")
    before = candidate_thread_states(store, [store.get_entry(entry_id)])
    _merge(store, entry_id, "idea", "Complex I is missing, judging by KO terms.",
           {"statement": "Only a genome assembly HMM scan for nuoA settles this."})

    candidates = candidate_thread_states(store, [store.get_entry(entry_id)])

    assert list(before) == []
    assert [state.thread_id for state in candidates] == [thread.thread_id]


def test_routing_shows_a_revised_thread_member_in_its_new_wording(manager):
    """When a thread is routed to people, a member hypothesis its author has
    since revised is shown as evidence in its revised wording, not the
    original content."""
    store = manager._store
    entry_id = _revised_hypothesis(store)
    thread = _DeliveryThread(thread_id="thread-complex-one", named_question="Is Complex I present?",
                             entry_ids=(entry_id,), material_version="v1")

    payload = _thread_payload(thread, {entry_id: store.get_entry(entry_id)})

    assert [item["content"] for item in payload["evidence"]] == [REVISED_HYPOTHESIS]


# ---------------------------------------------------------------------------
# Rule 2: the links that challenge or refine a record
# ---------------------------------------------------------------------------

def _link_metadata(source: str, target: str, predicate: str, **extra) -> dict:
    return dict(source_id=source, target_id=target, predicate=predicate, **extra)


def _link(store, source: str, target: str, predicate: str, author: str = "alice", **kwargs) -> str:
    """Write a researcher's relationship from source to target, the shape the scientific model reads as an edge."""
    metadata = _link_metadata(source, target, predicate, **kwargs.pop("metadata", {}))
    return store.write_entry("relationship", f"{predicate} rationale.", author, metadata=metadata, **kwargs)


def test_only_challenges_and_refines_links_qualify_a_record(manager):
    """A finding linked from three later findings, by `challenges`, `refines`
    and `supports`, plus a `related_to` link, is qualified by the challenge
    and the refinement only, newest first, each naming its relationship,
    predicate, source, rationale and review state."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "alice")
    sources = [store.write_entry("finding", f"Later finding {index}.", "bob") for index in range(4)]
    challenge = _link(store, sources[0], target, "challenges")
    _link(store, sources[1], target, "supports")
    _link(store, sources[2], target, "related_to")
    refinement = _link(store, sources[3], target, "refines")

    index = qualification_index(store, "bob")

    assert index == {target: [
        dict(relationship_id=refinement, predicate="refines", source_id=sources[3],
             rationale="refines rationale.", pending_review=False),
        dict(relationship_id=challenge, predicate="challenges", source_id=sources[0],
             rationale="challenges rationale.", pending_review=False),
    ]}


def test_a_private_link_qualifies_the_record_only_for_its_author(manager):
    """A `challenges` link its author keeps private qualifies the target for
    that author and for no one else."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    _link(store, source, target, "challenges", share_scope="private")

    assert list(qualification_index(store, "alice")) == [target]
    assert qualification_index(store, "bob") == {}


def test_a_shared_link_from_a_private_source_is_hidden_and_never_names_it(manager):
    """A shared `challenges` link whose source record is private to its author
    gives a peer no qualification at all, so the private source's ID appears
    nowhere in what the peer receives."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "Private reanalysis.", "alice", share_scope="private")
    _link(store, source, target, "challenges")

    index = qualification_index(store, "bob")

    assert index == {}
    assert source not in json.dumps(index)


def _append_migrated_record(store, like: str, **fields) -> str:
    """Append a shared record shaped like an existing one straight to the JSONL, as a migration would,
    so its ancestry is not checked on write; write_entry refuses a shared record derived from a private one."""
    record = {**store.get_entry(like).to_dict(), "entry_id": str(uuid.uuid4()), "share_scope": "workspace", **fields}
    with store.store_path.open("a", encoding="utf-8") as store_file:
        store_file.write(json.dumps(record) + "\n")
    return record["entry_id"]


def test_a_link_from_a_source_with_hidden_ancestry_is_hidden(manager):
    """A shared source whose ancestry includes a record private to its author
    has hidden ancestry for a peer, so its `challenges` link does not qualify
    the target for that peer, while the author, who may see the whole
    lineage, is still shown it."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    private_parent = store.write_entry("observation", "Private sample sheet.", "alice", share_scope="private")
    source = _append_migrated_record(store, like=private_parent, entry_type="finding", source_user="alice",
                                     content="The oxygen mapping was reversed.", derived_from=[private_parent])
    _link(store, source, target, "challenges")

    assert qualification_index(store, "bob") == {}
    assert list(qualification_index(store, "alice")) == [target]


def _flag_stale(store, entry_id: str) -> None:
    store.flag_stale(entry_id, "withdrawn", entry_id)


def _revoke(store, entry_id: str) -> None:
    store.update_entry_metadata(entry_id, "revoked", True)


@pytest.mark.parametrize("withdraw", [_flag_stale, _revoke], ids=["stale", "revoked"])
def test_a_withdrawn_link_no_longer_qualifies_the_record(manager, withdraw):
    """A `challenges` link qualifies its target until the link is flagged stale
    or revoked, and then no longer does."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    link = _link(store, source, target, "challenges")
    before = qualification_index(store, "bob")

    withdraw(store, link)

    assert list(before) == [target]
    assert target not in qualification_index(store, "bob")


@pytest.mark.parametrize("withdraw", [_flag_stale, _revoke], ids=["stale", "revoked"])
def test_a_link_whose_source_was_withdrawn_no_longer_qualifies_the_record(manager, withdraw):
    """A `challenges` link whose source record is later flagged stale or
    revoked stops qualifying the target, though the link itself is current."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    _link(store, source, target, "challenges")
    before = qualification_index(store, "bob")

    withdraw(store, source)

    assert list(before) == [target]
    assert qualification_index(store, "bob") == {}


def test_a_record_loses_its_entry_when_its_only_link_is_withdrawn(manager):
    """Of two challenged findings, the one whose only `challenges` link is
    withdrawn has no entry in the index afterwards, while the other keeps its
    entry, so withdrawal removes the record's key rather than leaving it empty."""
    store = manager._store
    withdrawn_target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    kept_target = store.write_entry("finding", "NAD+ limits FDH.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    withdrawn_link = _link(store, source, withdrawn_target, "challenges")
    _link(store, source, kept_target, "challenges")

    _flag_stale(store, withdrawn_link)

    assert list(qualification_index(store, "bob")) == [kept_target]


def test_a_link_to_a_target_the_viewer_cannot_see_gives_no_entry(manager):
    """A shared `challenges` link whose target is private to its author gives
    a peer no entry, so the index never holds a key for a record the peer
    cannot see, while the author is shown it."""
    store = manager._store
    target = store.write_entry("finding", "Private titer.", "alice", share_scope="private")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    _link(store, source, target, "challenges")

    assert qualification_index(store, "bob") == {}
    assert list(qualification_index(store, "alice")) == [target]


def test_a_link_with_hidden_ancestry_of_its_own_is_hidden(manager):
    """A shared `challenges` link whose own derivation includes a record
    private to its author is hidden from a peer, though both its ends are
    visible, while the author is shown it."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    private_parent = store.write_entry("observation", "Private sample sheet.", "alice", share_scope="private")
    _append_migrated_record(store, like=_link(store, source, target, "related_to"),
                            metadata=_link_metadata(source, target, "challenges"), derived_from=[private_parent])

    assert qualification_index(store, "bob") == {}
    assert list(qualification_index(store, "alice")) == [target]


def test_a_link_awaiting_review_says_so(manager):
    """A `challenges` link inferred by reconciliation and still pending review
    is returned with pending_review true."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    _link(store, source, target, "challenges", metadata=dict(pending_review=True))

    assert [link["pending_review"] for link in qualification_index(store, "bob")[target]] == [True]


def test_a_pollinate_bookkeeping_relationship_does_not_qualify_a_record(manager):
    """A relationship row that Pollinate's publication wrote, even one naming
    `challenges`, is bookkeeping rather than an edge, so it qualifies nothing."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    store.publish("organization:test", [dict(output_id="membership", entry_type="relationship", content="bookkeeping",
                                             metadata=_link_metadata(source, target, "challenges"))],
                  source_user="system")

    assert qualification_index(store, "bob") == {}


# ---------------------------------------------------------------------------
# Rule 2 on a full read: qualified_by on get_context, get_finding and store_get
# ---------------------------------------------------------------------------

FULL_READS = ("get_context", "get_finding", "store_get")


def _full_read(store, tool: str, viewer: str, entry_id: str) -> dict:
    """Open one record through a full-read tool as the chat agent and the investigator do."""
    executors = build_tool_executors(store, data_dir=None, schema_dir=None)
    if tool == "get_context":
        return json.loads(executors[tool](context_id=f"ctx:{entry_id}", user_id=viewer))
    return json.loads(executors[tool](entry_id=entry_id, user_id=viewer))


def _id_and_content(read: dict) -> tuple:
    """Which record a full read returned: get_context nests it under `entry`, the other two return it directly."""
    record = read.get("entry", read)
    return record.get("entry_id"), record.get("content")


def test_every_full_read_returns_the_same_qualified_by(manager):
    """A finding challenged by one later finding and refined by another, with
    the refinement pending review, is returned by get_context, get_finding and
    store_get with one identical qualified_by: the newest link first, each
    naming its relationship, predicate and source as a ctx key, its rationale,
    pending_review only on the link that awaits review, and more false."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    challenger = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    refiner = store.write_entry("finding", "FDH falls only after 24h.", "alice")
    challenge = _link(store, challenger, target, "challenges")
    refinement = _link(store, refiner, target, "refines", metadata=dict(pending_review=True))

    reads = {tool: _full_read(store, tool, "bob", target)["qualified_by"] for tool in FULL_READS}

    assert reads["get_context"] == reads["get_finding"] == reads["store_get"] == {"links": [
        dict(relationship_id=refinement, predicate="refines", source=f"ctx:{refiner}",
             rationale="refines rationale.", pending_review=True),
        dict(relationship_id=challenge, predicate="challenges", source=f"ctx:{challenger}",
             rationale="challenges rationale."),
    ], "more": False}


@pytest.mark.parametrize("tool", FULL_READS)
def test_a_record_with_no_links_has_no_qualified_by(manager, tool):
    """A finding nothing challenges or refines, only supports, is returned by
    each full read under its own ID and wording, without a qualified_by key.
    This holds with or without the change, so it guards the unqualified read
    rather than proving the change."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "FDH falls again in a repeat.", "alice")
    _link(store, source, target, "supports")

    read = _full_read(store, tool, "bob", target)

    assert _id_and_content(read) == (target, "FDH falls at high oxygen.")
    assert "qualified_by" not in read


@pytest.mark.parametrize("tool", FULL_READS)
def test_a_fourth_link_sets_more_and_rationales_are_cut(manager, tool):
    """A finding challenged by four later findings, each with a 400-character
    rationale, is returned with the three newest links, each rationale cut to
    300 characters, and more true."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    links = []
    for index in range(4):
        source = store.write_entry("finding", f"Contrary result {index}.", "alice")
        links.append(store.write_entry("relationship", "R" * 400, "alice",
                                       metadata=_link_metadata(source, target, "challenges")))

    qualified = _full_read(store, tool, "bob", target)["qualified_by"]

    newest_three = list(reversed(links))[:3]
    assert [link["relationship_id"] for link in qualified["links"]] == newest_three
    assert {link["rationale"] for link in qualified["links"]} == {"R" * 300}
    assert qualified["more"] is True


@pytest.mark.parametrize("tool", FULL_READS)
def test_exactly_three_links_are_all_shown_with_more_false(manager, tool):
    """A finding challenged by exactly three later findings is returned with
    each of the three links once, newest first, and more false, since nothing
    is left unshown."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    links = []
    for index in range(3):
        source = store.write_entry("finding", f"Contrary result {index}.", "alice")
        links.append(_link(store, source, target, "challenges"))

    qualified = _full_read(store, tool, "bob", target)["qualified_by"]

    assert [link["relationship_id"] for link in qualified["links"]] == list(reversed(links))
    assert qualified["more"] is False


def test_get_context_errors_carry_no_qualified_by(manager):
    """A well-formed ID that no record has is answered not_found, and a
    malformed or empty key invalid_context_id, each without an entry or a
    qualified_by key even while some record is challenged."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    _link(store, store.write_entry("finding", "Contrary result.", "alice"), target, "challenges")
    executors = build_tool_executors(store, data_dir=None, schema_dir=None)

    context_ids = [f"ctx:{uuid.uuid4()}", "ctx:not-a-record", ""]
    answers = [json.loads(executors["get_context"](context_id=key, user_id="bob")) for key in context_ids]

    assert [answer.get("error", {}).get("code") for answer in answers] == [
        "not_found", "invalid_context_id", "invalid_context_id"]
    assert not any("qualified_by" in answer or "entry" in answer for answer in answers)


@pytest.mark.parametrize("tool", FULL_READS)
def test_a_link_whose_source_the_viewer_cannot_see_is_left_out(manager, tool):
    """A finding challenged by a shared finding and by a finding private to its
    author is returned to a peer with only the shared challenge, and the
    private source's ID appears nowhere in what the peer receives."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    shared = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    private = store.write_entry("finding", "Private reanalysis.", "alice", share_scope="private")
    _link(store, shared, target, "challenges")
    _link(store, private, target, "challenges")

    read = _full_read(store, tool, "bob", target)

    assert [link["source"] for link in read["qualified_by"]["links"]] == [f"ctx:{shared}"]
    assert private not in json.dumps(read)


@pytest.mark.parametrize("tool", FULL_READS)
def test_qualified_by_is_gone_after_the_only_link_is_withdrawn(manager, tool):
    """A finding whose only challenge is later flagged stale is returned with
    qualified_by before the withdrawal, and afterwards is still returned under
    its own ID and wording but without it."""
    store = manager._store
    target = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    source = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    link = _link(store, source, target, "challenges")
    before = _full_read(store, tool, "bob", target)

    _flag_stale(store, link)
    after = _full_read(store, tool, "bob", target)

    assert "qualified_by" in before
    assert _id_and_content(after) == (target, "FDH falls at high oxygen.")
    assert "qualified_by" not in after


# ---------------------------------------------------------------------------
# Rule 2 on the lists a reader starts from: qualified on list rows and referenced records
# ---------------------------------------------------------------------------

def _qualified_rows(rows: list[dict], key: str) -> set[str]:
    """IDs of rows flagged qualified; an unflagged row must carry no qualified key at all."""
    assert all(row.get("qualified", True) is True for row in rows)
    return {row[key].removeprefix("ctx:") for row in rows if row.get("qualified") is True}


def _starting_lists(store, viewer: str) -> dict[str, list[dict]]:
    """Each starting list's rows, all read for one viewer: Project Memory records and threads, search_findings
    rows, and the session review's referenced records when the session mentioned every record in the store."""
    executors = build_tool_executors(store, data_dir=None, schema_dir=None)
    memory = json.loads(executors["get_project_memory"](user_id=viewer))
    every_id = {entry.entry_id for entry in store.read_entries()}
    return {
        "project_memory": memory["records"],
        "thread_frontier": memory["thread_frontier"]["threads"],
        "search_findings": json.loads(executors["search_findings"](user_id=viewer, entry_type="")),
        "referenced": _load_referenced_store_entries(store, every_id, viewer=viewer),
    }


def _list_views(store, viewer: str) -> dict[str, set[str]]:
    """The ids each starting list flags as qualified for one viewer."""
    lists = _starting_lists(store, viewer)
    return {
        "project_memory": _qualified_rows(lists["project_memory"], "context_id"),
        "thread_frontier": _qualified_rows(lists["thread_frontier"], "context_id"),
        "search_findings": _qualified_rows(lists["search_findings"], "entry_id"),
        "referenced": _qualified_rows(lists["referenced"], "entry_id"),
    }


def _lists_showing(lists: dict[str, list[dict]], entry_id: str) -> set[str]:
    """Names of the starting lists that have a row for one record, flagged or not."""
    return {name for name, rows in lists.items()
            if any(row.get("entry_id", row.get("context_id")) in (entry_id, f"ctx:{entry_id}") for row in rows)}


def test_each_starting_list_flags_the_challenged_record_and_no_other(manager):
    """With one finding challenged and another merely supported, Project
    Memory, search_findings and the session review's referenced records each
    flag the challenged finding as qualified and nothing else; no thread is
    flagged, because no link targets one."""
    store = manager._store
    challenged = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    supported = store.write_entry("finding", "NAD+ limits FDH.", "bob")
    challenger = store.write_entry("finding", "The oxygen mapping was reversed.", "alice")
    _link(store, challenger, challenged, "challenges")
    _link(store, challenger, supported, "supports")

    assert _list_views(store, "bob") == dict(project_memory={challenged}, thread_frontier=set(),
                                             search_findings={challenged}, referenced={challenged})


def test_a_challenged_thread_is_flagged_on_the_thread_frontier(manager, tmp_path):
    """A Pollinate thread version that a later finding refines is flagged as
    qualified on Project Memory's thread frontier."""
    store = manager._store
    evidence = store.write_entry("finding", "HMM scan of the genome assembly.", "lummy")
    thread = publish_thread(store, tmp_path, evidence_ids=[evidence], key="assembly",
                            question="Does the HMM scan find nuoA?")
    version_id = thread_version_id(store, thread)
    _link(store, store.write_entry("finding", "The scan missed a contig.", "alice"), version_id, "refines")

    assert _list_views(store, "bob")["thread_frontier"] == {version_id}


def test_no_list_flags_a_record_for_a_viewer_who_cannot_see_the_source(manager):
    """A finding challenged only by a finding private to its author is flagged
    in Project Memory, search_findings and the referenced records for that
    author. A peer sees the challenged finding in the same three lists with no
    flag, and neither the private finding's ID nor its wording in any row."""
    store = manager._store
    challenged = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    private = store.write_entry("finding", "Private reanalysis.", "alice", share_scope="private")
    _link(store, private, challenged, "challenges")

    peer_lists = _starting_lists(store, "bob")

    assert set().union(*_list_views(store, "bob").values()) == set()
    assert _lists_showing(peer_lists, challenged) == {"project_memory", "search_findings", "referenced"}
    assert private not in json.dumps(peer_lists)
    assert "Private reanalysis." not in json.dumps(peer_lists)
    assert _list_views(store, "alice") == dict(project_memory={challenged}, thread_frontier=set(),
                                               search_findings={challenged}, referenced={challenged})


def test_referenced_records_read_without_a_viewer_use_shared_links_only(manager):
    """Referenced records loaded with no viewer are flagged by shared links
    alone: a finding challenged by a shared finding is qualified, while one
    challenged only by a private finding is not."""
    store = manager._store
    by_shared = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    by_private = store.write_entry("finding", "NAD+ limits FDH.", "bob")
    _link(store, store.write_entry("finding", "Contrary result.", "alice"), by_shared, "challenges")
    private = store.write_entry("finding", "Private reanalysis.", "alice", share_scope="private")
    _link(store, private, by_private, "challenges", author="alice")

    referenced = _load_referenced_store_entries(store, {by_shared, by_private})

    assert _qualified_rows(referenced, "entry_id") == {by_shared}


def test_no_list_flags_a_record_after_its_only_link_is_withdrawn(manager):
    """A finding flagged in Project Memory, search_findings and the referenced
    records while a `challenges` link stands is still shown in all three once
    that link is flagged stale, and is flagged in none."""
    store = manager._store
    challenged = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    link = _link(store, store.write_entry("finding", "Contrary result.", "alice"), challenged, "challenges")
    before = _list_views(store, "bob")

    _flag_stale(store, link)

    assert before["project_memory"] == before["search_findings"] == before["referenced"] == {challenged}
    assert set().union(*_list_views(store, "bob").values()) == set()
    assert _lists_showing(_starting_lists(store, "bob"), challenged) == {
        "project_memory", "search_findings", "referenced"}


def test_the_review_prompt_marks_a_qualified_referenced_record(manager):
    """The session review's prompt lists a challenged referenced record with
    qualified=True inside its parenthetical, and lists an unchallenged one
    exactly as before, with no qualified field."""
    store = manager._store
    challenged = store.write_entry("finding", "FDH falls at high oxygen.", "bob")
    plain = store.write_entry("finding", "NAD+ limits FDH.", "bob")
    _link(store, store.write_entry("finding", "Contrary result.", "alice"), challenged, "challenges")
    referenced = _load_referenced_store_entries(store, {challenged, plain}, viewer="bob")

    prompt = _build_user_prompt(transcript=[{"role": "user", "content": "go"}],
                                prior_open_statements=[], referenced_entries=referenced)

    assert (f"- {challenged} (source_user=bob, type=finding, capture=unknown, pending_review=False, "
            f"qualified=True): FDH falls at high oxygen.") in prompt
    assert (f"- {plain} (source_user=bob, type=finding, capture=unknown, pending_review=False): "
            f"NAD+ limits FDH.") in prompt
