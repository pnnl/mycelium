"""Test contract: Pollinate finds the threads a new batch cites, stands in for a cited record that
belongs to no thread, puts the cited threads first among the threads the synthesis is shown, and tells
the synthesis, by alias, what each new record cites.

How: write records to a real store, publish threads through Pollinate's real publication path with a
scripted organization decision, then call _cited_thread_ids, citation_stand_ins and
candidate_thread_states on a batch whose records derive from those threads' evidence, and compare the
threads, anchors, stand-ins and shown evidence returned. For the prompt, render it through
run_batch_pollination and through the runtime's dispatch_batch_task, stopping at the model call.
Out of scope: how the synthesis judges a citation; the real-model citation evals cover that.
"""

import json
import logging

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import BatchPollinateContext, run_batch_pollination
from opal.networking.pollinate import _candidate_entries_since
from opal.networking.pollinate_batch_runtime import dispatch_batch_task
from opal.knowledge.thread_memory import _cited_thread_ids, candidate_thread_states, citation_stand_ins
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import publish_thread, thread_version_id

pytestmark = pytest.mark.gate


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))


def _thread(store, tmp_path, key: str, evidence_ids: list[str]) -> str:
    published = publish_thread(store, tmp_path, evidence_ids=evidence_ids, key=key, question=f"What does {key} show?")
    return published.thread_id


def _correction(store, cites: list[str]) -> list:
    """A one-record batch whose record derives from the given records."""
    return [store.get_entry(store.write_entry("observation", "Correction.", "lummy", derived_from=cites))]


def test_a_direct_thread_is_cited_with_the_cited_record_as_its_anchor(store, tmp_path):
    """A batch record derived from a member of a thread cites that thread
    directly, and the cited member is the thread's anchor."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    thread = _thread(store, tmp_path, "transcriptomics", [mapping])

    assert _cited_thread_ids(store, _correction(store, [mapping])) == {thread: (mapping,)}


def test_a_one_hop_thread_is_cited_with_the_deriving_member_as_its_anchor(store, tmp_path):
    """A batch record derived from a record in no thread cites, one hop away,
    the thread that holds a finding derived from that record, and that
    finding is the thread's anchor."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[mapping])
    thread = _thread(store, tmp_path, "ranked-hypotheses", [finding])

    assert _cited_thread_ids(store, _correction(store, [mapping])) == {thread: (finding,)}


def test_a_thread_reached_both_ways_is_direct_and_keeps_both_anchors(store, tmp_path):
    """A thread holding both a cited record and a finding derived from another
    cited record in no thread is cited once, as a direct thread, anchored on
    the cited member first and then the deriving finding, so the finding that
    stands in for the second citation is among the evidence shown."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    loose = store.write_entry("observation", "Freezer log for the same samples.", "lummy")
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[loose])
    thread = _thread(store, tmp_path, "transcriptomics", [mapping, finding])
    batch = _correction(store, [mapping, loose])

    assert _cited_thread_ids(store, batch) == {thread: (mapping, finding)}
    assert citation_stand_ins(store, batch) == {loose: (finding,)}


def test_anchors_follow_the_batch_citation_order(store, tmp_path):
    """A thread holding five records the batch cites lists them as anchors in
    the order the batch cites them, whatever order they joined the thread."""
    cited = [store.write_entry("observation", f"Measurement {index}.", "lummy") for index in range(5)]
    thread = _thread(store, tmp_path, "many", cited)
    citation_order = [cited[3], cited[0], cited[4], cited[1], cited[2]]

    assert _cited_thread_ids(store, _correction(store, citation_order)) == {thread: tuple(citation_order)}


def test_an_observed_membership_counts_for_citation(store, tmp_path):
    """A thread that holds the cited record only as an observed member, attached
    without changing the thread, is still cited directly, and a cited record
    held only that way has no stand-ins."""
    material = store.write_entry("finding", "FDH falls at high oxygen.", "jeff")
    observed = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    thread = publish_thread(store, tmp_path, evidence_ids=[material], observed_ids=[observed], key="oxygen",
                            question="What does oxygen do to FDH?").thread_id
    batch = _correction(store, [observed])

    assert _cited_thread_ids(store, batch) == {thread: (observed,)}
    assert citation_stand_ins(store, batch) == {}


def test_citations_go_no_further_than_one_hop(store, tmp_path):
    """A thread whose member is two derivations away from the cited record is
    not cited, and that member is not a stand-in."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    middle = store.write_entry("interpretation", "The low-oxygen samples cluster.", "jeff", derived_from=[mapping])
    far = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[middle])
    _thread(store, tmp_path, "far", [far])
    batch = _correction(store, [mapping])

    assert _cited_thread_ids(store, batch) == {}
    assert citation_stand_ins(store, batch) == {}


def test_a_dataset_parent_has_no_stand_ins(store, tmp_path):
    """A cited dataset entry in no thread is not stood in for by the thread
    members derived from it, as it would otherwise reach every thread."""
    dataset = store.write_entry("dataset", "Proteomics export.", "jeff")
    finding = store.write_entry("finding", "FDH falls at high oxygen.", "jeff", derived_from=[dataset])
    _thread(store, tmp_path, "proteomics", [finding])

    assert citation_stand_ins(store, _correction(store, [dataset])) == {}


def test_a_dataset_parent_cites_no_thread(store, tmp_path):
    """A batch record derived only from a dataset entry cites no thread, even
    though a thread holds a finding derived from that dataset, because most
    findings derive from a dataset and following one would select every thread."""
    dataset = store.write_entry("dataset", "Proteomics export.", "jeff")
    finding = store.write_entry("finding", "FDH falls at high oxygen.", "jeff", derived_from=[dataset])
    _thread(store, tmp_path, "proteomics", [finding])

    assert _cited_thread_ids(store, _correction(store, [dataset])) == {}


def test_cited_threads_come_direct_first_then_one_hop_each_newest_first(store, tmp_path):
    """With two direct and two one-hop threads cited, published alternately,
    the result lists the two direct threads newest first and then the two
    one-hop threads newest first."""
    cited = [store.write_entry("observation", f"Measurement {index}.", "lummy") for index in range(4)]
    derived = [store.write_entry("finding", f"Result from measurement {index}.", "jeff", derived_from=[cited[index]])
               for index in (2, 3)]
    older_direct = _thread(store, tmp_path, "direct-older", [cited[0]])
    older_one_hop = _thread(store, tmp_path, "one-hop-older", [derived[0]])
    newer_direct = _thread(store, tmp_path, "direct-newer", [cited[1]])
    newer_one_hop = _thread(store, tmp_path, "one-hop-newer", [derived[1]])

    order = list(_cited_thread_ids(store, _correction(store, cited)))

    assert order == [newer_direct, older_direct, newer_one_hop, older_one_hop]


def test_a_cited_record_in_no_thread_has_its_deriving_members_as_stand_ins(store, tmp_path):
    """A cited record that belongs to no thread is stood in for by the thread
    members derived from it, newest first, two at most, though three exist."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    findings = [store.write_entry("finding", f"Result {index} from the mapping.", "jeff", derived_from=[mapping])
                for index in range(3)]
    _thread(store, tmp_path, "ranked-hypotheses", findings)

    assert citation_stand_ins(store, _correction(store, [mapping])) == {mapping: (findings[2], findings[1])}


def test_a_cited_record_that_is_a_thread_member_has_no_stand_ins(store, tmp_path):
    """A cited record that is itself a member of a thread has its own place in
    the evidence, so it has no stand-ins, though a member derives from it."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[mapping])
    _thread(store, tmp_path, "transcriptomics", [mapping, finding])

    assert citation_stand_ins(store, _correction(store, [mapping])) == {}


# ---------------------------------------------------------------------------
# candidate_thread_states: cited threads first, then wording
# ---------------------------------------------------------------------------

def _chosen(store, batch, **kwargs) -> list[str]:
    return [state.thread_id for state in candidate_thread_states(store, batch, **kwargs)]


def test_a_citation_selects_a_thread_that_shares_no_word_with_the_record(store, tmp_path):
    """A record worded in instrument logistics alone, citing a member of a
    thread about FDH and oxygen, selects that thread, which wording could not."""
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff")
    thread = _thread(store, tmp_path, "oxygen", [finding])
    batch = [store.get_entry(store.write_entry("observation", "Vial blocks were swapped in the queue.", "lummy",
                                               derived_from=[finding]))]
    uncited = [store.get_entry(store.write_entry("observation", "Vial blocks were swapped in the queue.", "lummy"))]

    assert _chosen(store, batch) == [thread]
    assert _chosen(store, uncited) == []


def test_fourteen_cited_threads_yield_twelve_direct_first_with_a_warning(store, tmp_path, caplog):
    """A record citing seven threads directly and seven by one hop selects
    twelve: the seven direct ones, then the five newest one-hop ones, and a
    warning says two cited threads were left out."""
    direct_members = [store.write_entry("observation", f"Measurement {index}.", "lummy") for index in range(7)]
    loose = [store.write_entry("observation", f"Loose record {index}.", "lummy") for index in range(7)]
    derived = [store.write_entry("finding", f"Result {index}.", "jeff", derived_from=[loose[index]]) for index in range(7)]
    direct = [_thread(store, tmp_path, f"direct-{index}", [direct_members[index]]) for index in range(7)]
    one_hop = [_thread(store, tmp_path, f"one-hop-{index}", [derived[index]]) for index in range(7)]
    batch = _correction(store, direct_members + loose)

    with caplog.at_level(logging.WARNING, logger="opal.knowledge.thread_memory"):
        chosen = _chosen(store, batch)

    assert chosen == list(reversed(direct)) + list(reversed(one_hop))[:5]
    assert "left out 2" in caplog.text


@pytest.mark.parametrize("layout", ["direct", "one_hop"])
def test_an_anchor_older_than_the_twelve_newest_is_still_shown(store, tmp_path, layout):
    """In a thread of fourteen material records whose anchor is the oldest,
    the selected thread shows the anchor first and then its eleven newest
    other records, for a direct anchor and for a one-hop anchor alike."""
    cited = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    anchor = cited if layout == "direct" else store.write_entry(
        "finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[cited])
    newer = [store.write_entry("finding", f"Later result {index}.", "jeff") for index in range(13)]
    _thread(store, tmp_path, "long", [anchor, *newer])

    shown = candidate_thread_states(store, _correction(store, [cited]))[0].material_evidence_ids

    assert shown == (anchor, *newer[-11:])


def test_text_matches_fill_the_places_left_after_cited_threads(store, tmp_path):
    """With a limit of two, a record that cites one thread and shares words
    with two others selects the cited thread first and then the better text
    match, though the cited thread's wording matches best."""
    cited_member = store.write_entry("finding", "Nitrogen limitation slows growth.", "jeff")
    cited_thread = publish_thread(store, tmp_path, evidence_ids=[cited_member], key="cited",
                                  question="Does citrate accumulate under nitrogen limitation?").thread_id
    best = publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Citrate rises.", "jeff")],
                          key="best", question="Does citrate accumulate under nitrogen limitation?").thread_id
    publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Lipids rise.", "jeff")],
                   key="weaker", question="Does lipid accumulate?")
    batch = [store.get_entry(store.write_entry("observation", "Citrate accumulates under nitrogen limitation.",
                                               "lummy", derived_from=[cited_member]))]

    assert _chosen(store, batch, limit=2) == [cited_thread, best]


def test_a_cited_thread_that_also_matches_by_wording_is_chosen_once(store, tmp_path):
    """With room for three, a record citing a thread whose question it also
    shares words with selects that thread once, then both text matches."""
    cited_member = store.write_entry("finding", "Nitrogen limitation slows growth.", "jeff")
    cited_thread = publish_thread(store, tmp_path, evidence_ids=[cited_member], key="cited",
                                  question="Does citrate accumulate under nitrogen limitation?").thread_id
    best = publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Citrate rises.", "jeff")],
                          key="best", question="Does citrate accumulate under nitrogen limitation?").thread_id
    weaker = publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Lipids rise.", "jeff")],
                            key="weaker", question="Does lipid accumulate?").thread_id
    batch = [store.get_entry(store.write_entry("observation", "Citrate accumulates under nitrogen limitation.",
                                               "lummy", derived_from=[cited_member]))]

    assert _chosen(store, batch, limit=3) == [cited_thread, best, weaker]


def test_more_than_twelve_anchors_are_cut_to_the_first_twelve(store, tmp_path):
    """A record citing fourteen members of one thread shows that thread with
    the first twelve cited members, in citation order, and nothing else."""
    cited = [store.write_entry("observation", f"Measurement {index}.", "lummy") for index in range(14)]
    _thread(store, tmp_path, "many", cited)

    shown = candidate_thread_states(store, _correction(store, cited))[0].material_evidence_ids

    assert shown == tuple(cited[:12])


def test_an_anchor_among_the_newest_is_shown_once(store, tmp_path):
    """When the cited member is also the thread's newest material record, it
    is shown once, first, followed by the eleven next most recent records."""
    older = [store.write_entry("finding", f"Earlier result {index}.", "jeff") for index in range(13)]
    anchor = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    _thread(store, tmp_path, "long", [*older, anchor])

    shown = candidate_thread_states(store, _correction(store, [anchor]))[0].material_evidence_ids

    assert shown == (anchor, *older[-11:])


def test_an_observed_anchor_is_shown_as_observed_not_material(store, tmp_path):
    """A thread that holds the cited record only as an observed member shows
    it first among its observed IDs and not among its material IDs, so the
    record is never presented, or carried into the next version, as material."""
    material = store.write_entry("finding", "FDH falls at high oxygen.", "jeff")
    observed = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    publish_thread(store, tmp_path, evidence_ids=[material], observed_ids=[observed], key="oxygen",
                   question="What does oxygen do to FDH?")

    state = candidate_thread_states(store, _correction(store, [observed]))[0]

    assert (state.material_evidence_ids, state.observed_entry_ids[0]) == ((material,), observed)


def test_a_material_anchor_outside_the_stored_window_is_shown_as_material(store, tmp_path):
    """In a thread grown over two versions, whose stored state has kept only
    its twelve newest material records, a cited material member from the
    first version is shown first among the material IDs, not demoted to
    observed, because its membership is material."""
    anchor = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    first = [store.write_entry("finding", f"First result {index}.", "jeff") for index in range(12)]
    version = publish_thread(store, tmp_path, evidence_ids=[anchor, *first], key="grown", question="Is it grown?")
    windowed = candidate_thread_states(store, _correction(store, [first[-1]]))[0]
    second = [store.write_entry("finding", f"Second result {index}.", "jeff") for index in range(2)]
    publish_thread(store, tmp_path, evidence_ids=second, previous=windowed, question="Is it grown?")

    state = candidate_thread_states(store, _correction(store, [anchor]))[0]

    assert anchor not in windowed.material_evidence_ids
    assert version.thread_id == state.thread_id
    assert state.material_evidence_ids[0] == anchor
    assert anchor not in state.observed_entry_ids


def test_a_stale_cited_thread_takes_no_place(store, tmp_path):
    """With room for one, a record citing a thread whose latest version was
    flagged stale, and sharing words with another thread, selects the other
    thread, because a stale thread is skipped before places are counted, as
    text search skips it."""
    cited_member = store.write_entry("finding", "Nitrogen limitation slows growth.", "jeff")
    stale = publish_thread(store, tmp_path, evidence_ids=[cited_member], key="stale", question="Is growth slow?")
    store.flag_stale(thread_version_id(store, stale), "withdrawn", cited_member)
    matching = publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Citrate rises.", "jeff")],
                              key="matching", question="Does citrate accumulate?").thread_id
    batch = [store.get_entry(store.write_entry("observation", "Citrate accumulates.", "lummy",
                                               derived_from=[cited_member]))]

    assert _chosen(store, batch, limit=1) == [matching]


def test_a_batch_citing_nothing_selects_by_wording_as_before(store, tmp_path):
    """A record that cites nothing selects the threads that share its words,
    best text match first, showing each thread's twelve most recent material
    records, exactly as selection worked before citations were followed."""
    many = [store.write_entry("finding", f"Citrate result {index}.", "jeff") for index in range(14)]
    best = publish_thread(store, tmp_path, evidence_ids=many, key="best",
                          question="Does citrate accumulate under nitrogen limitation?")
    weaker = publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Lipids rise.", "jeff")],
                            key="weaker", question="Does lipid accumulate under nitrogen limitation?")
    publish_thread(store, tmp_path, evidence_ids=[store.write_entry("finding", "Sulfur.", "jeff")],
                   key="unrelated", question="Is sulfur uptake saturated?")
    batch = [store.get_entry(store.write_entry("observation", "Citrate accumulates under nitrogen limitation.",
                                               "lummy"))]

    selected = candidate_thread_states(store, batch)

    assert [state.thread_id for state in selected] == [best.thread_id, weaker.thread_id]
    assert selected[0].material_evidence_ids == tuple(many[-12:])


# ---------------------------------------------------------------------------
# The prompt: what each new record cites
# ---------------------------------------------------------------------------

class _PromptCaptured(Exception):
    pass


def _batch_prompt(store, batch, **selection) -> str:
    """Render the synthesis prompt for a batch exactly as run_batch_pollination does, then stop before
    any model call; the prompt is the whole of what this section tests."""
    captured = []

    def capture(prompt, schema):
        captured.append(prompt)
        raise _PromptCaptured

    context = BatchPollinateContext("pilot", "Oxygen study.", (), candidate_thread_states(store, batch, **selection), ())
    with pytest.raises(_PromptCaptured):
        run_batch_pollination(entries=batch, context=context, complete=capture,
                              citation_stand_ins=citation_stand_ins(store, batch))
    return captured[0]


def _prompt_evidence(prompt: str) -> list[dict]:
    block = prompt.split("NEW EVIDENCE BATCH:\n", 1)[1]
    return json.JSONDecoder().raw_decode(block)[0]


def _prompt_threads(prompt: str) -> list[dict]:
    block = prompt.split("EXISTING THREADS:\n", 1)[1]
    return json.JSONDecoder().raw_decode(block)[0]


def _shown_aliases(store, batch, prompt: str) -> dict[str, str]:
    """The alias the prompt's only thread shows for each material record selected for it, paired by place."""
    [state] = candidate_thread_states(store, batch)
    [thread] = _prompt_threads(prompt)
    return dict(zip(state.material_evidence_ids, thread["material_evidence_ids"], strict=True))


def test_a_direct_citation_is_shown_as_the_cited_member_alias(store, tmp_path):
    """A correction citing a thread member is shown with `cites` holding one
    alias, the same alias the thread uses for that member, and no raw ID."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    _thread(store, tmp_path, "transcriptomics", [mapping])
    batch = _correction(store, [mapping])

    prompt = _batch_prompt(store, batch)
    item = _prompt_evidence(prompt)[0]

    assert item["cites"] == [_shown_aliases(store, batch, prompt)[mapping]]
    assert item["cites"][0].startswith("P")
    assert mapping not in prompt


def test_a_cited_parent_in_no_thread_is_shown_as_its_deriving_member(store, tmp_path):
    """A correction citing a record that belongs to no thread is shown with
    `cites` holding only the alias of the thread member derived from that
    record, not those of the thread's older and newer unrelated members, so
    the synthesis learns which thread evidence the correction bears on."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    older = store.write_entry("finding", "Biomass doubles by day three.", "jeff")
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[mapping])
    newer = store.write_entry("finding", "Citrate peaks at day five.", "jeff")
    _thread(store, tmp_path, "ranked-hypotheses", [older, finding, newer])
    batch = _correction(store, [mapping])

    prompt = _batch_prompt(store, batch)
    item = _prompt_evidence(prompt)[0]

    assert item["cites"] == [_shown_aliases(store, batch, prompt)[finding]]
    assert mapping not in prompt and finding not in prompt


def test_at_most_four_citations_are_shown(store, tmp_path):
    """A correction citing six of a thread's eight members, all but the oldest
    and the newest, is shown with four different aliases, each of a member it
    cites, and no more."""
    members = [store.write_entry("observation", f"Measurement {index}.", "lummy") for index in range(8)]
    cited = members[1:7]
    _thread(store, tmp_path, "many", members)
    batch = _correction(store, cited)

    prompt = _batch_prompt(store, batch)
    cites = _prompt_evidence(prompt)[0]["cites"]
    aliases = _shown_aliases(store, batch, prompt)

    assert len(cites) == len(set(cites)) == 4
    assert set(cites) <= {aliases[member] for member in cited}


def test_a_citation_with_no_alias_and_no_stand_in_is_dropped(store, tmp_path):
    """A correction citing only a dataset entry, which no thread holds and no
    member stands in for, is shown with no `cites` key at all."""
    dataset = store.write_entry("dataset", "Proteomics export.", "jeff")

    item = _prompt_evidence(_batch_prompt(store, _correction(store, [dataset])))[0]

    assert "cites" not in item


def test_a_batch_citing_nothing_renders_its_evidence_exactly_as_before(store, tmp_path):
    """A record that cites nothing is rendered in the prompt with exactly the
    fields, values and order evidence always had, and no `cites` key."""
    entry_id = store.write_entry("observation", "Citrate accumulates.", "lummy")
    entry = store.get_entry(entry_id)

    prompt = _batch_prompt(store, [entry])

    assert _prompt_evidence(prompt) == [dict(
        entry_id="E001", entry_type="observation", source_user="lummy", timestamp=entry.timestamp,
        summary="Citrate accumulates.", dataset_refs=[], entity_refs=[], pending_review=False)]
    assert list(_prompt_evidence(prompt)[0]) == ["entry_id", "entry_type", "source_user", "timestamp",
                                                  "summary", "dataset_refs", "entity_refs", "pending_review"]


def test_the_runtime_shows_a_stand_in_for_a_parent_in_no_thread(store, tmp_path):
    """Through dispatch_batch_task, the production path, a correction citing
    a record in no thread is shown with only the alias of the thread member
    derived from it, as the store-backed path shows it, and not those of the
    thread's older and newer unrelated members."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    older = store.write_entry("finding", "Biomass doubles by day three.", "jeff")
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[mapping])
    newer = store.write_entry("finding", "Citrate peaks at day five.", "jeff")
    _thread(store, tmp_path, "ranked-hypotheses", [older, finding, newer])
    correction = _correction(store, [mapping])[0]
    captured = []

    def capture(prompt, schema, purpose):
        captured.append(prompt)
        raise _PromptCaptured

    with pytest.raises(_PromptCaptured):
        dispatch_batch_task(store=store, workspace_root=tmp_path, workspace_id="pilot",
                            project_description="Oxygen study.", objectives=[],
                            candidate_ids=[correction.entry_id], scan_cursor=None, complete=capture)

    item = _prompt_evidence(captured[0])[0]
    assert item["cites"] == [_shown_aliases(store, [correction], captured[0])[finding]]


def test_a_citation_with_an_alias_adds_no_stand_ins(store, tmp_path):
    """A correction citing a batch record that two thread members derive from
    is shown citing that record's own alias alone, not its derived members."""
    first = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    derived = [store.write_entry("finding", f"Result {index} from the mapping.", "jeff", derived_from=[first])
               for index in range(2)]
    _thread(store, tmp_path, "ranked-hypotheses", derived)
    second = store.write_entry("observation", "The mapping was reversed.", "lummy", derived_from=[first])

    items = _prompt_evidence(_batch_prompt(store, [store.get_entry(first), store.get_entry(second)]))
    by_summary = {item["summary"]: item for item in items}

    assert by_summary["The mapping was reversed."]["cites"] == [by_summary["Sample dates map to oxygen levels."]["entry_id"]]


def test_a_citation_inside_the_batch_is_shown_as_its_new_evidence_alias(store, tmp_path):
    """A batch record citing another record of the same batch is shown citing
    that record's E alias."""
    first = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    second = store.write_entry("observation", "The mapping was reversed.", "lummy", derived_from=[first])

    items = _prompt_evidence(_batch_prompt(store, [store.get_entry(first), store.get_entry(second)]))

    assert [item.get("cites") for item in items] == [None, ["E001"]]


def test_direct_citations_are_shown_before_stand_ins_under_the_cap(store, tmp_path):
    """A correction citing three records in no thread, each stood in for by
    its own deriving members, and then one thread member, is shown with that
    member's alias first among four, so stand-ins never crowd it out. The
    other three are different aliases of deriving members, never those of the
    thread's oldest and newest members, which are unrelated."""
    loose = [store.write_entry("observation", f"Loose record {index}.", "lummy") for index in range(3)]
    oldest = store.write_entry("finding", "Biomass doubles by day three.", "jeff")
    derived = [store.write_entry("finding", f"Result {index}.", "jeff", derived_from=[loose[index // 2]])
               for index in range(6)]
    member = store.write_entry("observation", "A directly cited member.", "lummy")
    newest = store.write_entry("finding", "Citrate peaks at day five.", "jeff")
    _thread(store, tmp_path, "many", [oldest, *derived, member, newest])

    batch = _correction(store, [*loose, member])

    prompt = _batch_prompt(store, batch)
    cites = _prompt_evidence(prompt)[0]["cites"]
    aliases = _shown_aliases(store, batch, prompt)

    assert len(cites) == len(set(cites)) == 4
    assert cites[0] == aliases[member]
    assert set(cites[1:]) <= {aliases[finding] for finding in derived}


def test_a_member_standing_in_for_two_citations_is_shown_once(store, tmp_path):
    """A thread member derived from two records the correction cites, neither
    in a thread, is shown once as the correction's only citation, though the
    thread also holds an older and a newer unrelated member."""
    parents = [store.write_entry("observation", f"Parent {index}.", "lummy") for index in range(2)]
    older = store.write_entry("finding", "Biomass doubles by day three.", "jeff")
    shared = store.write_entry("finding", "Result from both parents.", "jeff", derived_from=parents)
    newer = store.write_entry("finding", "Citrate peaks at day five.", "jeff")
    _thread(store, tmp_path, "shared", [older, shared, newer])
    batch = _correction(store, parents)

    prompt = _batch_prompt(store, batch)
    item = _prompt_evidence(prompt)[0]

    assert item["cites"] == [_shown_aliases(store, batch, prompt)[shared]]


def test_a_stand_in_whose_thread_was_not_selected_is_dropped(store, tmp_path):
    """When selection leaves out the only thread holding a stand-in, because
    its place limit is zero, the correction is shown with no `cites` key and
    the stand-in's ID appears nowhere in the prompt."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    finding = store.write_entry("finding", "FDH transcript is lowest at 80% O2.", "jeff", derived_from=[mapping])
    _thread(store, tmp_path, "ranked-hypotheses", [finding])

    prompt = _batch_prompt(store, _correction(store, [mapping]), limit=0)

    assert "cites" not in _prompt_evidence(prompt)[0]
    assert finding not in prompt


def test_cites_is_the_last_key_of_a_citing_item(store, tmp_path):
    """A citing record is rendered with every field an uncited record has, in
    the same order, followed by `cites` as the last key."""
    mapping = store.write_entry("observation", "Sample dates map to oxygen levels.", "lummy")
    _thread(store, tmp_path, "transcriptomics", [mapping])

    item = _prompt_evidence(_batch_prompt(store, _correction(store, [mapping])))[0]

    assert list(item) == ["entry_id", "entry_type", "source_user", "timestamp", "summary",
                          "dataset_refs", "entity_refs", "pending_review", "cites"]


def test_raw_citations_do_not_shrink_a_pollinate_batch(tmp_path):
    """Two stores hold the same fifty long findings, one citing nothing and
    one citing thirty dataset entries each; Pollinate locks the same findings
    in the same order into a batch, and fewer than all fifty, because the raw
    cited IDs never reach the prompt and so do not count against its byte
    budget."""
    uncited = KnowledgeStore(str(tmp_path / "uncited.jsonl"))
    cited = KnowledgeStore(str(tmp_path / "cited.jsonl"))
    datasets = [cited.write_entry("dataset", f"Export {index}.", "jeff") for index in range(30)]
    for index in range(50):
        summary = f"Finding {index}: " + "x" * 1180
        uncited.write_entry("finding", summary, "jeff")
        cited.write_entry("finding", summary, "jeff", derived_from=datasets)

    cited_batch = [entry.content for entry in _candidate_entries_since(cited, None)[0]]
    uncited_batch = [entry.content for entry in _candidate_entries_since(uncited, None)[0]]

    assert cited_batch == uncited_batch
    assert 0 < len(uncited_batch) < 50
