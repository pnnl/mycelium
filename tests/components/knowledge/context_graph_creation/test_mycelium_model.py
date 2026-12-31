"""Test contract: seed application and model views build a correct, viewer-scoped initial model.

How: apply reviewed seeds to real Knowledge Stores and read the result through
build_model_view and its renderers; replacements are approved through approve_run.
Out of scope: reconciliation after Pollinate, which context_graph_evolution covers.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge import mycelium_model as model
from opal.knowledge.mycelium_model import ModelError, apply_seed, approve_run, build_model_view
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    OBJECTIVES, make_project_config, make_workspace, operation,
)

pytestmark = pytest.mark.gate


def _seed(concept_text="Feed limitation\nGrowth restricted by carbon feed rate in fed-batch runs.",
          rationale="The protocol asks whether feed rate explains the yield gap."):
    return {"items": [
        {"ref": "feed-limitation", "kind": "concept", "content": concept_text, "basis": "explicit",
         "source_passages": ["Section 2: feed rate is the controlled variable."]},
        {"ref": "yield-gap", "kind": "open_question", "content": "Why is yield lower at high feed rate?",
         "basis": "explicit", "source_passages": ["Aim 1 asks why yield drops at high feed."]},
        {"ref": "gap-concerns-feed", "kind": "relationship", "source": "yield-gap", "target": "feed-limitation",
         "predicate": "concerns", "content": rationale, "basis": "inferred",
         "source_passages": ["Aim 1 and Section 2 together."]},
    ]}


def _current(root, ref):
    return model.current_seed_mapping(model.load_receipts(root))[ref]


def test_seed_validation_reports_every_structural_problem():
    """A seed with a bad kind, a missing passage, a definition-less concept, a dangling edge and a result
    status on a non-evidential predicate is rejected with one message naming each problem."""
    seed = {"items": [
        {"ref": "a", "kind": "theory", "content": "x", "basis": "explicit", "source_passages": ["p"]},
        {"ref": "b", "kind": "concept", "content": "Name only", "basis": "explicit", "source_passages": []},
        {"ref": "c", "kind": "relationship", "source": "b", "target": "missing", "predicate": "concerns",
         "content": "why", "basis": "inferred", "source_passages": ["p"], "result_status": "verified"},
    ]}

    with pytest.raises(ModelError) as error:
        model.validate_seed(seed)

    message = str(error.value)
    for expected in ("kind 'theory'", "source passage", "name line followed by a definition",
                     "target must reference", "result_status"):
        assert expected in message


def test_dry_run_plans_without_writing_records_or_receipts(tmp_path):
    """A dry run reports the planned additions but leaves the store and the receipt directory empty."""
    root, store = make_workspace(tmp_path)

    plan = apply_seed(store, "alice", _seed(), dry_run=True)

    assert plan["status"] == "dry_run"
    assert sorted(plan["additions"]) == ["seed:feed-limitation", "seed:gap-concerns-feed", "seed:yield-gap"]
    assert store.count() == 0
    assert model.load_receipts(root) == []


def test_applied_seed_rows_are_system_published_model_rows_with_their_basis(tmp_path):
    """Applying a seed writes system-authored rows marked with the model origin, records the basis in the
    content, carries no review flag, and links the edge by source, target and predicate."""
    root, store = make_workspace(tmp_path)

    result = apply_seed(store, "alice", _seed(), dry_run=False)

    edge = store.get_entry(_current(root, "gap-concerns-feed"))
    concept = store.get_entry(_current(root, "feed-limitation"))
    assert result["status"] == "applied"
    assert {entry.source_user for entry in store.read_entries()} == {"system"}
    assert all(entry.metadata["origin"] == "mycelium_model" for entry in store.read_entries())
    assert not any(entry.metadata.get("pending_review") for entry in store.read_entries())
    assert concept.content.endswith("Basis: stated explicitly in the protocol.")
    assert edge.metadata["source_id"] == _current(root, "yield-gap")
    assert edge.metadata["target_id"] == concept.entry_id
    assert edge.metadata["predicate"] == "concerns"
    assert "inferred from the protocol" in edge.content


def test_reapplying_the_same_seed_as_another_user_reuses_every_record(tmp_path):
    """The same reviewed seed applied again by a different researcher changes nothing and duplicates nothing."""
    root, store = make_workspace(tmp_path)
    apply_seed(store, "alice", _seed(), dry_run=False)
    before = store.count()

    again = apply_seed(store, "bob", _seed(), dry_run=False)

    assert again["status"] == "unchanged"
    assert sorted(again["reused"]) == ["feed-limitation", "gap-concerns-feed", "yield-gap"]
    assert store.count() == before


def test_changed_definition_is_held_until_approval_then_replaces_and_transfers_its_edge(tmp_path):
    """An amended concept definition is held without writing; approval publishes a replacement concept,
    transfers the incident edge to it, and marks the old concept and old edge stale."""
    root, store = make_workspace(tmp_path)
    apply_seed(store, "alice", _seed(), dry_run=False)
    old_concept, old_edge = _current(root, "feed-limitation"), _current(root, "gap-concerns-feed")
    amended = _seed(concept_text="Feed limitation\nGrowth restricted by carbon and nitrogen feed rate.")

    held = apply_seed(store, "alice", amended, dry_run=False)
    count_while_held = store.count()
    approve_run(store, root, held["run_id"], "alice")

    new_concept = _current(root, "feed-limitation")
    new_edge = store.get_entry(_current(root, "gap-concerns-feed"))
    assert held["status"] == "awaiting_approval"
    assert count_while_held == 3
    assert new_concept != old_concept and "nitrogen" in store.get_entry(new_concept).content
    assert new_edge.metadata["target_id"] == new_concept
    assert store.get_entry(old_concept).stale and store.get_entry(old_edge).stale


def test_seed_returning_to_an_earlier_definition_creates_a_new_current_replacement(tmp_path):
    """Definitions A, then B (seed), then C (approved reconciliation rename), then B again (seed) end with a
    new replacement of C. The stale historical B entry is not revived as the current result."""
    root, store = make_workspace(tmp_path)
    definition = {name: f"Feed limitation\nDefinition {name}." for name in "ABC"}
    apply_seed(store, "alice", _seed(concept_text=definition["A"]), dry_run=False)
    approve_run(store, root, apply_seed(store, "alice", _seed(concept_text=definition["B"]), dry_run=False)["run_id"], "alice")
    first_b = _current(root, "feed-limitation")
    _rename_through_reconciliation(store, root, first_b, definition["C"])

    second = apply_seed(store, "alice", _seed(concept_text=definition["B"]), dry_run=False)
    approve_run(store, root, second["run_id"], "alice")

    final = _current(root, "feed-limitation")
    assert final != first_b
    assert store.get_entry(final).content.startswith(definition["B"])
    assert store.get_entry(first_b).stale


def _rename_through_reconciliation(store, root, concept_id, content):
    view = build_model_view(store, None, "system")
    edges = [edge["entry_id"] for edge in view.edges if concept_id in (edge["source_id"], edge["target_id"])]
    proposal = model.validate_operations([operation(
        "rename_concept", target_id=concept_id, content=content, provenance_ids=[concept_id],
        edge_dispositions=[dict(edge_id=edge_id, disposition="transfer") for edge_id in edges])], view, [], {})
    receipt = model.RunReceipt.create(root, "reconcile", "started", consumed={})
    model.apply_changes(store, "system", proposal, receipt)
    approve_run(store, root, receipt.run_id, "alice")


def test_existing_records_are_linked_but_never_replaced_by_seed_application(tmp_path):
    """A seed that reuses a researcher's finding links it; amending the link's rationale holds an edge
    replacement while the finding itself stays unchanged and current."""
    root, store = make_workspace(tmp_path)
    finding = store.write_entry("finding", "Yield fell 30% at the highest feed rate.", "alice")
    seed = _seed()
    seed["items"] += [
        {"ref": "yield-drop", "kind": "existing", "entry_id": finding, "basis": "explicit",
         "source_passages": ["Pilot result table."]},
        {"ref": "drop-supports", "kind": "relationship", "source": "yield-drop", "target": "yield-gap",
         "predicate": "supports", "content": "The pilot drop motivates the question.", "basis": "explicit",
         "result_status": "protocol_reported", "source_passages": ["Pilot result table."]},
    ]
    apply_seed(store, "alice", seed, dry_run=False)
    seed["items"][-1]["content"] = "The pilot drop motivates the question at high feed only."

    held = apply_seed(store, "alice", seed, dry_run=False)

    assert [(item["kind"], item["ref"]) for item in held["held"]] == [("replace_edge", "drop-supports")]
    assert not store.get_entry(finding).stale
    assert store.get_entry(finding).content == "Yield fell 30% at the highest feed rate."


def test_seed_cannot_link_private_records(tmp_path):
    """A seed that reuses a private record is refused before anything is written, so no model edge can
    later expose private content through generic reads."""
    root, store = make_workspace(tmp_path)
    private = store.write_entry("finding", "Unpublished titer.", "alice", share_scope="private")
    seed = _seed()
    seed["items"] += [
        {"ref": "secret", "kind": "existing", "entry_id": private, "basis": "explicit", "source_passages": ["x"]},
        {"ref": "secret-edge", "kind": "relationship", "source": "secret", "target": "yield-gap",
         "predicate": "concerns", "content": "Related.", "basis": "inferred", "source_passages": ["x"]},
    ]

    with pytest.raises(ModelError, match="private"):
        apply_seed(store, "alice", seed, dry_run=False)

    assert store.count() == 1


def test_view_includes_researcher_graph_rows_and_excludes_pollinate_bookkeeping(tmp_path):
    """Concepts and predicate-bearing relationships written directly by researchers join the model, while a
    published relationship row from another producer is not treated as an edge, even when it joins the same
    records by the same predicate."""
    root, store = make_workspace(tmp_path)
    concept = store.write_entry("concept", "Overflow metabolism\nAcetate secretion at high uptake.", "bob")
    question = store.write_entry("open_question", "Does acetate rise with feed?", "bob")
    authored = store.write_entry("relationship", "Acetate question is about overflow.", "bob",
                                 metadata=dict(source_id=question, target_id=concept, predicate="concerns"))
    store.publish("organization:test", [dict(output_id="membership", entry_type="relationship",
                                             content="bookkeeping", metadata=dict(
                                                 source_id=question, target_id=concept, predicate="concerns"))],
                  source_user="system")

    view = build_model_view(store, None, "bob")

    assert [item["name"] for item in view.concepts] == ["Overflow metabolism"]
    assert [(edge["source_id"], edge["predicate"], edge["target_id"]) for edge in view.edges] == [
        (question, "concerns", concept)]
    assert [(edge["entry_id"], edge["rationale"]) for edge in view.edges] == [
        (authored, "Acetate question is about overflow.")]


def test_view_hides_edges_whose_endpoints_the_viewer_cannot_see(tmp_path):
    """A shared researcher edge pointing at a peer's private record is hidden from everyone but that peer."""
    root, store = make_workspace(tmp_path)
    question = store.write_entry("open_question", "Is the titer drop real?", "alice")
    private = store.write_entry("finding", "Private titer.", "alice", share_scope="private")
    store.write_entry("relationship", "Bears on the question.", "alice",
                      metadata=dict(source_id=private, target_id=question, predicate="supports"))

    assert build_model_view(store, None, "bob").edges == ()
    assert len(build_model_view(store, None, "alice").edges) == 1


def test_objectives_are_read_from_current_configuration_without_copies(tmp_path):
    """The view shows configured objectives and the Markdown places them first; nothing is written."""
    root, store = make_workspace(tmp_path)
    config = make_project_config(tmp_path)

    view = build_model_view(store, config, "alice")
    markdown = model.render_model_markdown(view)

    assert [item["id"] for item in view.objectives] == [OBJECTIVES[0]["id"]]
    assert markdown.index("## Objectives") < markdown.index("## Concepts")
    assert OBJECTIVES[0]["outcome"] in markdown
    assert store.count() == 0


def test_views_are_deterministic_scoped_to_a_topic_and_flag_stale_support(tmp_path):
    """Rendering twice gives identical text; a topic view keeps only the focus and its neighbours; an edge
    whose endpoint went stale is labeled as needing reassessment rather than shown as current."""
    root, store = make_workspace(tmp_path)
    apply_seed(store, "alice", _seed(), dry_run=False)
    unrelated = store.write_entry("open_question", "Unrelated sampling question?", "bob")
    finding = store.write_entry("finding", "Yield fell at high feed.", "alice")
    store.write_entry("relationship", "Direct evidence.", "alice", metadata=dict(
        source_id=finding, target_id=_current(root, "yield-gap"), predicate="supports"))
    store.flag_stale(finding, "superseded by a corrected run", finding)

    view = build_model_view(store, None, "alice")
    topic = model.topic_view(view, _current(root, "yield-gap"))

    assert model.render_model_markdown(view) == model.render_model_markdown(build_model_view(store, None, "alice"))
    assert unrelated not in {item["entry_id"] for item in topic.questions}
    assert {item["entry_id"] for item in topic.concepts} == {_current(root, "feed-limitation")}
    stale_edge = next(edge for edge in topic.edges if edge["source_id"] == finding)
    assert stale_edge["needs_reassessment"] == [f"source record {finding} is stale"]
    assert "needs reassessment" in model.render_model_markdown(topic)


def test_model_read_tool_and_untyped_search_expose_the_seeded_model(tmp_path):
    """The get_scientific_model executor returns the model as JSON or Markdown and rejects an unknown format.
    Given a topic, both formats show its question, concept and link and leave out an unrelated question.
    Untyped search_findings and Project Memory also surface the seeded rows, Memory under the question's
    context ID."""
    from opal.tool_executors import build_tool_executors
    root, store = make_workspace(tmp_path)
    apply_seed(store, "alice", _seed(), dry_run=False)
    tools = build_tool_executors(store, data_dir="data", schema_dir="schemas",
                                 project_config=make_project_config(tmp_path))
    question, concept = _current(root, "yield-gap"), _current(root, "feed-limitation")
    unrelated = store.write_entry("open_question", "Which sampler was used?", "bob")

    as_json = json.loads(tools["get_scientific_model"](user_id="bob"))
    topic_json = json.loads(tools["get_scientific_model"](user_id="bob", topic=f"ctx:{question}"))
    as_markdown = tools["get_scientific_model"](user_id="bob", format="markdown", topic=f"ctx:{question}")
    invalid = json.loads(tools["get_scientific_model"](user_id="bob", format="html"))
    searched = json.loads(tools["search_findings"](user_id="bob", entry_type="", contains="feed"))
    memory = json.loads(tools["get_project_memory"](user_id="bob"))

    assert [item["name"] for item in as_json["concepts"]] == ["Feed limitation"]
    assert as_json["objectives"][0]["id"] == OBJECTIVES[0]["id"]
    assert {item["entry_id"] for item in as_json["questions"]} == {question, unrelated}
    assert [item["entry_id"] for item in topic_json["questions"]] == [question]
    assert [(edge["source_id"], edge["predicate"], edge["target_id"]) for edge in topic_json["edges"]] == [
        (question, "concerns", concept)]
    assert f"`ctx:{question}`" in as_markdown and "concerns →" in as_markdown
    assert f"`ctx:{concept}`" in as_markdown and unrelated not in as_markdown
    assert invalid["error"]["code"] == "invalid_format"
    assert {row["entry_type"] for row in searched} >= {"concept", "open_question"}
    assert f"ctx:{question}" in {record["context_id"] for record in memory["records"]}


def test_reapplying_a_seed_follows_a_renamed_existing_record(tmp_path):
    """After an approved rename of a researcher concept that the seed reuses, the same seed reapplies cleanly
    and links to the current replacement rather than failing on the stale original."""
    root, store = make_workspace(tmp_path)
    concept = store.write_entry("concept", "Overflow\nAcetate secretion.", "bob")
    seed = {"items": [
        {"ref": "overflow", "kind": "existing", "entry_id": concept, "basis": "explicit", "source_passages": ["p"]},
        {"ref": "q", "kind": "open_question", "content": "Does acetate rise?", "basis": "explicit", "source_passages": ["p"]},
        {"ref": "link", "kind": "relationship", "source": "q", "target": "overflow", "predicate": "concerns",
         "content": "About overflow.", "basis": "inferred", "source_passages": ["p"]},
    ]}
    apply_seed(store, "alice", seed, dry_run=False)
    _rename_through_reconciliation(store, root, concept, "Overflow metabolism\nAcetate secretion above a threshold.")

    again = apply_seed(store, "alice", seed, dry_run=False)

    current = _current(root, "overflow")
    assert again["status"] == "unchanged"
    assert current != concept and not store.get_entry(current).stale
    assert store.get_entry(_current(root, "link")).metadata["target_id"] == current


def test_a_seed_changing_a_concept_and_its_edge_leaves_one_current_edge(tmp_path):
    """When an amended seed changes both a concept and the rationale of its edge, approval publishes one
    replacement edge on the replacement concept; the edge is not also transferred."""
    root, store = make_workspace(tmp_path)
    apply_seed(store, "alice", _seed(), dry_run=False)
    amended = _seed(concept_text="Feed limitation\nRevised definition.", rationale="Revised rationale.")

    approve_run(store, root, apply_seed(store, "alice", amended, dry_run=False)["run_id"], "alice")

    edges = build_model_view(store, None, "alice").edges
    assert len(edges) == 1
    assert edges[0]["target_id"] == _current(root, "feed-limitation")
    assert edges[0]["rationale"].startswith("Revised rationale.")
