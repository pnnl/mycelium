"""Verify that workspace objectives retain the reviewed wording and its exact revision.

Publish local configurations to independent stores, then select current and historical
revisions after changes and restart. Browser presentation is exercised separately.
"""

from types import SimpleNamespace

import pytest
import yaml

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.optimization.science_demo_catalog import STUDY_OBJECTIVE, USERS, WORKSPACES, _write_configuration
from opal.optimization.science_workspace import OWNER, seed_study_decision
from opal.knowledge.workspace_objectives import (current_objectives, decision_objective, objective_revision,
                                       publish_configured_objectives)


pytestmark = pytest.mark.gate


def _configure(directory, workspace, rows):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "project.yaml"
    project = {"workspace_id": workspace, "objectives": rows}
    path.write_text(yaml.safe_dump(dict(project=project)))
    return ProjectConfig(str(directory))


def _publish(directory, store, rows, workspace="study"):
    config = _configure(directory, workspace, rows)
    publish_configured_objectives(store, workspace, config)
    return current_objectives(store, workspace, "member")


def test_revision_history_survives_retirement_restart_and_reactivation(tmp_path):
    """Retirement removes the current banner while exact old wording remains readable after reopening.

    Each of the four stored revisions keeps the configured wording and names the revision it replaced.
    """
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    first = dict(id="quality", outcome="Assess repeatability.")
    second = dict(first, outcome="Assess precision over time.")
    original, = _publish(tmp_path, store, [first])
    assert original["outcome"] == "Assess repeatability."
    snapshot = store.store_path.read_bytes()
    assert _publish(tmp_path, store, [first]) == [original]
    assert snapshot == store.store_path.read_bytes()
    revised, = _publish(tmp_path, store, [second])
    assert revised["revision"] != original["revision"] and revised["outcome"] == "Assess precision over time."
    assert _publish(tmp_path, store, []) == []
    reopened = KnowledgeStore(str(store.store_path))
    assert current_objectives(reopened, "study", "member") == []
    assert objective_revision(reopened, "study", "member", original["revision"]) == original
    restored, = _publish(tmp_path, reopened, [first])
    assert restored["revision"] not in {original["revision"], revised["revision"]}
    history = reopened.read_entries()
    assert [row.content for row in history] == [
        "Assess repeatability.", "Assess precision over time.", "Assess precision over time.", "Assess repeatability."]
    retired = history[2].entry_id
    assert [row.metadata["previous_revision"] for row in history] == [
        None, original["revision"], revised["revision"], retired]


def test_only_linked_objective_governs_a_decision(tmp_path):
    """Choices sort by priority and ID while only the recorded link selects a governing objective."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    rows = [dict(id=i, outcome=i, priority=p) for i, p in (("c", "low"), ("b", "high"), ("a", "high"))]
    choices = _publish(tmp_path, store, rows)
    identifier = store.write_entry("decision", "Review quality.", "member", metadata=dict(objective_id="c"))
    decision = store.get_entry(identifier)
    assert [o["id"] for o in choices] == ["a", "b", "c"]
    assert decision_objective(store, "study", "member", decision) == choices[-1]
    decision.metadata.clear()
    assert decision_objective(store, "study", "member", decision) is None


def test_same_logical_id_is_scoped_to_one_workspace(tmp_path):
    """A config cannot publish under another tenant, and revision IDs resolve only within their tenant."""
    first, second = (KnowledgeStore(str(tmp_path / key / "store.jsonl")) for key in ("a", "b"))
    spec = dict(id="quality", outcome="Review quality.")
    a, = _publish(tmp_path, first, [spec], "a")
    assert current_objectives(second, "b", "member") == []
    b, = _publish(tmp_path, second, [spec], "b")
    assert a["revision"] != b["revision"]
    assert objective_revision(first, "b", "member", a["revision"]) is None
    assert objective_revision(second, "b", "member", a["revision"]) is None
    with pytest.raises(ValueError, match="workspace_id"):
        publish_configured_objectives(first, "a", ProjectConfig(str(tmp_path)))


@pytest.mark.parametrize("bad", [None, {}, [{"id": "q", "outcome": []}],
                               [{"id": "x", "outcome": "One"}, {"id": "x", "outcome": "Two"}],
                               [{"id": "q", "outcome": "One", "success_criteria": "malformed"}]])
def test_incomplete_or_invalid_import_leaves_prior_revision_intact(tmp_path, bad):
    """Each malformed or missing declaration fails before the store changes."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    _publish(tmp_path, store, [dict(id="q", outcome="Current wording")])
    snapshot = store.store_path.read_bytes()
    config = _configure(tmp_path, "study", bad)
    with pytest.raises(ValueError):
        publish_configured_objectives(store, "study", config)
    del config.raw["project"]["objectives"]
    with pytest.raises(ValueError):
        publish_configured_objectives(store, "study", config)
    assert store.store_path.read_bytes() == snapshot


def test_an_inaccessible_revision_cannot_supply_wording(tmp_path):
    """Revoking the sole objective makes both its current and historical wording unavailable."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    row, = _publish(tmp_path, store, [dict(id="q", outcome="Visible wording")])
    store.update_entry_metadata(row["revision"], "revoked", True)
    assert current_objectives(store, "study", "member") == []
    assert objective_revision(store, "study", "member", row["revision"]) is None


@pytest.mark.parametrize("workspace", WORKSPACES)
def test_seed_preserves_the_demo_decision_and_only_links_a_governing_objective(tmp_path, workspace):
    """The primary decision links its published demo objective, while both roles keep their saved decision."""
    _write_configuration(tmp_path, workspace)
    config = ProjectConfig(str(tmp_path))
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    ctx = SimpleNamespace(workspace_id=workspace, store=store, project_config=config)
    publish_configured_objectives(store, workspace, config, origin="demo_manifest")
    seed_study_decision(ctx)
    decision = store.get_publication("science-demo:analysis-decision", "decision", source_user=OWNER)
    assert decision.metadata["selected_option"] == "pool"
    for viewer in USERS:
        fact = decision_objective(store, workspace, viewer, decision)
        if workspace == WORKSPACES[0]:
            assert (fact["id"], fact["origin"], fact["outcome"]) == (
                STUDY_OBJECTIVE["id"], "demo_manifest", STUDY_OBJECTIVE["outcome"])
        else:
            assert fact is None
    store.update_entry_metadata_fields(decision.entry_id, dict(decision_version=2, selected_option="stratify"))
    contents = store.store_path.read_bytes()
    seed_study_decision(ctx)
    assert store.store_path.read_bytes() == contents
