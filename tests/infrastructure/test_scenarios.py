"""Smoke tests for the scenario workspace snapshots.

For each of the three canonical scenarios:
  - load_scenario_workspace copies the snapshot into tmp_path
  - manifest + junctions parse
  - knowledge_store.jsonl loads through KnowledgeStore.read_entries without error
  - every derived_from reference resolves inside the store
  - rerunning seed.py produces a byte-identical JSONL (determinism check)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

from evals.scenarios import load_scenario_workspace
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.project_memory import build_project_memory_view


SCENARIOS = [
    "scenario_a_cross_omics_linkage",
    "scenario_b_contradiction",
    "scenario_c_accumulated_signal",
]

# The Project Memory records the chat evaluation asks about by ID. Each has an author and the measurement and condition
# it reports: the relevant interpretation, the wrong-condition distractor, the second topic and the notebook finding.
PROJECT_MEMORY_SUBJECTS = {
    "ctx:98000000-0000-4000-8000-000000000001": ("lummy", ("C16:0 ceramide", "nitrogen")),
    "ctx:98000000-0000-4000-8000-000000000002": ("lummy", ("triacylglycerol 52:2", "glucose-excess")),
    "ctx:98000000-0000-4000-8000-000000000003": ("jeff", ("catalase activity", "dissolved-oxygen oscillation")),
    "ctx:98000000-0000-4000-8000-000000000004": ("system", ("YALI0E34749g", "oscillation")),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_loads(name, tmp_path):
    scenario = load_scenario_workspace(name, tmp_path)
    assert scenario.workspace_root.is_dir()
    assert scenario.store_path.is_file()
    assert scenario.manifest["project"]["workspace_id"] == name
    assert "junctions" in scenario.junctions
    assert len(scenario.junctions["junctions"]) >= 4


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_store_readable(name, tmp_path):
    scenario = load_scenario_workspace(name, tmp_path)
    store = KnowledgeStore(str(scenario.store_path))
    entries = store.read_entries()
    assert len(entries) >= 4
    for entry in entries:
        assert entry.entry_id
        assert entry.entry_type
        assert entry.content.strip()
        assert entry.source_user.strip()
        assert entry.timestamp


@pytest.mark.parametrize("name", SCENARIOS)
def test_derived_from_references_resolve(name, tmp_path):
    scenario = load_scenario_workspace(name, tmp_path)
    store = KnowledgeStore(str(scenario.store_path))
    entries = store.read_entries()
    ids = {e.entry_id for e in entries}
    for entry in entries:
        for ref in entry.derived_from:
            assert ref in ids, (
                f"{name}: entry {entry.entry_id} has derived_from={ref!r} "
                f"which is not in the store"
            )


@pytest.mark.parametrize("name", SCENARIOS)
def test_seed_is_deterministic(name, tmp_path):
    """Re-running seed.py must produce byte-identical JSONL."""
    repo_root = Path(__file__).resolve().parents[2]
    seed_path = repo_root / "evals" / "scenarios" / name / "seed.py"
    committed = (repo_root / "evals" / "scenarios" / name / "knowledge_store.jsonl").read_bytes()

    # Run seed.py with output redirected into tmp_path so we don't clobber
    # the committed snapshot. Patch by copying seed.py and rewriting the
    # output path via a small wrapper.
    wrapper = tmp_path / "run_seed.py"
    wrapper.write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "from pathlib import Path\n"
        "import evals.scenarios._seed_utils as su\n"
        "_orig = su.write_jsonl\n"
        f"_out = Path({str(tmp_path / 'regen.jsonl')!r})\n"
        "su.write_jsonl = lambda entries, ns, _: _orig(entries, ns, _out)\n"
        f"runpy.run_path({str(seed_path)!r}, run_name='__main__')\n"
    )
    subprocess.run(
        [sys.executable, str(wrapper)],
        check=True,
        capture_output=True,
    )
    regenerated = (tmp_path / "regen.jsonl").read_bytes()
    assert regenerated == committed, (
        f"{name}: regenerated JSONL differs from committed snapshot. "
        f"Re-run `python evals/scenarios/{name}/seed.py` to refresh."
    )


def test_load_scenario_invalid_name(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_scenario_workspace("scenario_does_not_exist", tmp_path)


def test_context_evidence_scenario_has_declared_routing_and_notebook_seed(tmp_path):
    """The evidence scenario copies one entry that projects to its notebook route."""
    scenario = load_scenario_workspace("scenario_d_context_evidence", tmp_path)
    store = KnowledgeStore(str(scenario.store_path))
    entries = store.read_entries()
    store_before = scenario.store_path.read_bytes()

    assert len(entries) == 1
    entry = entries[0]
    context_id = f"ctx:{entry.entry_id}"
    memory_text = json.dumps(build_project_memory_view(store, "jeff"))
    notebook_path = scenario.workspace_root / entry.metadata["notebook_path"]
    notebook = json.loads(notebook_path.read_text())

    assert context_id in memory_text
    assert notebook["metadata"]["opal"]["finding_entry_id"] == entry.entry_id
    assert notebook["metadata"]["opal"]["executable"] is False
    subprocess.run(
        [sys.executable, str(scenario.workspace_root / "seed.py")],
        check=True,
        capture_output=True,
    )
    assert scenario.store_path.read_bytes() == store_before
    assert not (scenario.workspace_root / "project_memory.jsonl").exists()


def test_project_memory_scenario_has_declared_distractor_topics_and_evidence(tmp_path):
    """The four records the chat evaluation asks about keep their authors, and each reports only its own subject
    in both its routing summary and its full content. The one notebook names the finding that points to it and
    holds that finding's gene. Reseeding leaves the store's bytes unchanged."""
    scenario = load_scenario_workspace("scenario_e_project_memory", tmp_path)
    store = KnowledgeStore(str(scenario.store_path))
    entries = store.read_entries()
    store_before = scenario.store_path.read_bytes()

    context_ids = {f"ctx:{entry.entry_id}" for entry in entries}
    memory_records = build_project_memory_view(store, "jeff")["records"]
    memory_context_ids = {record["context_id"] for record in memory_records}
    evidence_entry = next(
        entry for entry in entries if entry.metadata.get("notebook_path")
    )
    notebook_text = (scenario.workspace_root / evidence_entry.metadata["notebook_path"]).read_text()

    assert len(entries) == 4
    assert context_ids == memory_context_ids == set(PROJECT_MEMORY_SUBJECTS)
    for record in memory_records:
        entry = store.get_entry(record["context_id"].removeprefix("ctx:"))
        author, subject = PROJECT_MEMORY_SUBJECTS[record["context_id"]]
        assert entry.source_user == author
        assert _subjects_named(record["summary"]) == _subjects_named(entry.content) == [subject]
    assert json.loads(notebook_text)["metadata"]["opal"]["finding_entry_id"] == evidence_entry.entry_id
    assert "YALI0E34749g" in notebook_text
    subprocess.run(
        [sys.executable, str(scenario.workspace_root / "seed.py")],
        check=True,
        capture_output=True,
    )
    assert scenario.store_path.read_bytes() == store_before
    assert not (scenario.workspace_root / "project_memory.jsonl").exists()


def _subjects_named(text: str) -> list[tuple[str, str]]:
    """The scenario's subjects whose measurement and condition both appear in the text."""
    subjects = [subject for _author, subject in PROJECT_MEMORY_SUBJECTS.values()]
    return [(measurement, condition) for measurement, condition in subjects
            if measurement in text and condition in text]
