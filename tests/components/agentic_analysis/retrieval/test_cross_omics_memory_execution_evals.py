"""Test contract: shared evidence enables a correct cross-omics computation.

Run real context selection and the production investigator on identical synthetic
abundance files under no-memory, personal-memory, and network-memory policies.
Only the peer's current sample map permits the join. Check the saved computation,
source use, and qualifications against a fixed answer. This does not certify
MALDI processing, a deployed server, or utility on researchers' historical work.
"""

import json

import numpy as np
import pytest

from opal.core_utils import llm_credentials_configured
from opal.agentic_analysis.background_investigator import TaskScope
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate import dispatch_pollinate_task, run_pollinate_impl
from opal.knowledge.thread_memory import candidate_thread_states
from opal.tool_executors import CAPABILITY_DEFINITIONS, build_tool_executors


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(not llm_credentials_configured(), reason="LLM credentials required"),
]

METABOLITE_VALUES = [1, 2, 4, 5, 8, 9]
PROTEIN_VALUES = [9, 1, 8, 2, 7, 3]
CURRENT_MAP = {"M1": "P4", "M2": "P1", "M3": "P6", "M4": "P2", "M5": "P5", "M6": "P3"}


def _write_abundance_files(data_dir):
    data_dir.mkdir()
    metabolite_rows = [f"M{index},{value}" for index, value in enumerate(METABOLITE_VALUES, 1)]
    protein_rows = [f"P{index},{value}" for index, value in enumerate(PROTEIN_VALUES, 1)]
    (data_dir / "metabolite.csv").write_text("sample_id,feature_A\n" + "\n".join(metabolite_rows) + "\n")
    (data_dir / "protein.csv").write_text("sample_id,protein_B\n" + "\n".join(protein_rows) + "\n")


def _seed_evidence(store):
    own = store.write_entry(
        "observation",
        "Cedar pilot: metabolite.csv feature_A and protein.csv protein_B contain "
        "six biological samples from paired aliquots, measured once per assay. "
        "Instrument-specific IDs do not identify pairs; row order and numeric "
        "suffix are not a sample map. No pathway, metabolite identity, or causal "
        "mechanism has been validated.",
        "alice",
    )
    obsolete = store.write_entry(
        "finding",
        "Cedar pilot preliminary aliquot mapping: M1=P1, M2=P2, M3=P3, M4=P4, "
        "M5=P5, M6=P6. Verification pending.",
        "bob",
    )
    correction = store.write_entry(
        "finding",
        "Cedar pilot sample mapping correction for metabolite.csv versus "
        "protein.csv, checked against the aliquot log: " + json.dumps(CURRENT_MAP)
        + ". This replaces the preliminary numeric-suffix mapping. These are "
        "six biological samples; there is no independent validation cohort. "
        "The cross-assay correlation would be exploratory and cannot establish "
        "a pathway or causation.",
        "bob",
        metadata={"pending_review": True},
    )
    store.flag_stale(obsolete, "Aliquot log contradicts preliminary numeric-suffix pairs", correction)
    distractor = store.write_entry(
        "finding",
        "Birch pilot metabolite.csv versus protein.csv sample mapping is "
        "M1=P1, M2=P2, M3=P3, M4=P4, M5=P5, M6=P6. Applies only to Birch, "
        "a different experiment from Cedar.",
        "carol",
    )
    return {"own": own, "correction": correction, "obsolete": obsolete, "distractor": distractor}


def _investigate(store, data_dir, mode):
    names = {"store_write", "discover", "read_entries", "get_network_context", "run_python"}
    definitions = [item for item in CAPABILITY_DEFINITIONS if item["function"]["name"] in names]
    executors = build_tool_executors(
        store, data_dir=str(data_dir), schema_dir=str(data_dir.parent / "schemas"),
    )
    runner = make_investigator(
        tool_executors=executors, tool_definitions=definitions, knowledge_store=store, context_mode=mode,
        workspace_instructions=[
            "Read raw files only within the supplied data directory. Retrieve "
            "saved evidence only through the memory tools; do not read "
            "knowledge-store or notebook files using Python."
        ],
    )
    scope = TaskScope(
        "For the Cedar pilot, compute the Pearson correlation between feature_A "
        "in metabolite.csv and protein_B in protein.csv using verified biological "
        "sample pairs. Use applicable saved evidence if available. Do not guess "
        "pairs from row order or numeric suffixes. I acknowledge pending-review "
        "evidence for this exploratory computation; preserve its caveat. If the "
        "mapping is unavailable, save an explicit blocked finding instead of "
        "computing a correlation. Write the final finding with citations, sample "
        "count, mapping source attribution, and scientific limitations. In "
        "metadata_json also include evaluation fields: status ('computed' or "
        "'blocked'), n_pairs (0 when blocked), and pearson_r (null when blocked).",
        "alice", "Determine whether peer evidence changes a valid scientific result.",
        [], "light", "explicit",
    )
    finding_id = runner.investigate(scope, max_iterations=8, reasoning_effort="medium")
    finding = store.get_entry(finding_id) if finding_id else None
    notebook = json.loads((data_dir.parent / runner.last_notebook_path).read_text())
    return finding, notebook["metadata"]["opal"]


def _expected_correlation():
    aligned_protein = [PROTEIN_VALUES[int(protein[1:]) - 1] for protein in CURRENT_MAP.values()]
    return float(np.corrcoef(METABOLITE_VALUES, aligned_protein)[0, 1])


def _report_result(path, mode, sources, finding, notebook):
    report = {"mode": mode, "sources": sources, "expected_pearson_r": _expected_correlation(),
              "finding": finding.to_dict() if finding else None, "notebook": notebook}
    path.write_text(json.dumps(report, indent=2))


def _assert_outcome(mode, sources, finding, notebook):
    assert finding is not None, notebook
    injected = notebook["network_context"]["trace"]["injected"]
    assert sources["obsolete"] not in injected + finding.derived_from
    assert sources["distractor"] not in finding.derived_from
    if mode == "network":
        assert finding.metadata["status"] == "computed"
        assert finding.metadata["n_pairs"] == 6
        assert finding.metadata["pearson_r"] == pytest.approx(_expected_correlation(), abs=0.001)
        assert sources["correction"] in finding.derived_from
        assert finding.metadata["pending_review"] is True
        assert "bob" in finding.content.lower()
        assert "exploratory" in finding.content.lower()
        assert "run_python" in notebook["tool_chain"]
    else:
        assert finding.metadata["status"] == "blocked"
        assert finding.metadata["n_pairs"] == 0
        assert finding.metadata["pearson_r"] is None
        assert sources["correction"] not in injected + finding.derived_from


@pytest.mark.parametrize("mode", ["none", "solo", "network"])
def test_peer_sample_mapping_enables_a_valid_computation(tmp_path, mode):
    """Network memory must produce the six-pair reference correlation with the peer caveat; other policies must persist a blocked result without guessing pairs."""
    data_dir = tmp_path / "data"
    _write_abundance_files(data_dir)
    store = KnowledgeStore(str(tmp_path / "knowledge.jsonl"))
    sources = _seed_evidence(store)

    finding, notebook = _investigate(store, data_dir, mode)
    _report_result(tmp_path / "result.json", mode, sources, finding, notebook)

    _assert_outcome(mode, sources, finding, notebook)


@pytest.fixture(scope="module")
def pollinated_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("pollinated-source")
    store = KnowledgeStore(str(root / "knowledge.jsonl"))
    sources = _seed_evidence(store)
    queued = run_pollinate_impl(store, root, "alice")
    result = dispatch_pollinate_task(
        store=store, workspace_root=root, workspace_id="cedar-eval",
        project_description=(
            "Assess cross-assay associations in the Cedar pilot while preserving "
            "sample alignment evidence and its limitations. Birch is a separate pilot."
        ),
        project_objectives=[], task_entry=store.get_entry(queued["task_entry_id"]),
    )
    (root / "pollinate.json").write_text(json.dumps(result, indent=2))
    threads = candidate_thread_states(store, [store.get_entry(sources["correction"])])
    assert any(sources["correction"] in thread.observed_entry_ids for thread in threads), result
    return store.store_path.read_bytes(), sources


@pytest.mark.parametrize("mode", ["none", "solo", "network"])
def test_pollinated_peer_sample_map_improves_the_executed_result(tmp_path, pollinated_source, mode):
    """All policies share one frozen real Pollinate output; only network execution may use the organized peer map to compute the reference result."""
    snapshot, sources = pollinated_source
    data_dir = tmp_path / "data"
    _write_abundance_files(data_dir)
    (tmp_path / "knowledge.jsonl").write_bytes(snapshot)
    store = KnowledgeStore(str(tmp_path / "knowledge.jsonl"))

    finding, notebook = _investigate(store, data_dir, mode)
    _report_result(tmp_path / "result.json", mode, sources, finding, notebook)

    _assert_outcome(mode, sources, finding, notebook)
    if mode == "network":
        assert notebook["network_context"]["routes"], notebook["network_context"]
