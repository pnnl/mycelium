"""Test contract: live write adapters populate typed reference metadata.

How: build the real tool executor write path over a temporary KnowledgeStore,
project config stub, and schema sidecar. The tests assert that dataset_refs
and entity_refs are candidate-grounded, explicit refs are preserved, and empty
refs are written as empty lists rather than omitted.

Out of scope: LLM recall over ambiguous prose; regression evals own that.
"""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.gate

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import build_tool_executors


class _ProjectConfig:
    @property
    def datasets(self):
        return {
            "proteomics_results": {
                "file": "example_results_protein_adjusted_pvalues.xlsx",
                "type": "proteomics_results",
                "description": "Protein abundance and differential-expression results.",
            },
            "phenotype_hplc": {
                "file": "HPLCData.xlsx",
                "type": "phenotype_measurements",
            },
        }


def _write_schema(schema_dir):
    schema_dir.mkdir()
    schema = {
        "file": "example_results_protein_adjusted_pvalues.xlsx",
        "sheets": [{
            "sheet": "Protein adjusted pvalues",
            "conditions": ["Glucose", "pCoumarate"],
            "timepoints": ["12 hr", "24 hr"],
            "feature_names_sample": ["SOD1", "CAT", "GPX1"],
            "sample_columns": [{"name": "Mean_KT 2440_Glucose_12 hr"}],
        }],
    }
    (schema_dir / "schema__proteomics.json").write_text(json.dumps(schema))


def _executors(tmp_path):
    schema_dir = tmp_path / "schemas"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_schema(schema_dir)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
        project_config=_ProjectConfig(),
    )
    return store, executors


def _stored_entry(store, result_json):
    entry_id = json.loads(result_json)["entry_id"]
    return store.get_entry(entry_id)


def test_store_write_populates_dataset_refs_from_project_config(tmp_path):
    """Writing a finding that names a configured dataset id stores that id in
    dataset_refs, which is the field Pollinate reads for overlap routing."""
    store, executors = _executors(tmp_path)

    result = executors["store_write"](
        entry_type="finding",
        content="Pathway enrichment on proteomics_results shows oxidative stress at 24 hr.",
        source_user="system",
    )

    entry = _stored_entry(store, result)
    assert entry.metadata["dataset_refs"] == ["proteomics_results"]
    dataset = store.get_entry(entry.derived_from[0])
    assert dataset.entry_type == "dataset"
    assert dataset.metadata["dataset_id"] == "proteomics_results"


def test_store_write_resolves_configured_file_stem_to_dataset_provenance(tmp_path):
    """A caller-supplied file stem creates lineage to its configured dataset."""
    store, executors = _executors(tmp_path)

    result = executors["store_write"](
        entry_type="finding",
        content="Differential analysis completed.",
        source_user="system",
        metadata_json=json.dumps({
            "dataset_refs": ["example_results_protein_adjusted_pvalues"],
        }),
    )

    finding = _stored_entry(store, result)
    dataset = store.get_entry(finding.derived_from[0])
    assert dataset.metadata["dataset_id"] == "proteomics_results"


def test_store_write_populates_entity_refs_from_schema_candidates(tmp_path):
    """Writing a statement that names five schema-supported entities stores
    exactly those names in entity_refs. HSP90, which the schema lacks, and the
    schema values the statement leaves out, such as GPX1, are not stored."""
    store, executors = _executors(tmp_path)

    result = executors["store_write"](
        entry_type="hypothesis",
        content="SOD1 and CAT, unlike HSP90, change in KT 2440 under Glucose at 12 hr.",
        source_user="jeff",
    )

    entry = _stored_entry(store, result)
    assert set(entry.metadata["entity_refs"]) == {"SOD1", "CAT", "KT 2440", "Glucose", "12 hr"}


def test_store_write_preserves_explicit_refs_and_defaults_empty_refs(tmp_path):
    """Explicit caller refs survive enrichment, and unsupported prose still
    gets empty reference keys so Pollinate can distinguish no match from a
    missing write-path contract."""
    store, executors = _executors(tmp_path)

    explicit = executors["store_write"](
        entry_type="finding",
        content="A manually curated result.",
        source_user="jeff",
        metadata_json=json.dumps({
            "dataset_refs": ["manual_dataset"],
            "entity_refs": ["MANUAL_ENTITY"],
        }),
    )
    empty = executors["store_write"](
        entry_type="observation",
        content="The trend is suggestive but not significant.",
        source_user="system",
    )

    explicit_entry = _stored_entry(store, explicit)
    empty_entry = _stored_entry(store, empty)
    assert explicit_entry.metadata["dataset_refs"] == ["manual_dataset"]
    assert explicit_entry.metadata["entity_refs"] == ["MANUAL_ENTITY"]
    assert empty_entry.metadata["dataset_refs"] == []
    assert empty_entry.metadata["entity_refs"] == []
