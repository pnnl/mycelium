"""Test contract: deterministic analysis runs against the synthetic reference time courses.

How: materialize minimal schemas from the fixture's proteomics and lipidomics
column contracts, then exercise schema loading, PCA, differential abundance,
enrichment, and Knowledge Store provenance without an LLM. The fixture plants
40 proteins that rise in Pulsed and 30 lipids that fall in Treated, both
relative to Control.
Out of scope: semantic schema inference and biological interpretation.
"""

import json
import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.gate

from opal.knowledge_store import KnowledgeStore
from opal.data_sensemaker import load_schema
from opal.task_executor import (
    differential_abundance,
    pca_analysis,
    pathway_enrichment,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DATA = PROJECT_ROOT / "evals/capabilities/fixtures/public_reference_workspace/data"
PROTEOMICS = FIXTURE_DATA / "proteomics_timecourse.csv"
LIPIDOMICS = FIXTURE_DATA / "lipidomics_timecourse.csv"

_PROTEOMICS_SAMPLE = re.compile(
    r"^Run_(?P<replicate>\d+)_(?P<condition>Control|Treated|Pulsed)_"
    r"(?P<timepoint>\d+(?:\.\d+)?)$"
)
_LIPIDOMICS_SAMPLE = re.compile(
    r"^LIP_(?P<condition>Control|Treated|Pulsed)_(?P<timepoint>\d+)hr_"
    r"(?P<replicate>\d+)$"
)


def _sample_entry(column: str) -> dict[str, str] | None:
    match = _PROTEOMICS_SAMPLE.match(column) or _LIPIDOMICS_SAMPLE.match(column)
    if match is None:
        return None
    fields = match.groupdict()
    return {
        "name": column,
        "condition": fields["condition"],
        "timepoint": fields["timepoint"],
        "replicate": fields["replicate"],
    }


def _write_real_schema(file_path: Path, schema_dir: Path, feature_id: str) -> None:
    frame = pd.read_csv(file_path)
    sample_columns = [
        entry
        for column in frame.columns
        if (entry := _sample_entry(str(column))) is not None
    ]
    sample_names = [entry["name"] for entry in sample_columns]
    annotations = [column for column in frame.columns if column not in sample_names]
    annotations.remove(feature_id)
    numeric = frame[sample_names].apply(pd.to_numeric, errors="coerce")
    conditions = sorted({entry["condition"] for entry in sample_columns})
    timepoints = sorted(
        {entry["timepoint"] for entry in sample_columns},
        key=float,
    )
    sheet = {
        "sheet": "default",
        "status": "ok",
        "n_features": len(frame),
        "n_samples": len(sample_columns),
        "conditions": conditions,
        "n_conditions": len(conditions),
        "timepoints": timepoints,
        "n_timepoints": len(timepoints),
        "sample_columns": sample_columns,
        "annotation_columns": annotations,
        "feature_id_column": feature_id,
        "feature_index_name": feature_id,
        "value_range": [
            float(numeric.min().min()),
            float(numeric.max().max()),
        ],
    }
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    schema = {
        "file": file_path.name,
        "source_sha256": digest,
        "sheets": [sheet],
    }
    target = schema_dir / f"schema__{file_path.stem}.json"
    target.write_text(json.dumps(schema))


@pytest.fixture(scope="session")
def real_schema_dir(tmp_path_factory) -> str:
    """Build deterministic schemas for the two synthetic time-course fixtures."""
    assert PROTEOMICS.exists(), f"Missing fixture: {PROTEOMICS}"
    assert LIPIDOMICS.exists(), f"Missing fixture: {LIPIDOMICS}"
    schema_dir = tmp_path_factory.mktemp("reference-schemas")
    _write_real_schema(PROTEOMICS, schema_dir, "id")
    _write_real_schema(LIPIDOMICS, schema_dir, "Metabolite name")
    return str(schema_dir)


# ── Query: "What does the proteomics data contain?" ──

def test_schema_proteomics_clean(real_schema_dir):
    """The fixture schema finds all 300 proteins and 54 abundance samples, and
    a maximum below 50 confirms that the molecular-weight annotation column
    (values in the tens of thousands) did not enter the matrix.
    """
    schema = load_schema(str(PROTEOMICS), data_dir=real_schema_dir)
    sheet = schema["sheets"][0]

    assert sheet["n_features"] == 300
    assert sheet["n_samples"] == 54
    assert sheet["n_conditions"] == 3
    assert sheet["value_range"][1] < 50, (
        f"Max value {sheet['value_range'][1]} too high — annotation leakage"
    )


def test_schema_proteomics_stored(tmp_path, real_schema_dir):
    """Schema can be stored as a knowledge store entry."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    schema = load_schema(str(PROTEOMICS), data_dir=real_schema_dir)

    entry_id = store.write_entry(
        entry_type="dataset",
        content=f"Proteomics: {schema['sheets'][0]['n_features']} proteins, "
                f"{schema['sheets'][0]['n_samples']} samples, "
                f"conditions: {schema['sheets'][0]['conditions']}",
        source_user="analyst",
        metadata={"file_path": str(PROTEOMICS), "omics_type": "proteomics"},
    )

    entry = store.get_entry(entry_id)
    assert entry.entry_type == "dataset"
    assert "proteins" in entry.content


def test_schema_lipidomics_clean(real_schema_dir):
    """The fixture schema identifies all 120 lipids and 54 samples across the
    Control, Treated, and Pulsed conditions.
    """
    schema = load_schema(str(LIPIDOMICS), data_dir=real_schema_dir)
    sheet = schema["sheets"][0]

    assert sheet["n_features"] == 120
    assert sheet["n_samples"] == 54
    assert sheet["n_conditions"] == 3


# ── Query: "Run a PCA. How do samples group?" ──

def test_pca_proteomics_separation(real_schema_dir):
    """PCA on the fixture proteomics returns every sample with its condition."""
    result = pca_analysis(str(PROTEOMICS), schema_dir=real_schema_dir)

    assert result["n_samples"] == 54
    assert result["total_variance_explained"] > 0.05

    conditions = set(s["condition"] for s in result["samples"])
    assert conditions == {"Control", "Treated", "Pulsed"}


def test_pca_stored_with_provenance(tmp_path, real_schema_dir):
    """PCA finding stored with derived_from linking to dataset entry."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))

    dataset_id = store.write_entry(
        "dataset",
        "proteomics uploaded",
        "analyst",
        metadata={"file_path": str(PROTEOMICS)},
    )

    result = pca_analysis(str(PROTEOMICS), schema_dir=real_schema_dir)

    finding_id = store.write_entry(
        "finding",
        f"PCA: {result['total_variance_explained']:.1%} variance explained. "
        f"{result['n_samples']} samples across {len(set(s['condition'] for s in result['samples']))} conditions.",
        "system",
        derived_from=[dataset_id],
    )

    finding = store.get_entry(finding_id)
    assert dataset_id in finding.derived_from


# ── Query: "What's different between Control and Pulsed?" ──

def test_differential_control_vs_pulsed(real_schema_dir):
    """Differential abundance ranks all 300 proteins, and the 40 planted
    responders (about +2 log2 in Pulsed) are significant."""
    results = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )

    assert len(results) == 300

    top = results[0]
    assert "feature" in top
    assert "log2_fold_change" in top
    assert "p_value" in top
    assert top["p_value"] <= results[-1]["p_value"]

    for r in results[:50]:
        assert -10 < r["log2_fold_change"] < 10, (
            f"Unreasonable fold change {r['log2_fold_change']} for {r['feature']}"
        )

    sig_count = sum(1 for r in results if r["significant_005"])
    assert sig_count >= 40


def test_differential_stored_as_finding(tmp_path, real_schema_dir):
    """Differential finding stored with correct provenance chain."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))

    dataset_id = store.write_entry("dataset", "proteomics", "analyst")
    results = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )

    sig_proteins = [r["feature"] for r in results if r["significant_005"]]
    finding_id = store.write_entry(
        "finding",
        f"{len(sig_proteins)} significant proteins between Control and Pulsed. "
        f"Top: {results[0]['feature']} (log2FC={results[0]['log2_fold_change']}, p={results[0]['p_value']})",
        "system",
        derived_from=[dataset_id],
        metadata={"n_significant": len(sig_proteins)},
    )

    finding = store.get_entry(finding_id)
    assert dataset_id in finding.derived_from


# ── Query: "What pathways are enriched in those proteins?" ──

def test_enrichment_on_differential_proteins(real_schema_dir):
    """Full chain: differential → significant proteins → enrichment, where the
    planted responders all carry the stress-response GO term."""
    diff_results = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )
    sig_proteins = [r["feature"] for r in diff_results if r["significant_005"]]

    assert sig_proteins, "Fixture proteomics differential produced no significant proteins"

    results = pathway_enrichment(
        sig_proteins[:100], str(PROTEOMICS), "goName", schema_dir=real_schema_dir,
    )

    assert results[0]["term"] in {"stress response", "protein folding"}


def test_enrichment_chained_stored(tmp_path, real_schema_dir):
    """Full provenance chain: dataset → differential → enrichment."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))

    dataset_id = store.write_entry("dataset", "proteomics", "analyst")

    diff = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )
    sig = [r["feature"] for r in diff if r["significant_005"]]
    assert sig, "Fixture proteomics differential produced no significant proteins"
    diff_id = store.write_entry("finding", f"{len(sig)} significant", "system",
                                 derived_from=[dataset_id])

    enrich = pathway_enrichment(
        sig[:100], str(PROTEOMICS), "goName", schema_dir=real_schema_dir,
    )
    enrich_id = store.write_entry(
        "finding",
        f"Top: {enrich[0]['term']}" if enrich else "No enrichment",
        "system",
        derived_from=[diff_id],
    )

    enrich_entry = store.get_entry(enrich_id)
    assert diff_id in enrich_entry.derived_from

    diff_entry = store.get_entry(diff_id)
    assert dataset_id in diff_entry.derived_from


# ── Query: "What about Treated vs Control?" ──

def test_differential_lipidomics_treated(real_schema_dir):
    """Lipidomics differential ranks all 120 lipids, and the 30 planted lipids
    that fall in Treated come out with negative fold changes."""
    results = differential_abundance(
        str(LIPIDOMICS), "Control", "Treated", schema_dir=real_schema_dir,
    )
    significant = [r for r in results if r["significant_005"]]

    assert len(results) == 120
    assert len(significant) >= 30
    assert all(r["log2_fold_change"] < 0 for r in significant[:30])


# ── Full session store state ──

def test_full_session_store_state(tmp_path, real_schema_dir):
    """After schema + PCA + differential + enrichment, store has correct chain."""
    store = KnowledgeStore(str(tmp_path / "store.jsonl"))

    # Turn 1: record dataset
    schema = load_schema(str(PROTEOMICS), data_dir=real_schema_dir)
    ds_id = store.write_entry("dataset", json.dumps({"n_features": schema["sheets"][0]["n_features"]}), "analyst")

    # Turn 2: PCA
    pca_result = pca_analysis(str(PROTEOMICS), schema_dir=real_schema_dir)
    pca_id = store.write_entry("finding", f"PCA: {pca_result['total_variance_explained']:.1%}",
                                "system", derived_from=[ds_id])

    # Turn 3: differential
    diff = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )
    sig = [r["feature"] for r in diff if r["significant_005"]]
    assert sig, "Fixture proteomics differential produced no significant proteins"
    diff_id = store.write_entry("finding", f"{len(sig)} significant", "system",
                                 derived_from=[ds_id])

    # Turn 4: enrichment
    enrich = pathway_enrichment(
        sig[:100], str(PROTEOMICS), "goName", schema_dir=real_schema_dir,
    )
    store.write_entry(
        "finding",
        f"Top: {enrich[0]['term']}" if enrich else "none",
        "system",
        derived_from=[diff_id],
    )

    all_entries = store.read_entries()
    assert len(all_entries) >= 4

    findings = store.read_entries(entry_type="finding")
    assert len(findings) >= 3
    for f in findings:
        assert len(f.derived_from) > 0
