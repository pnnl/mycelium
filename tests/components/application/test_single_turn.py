"""Test contract: deterministic analysis runs against the synthetic reference time courses.

How: materialize minimal schemas from the fixture's proteomics and lipidomics
column contracts, then exercise schema loading, PCA, differential abundance,
enrichment, and Knowledge Store provenance without an LLM. The fixture plants
40 proteins that rise in Pulsed and 30 lipids that fall in Treated, both
relative to Control. Expected statistics are recomputed from the CSV columns
with textbook formulas.
Out of scope: semantic schema inference and biological interpretation.
"""

import json
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytestmark = pytest.mark.gate

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.agentic_analysis.data_sensemaker import load_schema
from opal.agentic_analysis.task_executor import (
    differential_abundance,
    pca_analysis,
    pathway_enrichment,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DATA = PROJECT_ROOT / "evals/capabilities/fixtures/public_reference_workspace/data"
PROTEOMICS = FIXTURE_DATA / "proteomics_timecourse.csv"
LIPIDOMICS = FIXTURE_DATA / "lipidomics_timecourse.csv"
PLANTED_PROTEINS = {f"PROT{number:04d}" for number in range(1, 41)}
PLANTED_LIPIDS = {f"Lipid {number:03d}" for number in range(1, 31)}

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


def _sample_values(file_path: Path, feature_id: str) -> pd.DataFrame:
    """Read the abundance columns by name, so expected values do not pass through the analysis code."""
    frame = pd.read_csv(file_path, index_col=feature_id)
    return frame[[column for column in frame.columns if _sample_entry(column)]]


def _condition_values(values: pd.DataFrame, condition: str) -> pd.DataFrame:
    return values[[column for column in values.columns if _sample_entry(column)["condition"] == condition]]


def _welch_reference(control: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Apply Welch's unequal-variance formula to every feature. A positive change means higher than control."""
    mean_a, mean_b = control.mean(axis=1), other.mean(axis=1)
    change = mean_b - mean_a
    control_error = control.var(axis=1) / control.shape[1]
    other_error = other.var(axis=1) / other.shape[1]
    error = control_error + other_error
    freedom = error**2 / (
        control_error**2 / (control.shape[1] - 1) + other_error**2 / (other.shape[1] - 1)
    )
    p_value = 2 * stats.t.sf(abs(change) / np.sqrt(error), freedom)
    return pd.DataFrame({"mean_a": mean_a, "mean_b": mean_b, "log2_fold_change": change, "p_value": p_value})


def _assert_matches_reference(results: list[dict], reference: pd.DataFrame) -> None:
    """Require one result per feature, ranked by p-value, with the reference statistics up to rounding."""
    reported = pd.DataFrame(results).set_index("feature")
    assert sorted(reported.index) == sorted(reference.index)
    assert reported["p_value"].is_monotonic_increasing
    assert list(reported["rank"]) == list(range(1, len(reference) + 1))
    largest_error = abs(reported[reference.columns] - reference).max()
    assert largest_error[["mean_a", "mean_b", "log2_fold_change"]].max() <= 1e-4
    assert largest_error["p_value"] <= 1e-6
    assert (reported["significant_005"] == (reported["p_value"] < 0.05)).all()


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
    """A dataset entry reopened from disk keeps the counts, conditions, author and file metadata it was given."""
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

    entry = KnowledgeStore(str(tmp_path / "store.jsonl")).get_entry(entry_id)
    assert (entry.entry_type, entry.source_user) == ("dataset", "analyst")
    assert entry.content == (
        "Proteomics: 300 proteins, 54 samples, conditions: ['Control', 'Pulsed', 'Treated']"
    )
    assert entry.metadata.get("file_path") == str(PROTEOMICS)
    assert entry.metadata.get("omics_type") == "proteomics"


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
    """PCA labels each of the 54 samples from its own column. Scores and explained variance match a singular
    value decomposition of the standardized CSV values, and the planted Pulsed shift separates on the first
    component. The sign of a component is arbitrary, so each one is aligned before comparison.
    """
    values = _sample_values(PROTEOMICS, "id").T
    scaled = (values - values.mean()) / values.std(ddof=0)
    left, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    variance = singular**2 / (singular**2).sum()

    result = pca_analysis(str(PROTEOMICS), schema_dir=real_schema_dir)
    samples = pd.DataFrame(result["samples"]).set_index("sample_id")

    assert result["n_samples"] == len(samples) == 54
    assert result["explained_variance_ratio"] == pytest.approx(variance[:2], abs=1e-4)
    assert result["total_variance_explained"] == pytest.approx(variance[:2].sum(), abs=1e-4)
    for name in values.index:
        expected = _sample_entry(name)
        assert (samples.loc[name, "condition"], samples.loc[name, "timepoint"]) == (
            expected["condition"], expected["timepoint"]
        )
    for component, label in enumerate(("PC1", "PC2")):
        expected_scores = left[:, component] * singular[component]
        scores = samples.loc[values.index, label].to_numpy()
        sign = np.sign(scores @ expected_scores)
        assert scores == pytest.approx(sign * expected_scores, abs=1e-3)
    pulsed = samples["condition"] == "Pulsed"
    assert (samples["PC1"][pulsed].min() > samples["PC1"][~pulsed].max()
            or samples["PC1"][pulsed].max() < samples["PC1"][~pulsed].min())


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
    """Differential abundance ranks all 300 proteins with the fold change and Welch p-value of their own row.
    The 40 planted responders (about +2 log2 in Pulsed) take the first 40 ranks and are significant.
    """
    values = _sample_values(PROTEOMICS, "id")
    reference = _welch_reference(_condition_values(values, "Control"), _condition_values(values, "Pulsed"))

    results = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )

    assert len(results) == 300
    _assert_matches_reference(results, reference)
    assert {r["feature"] for r in results[:40]} == PLANTED_PROTEINS
    assert all(r["significant_005"] and r["log2_fold_change"] > 1 for r in results[:40])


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
    planted responders all carry the stress-response and protein-folding GO terms.
    Every term's counts come from the annotation column, and its p-value is the
    chance of drawing at least that many carriers from the 300 proteins.
    """
    diff_results = differential_abundance(
        str(PROTEOMICS), "Control", "Pulsed", schema_dir=real_schema_dir,
    )
    sig_proteins = [r["feature"] for r in diff_results if r["significant_005"]]

    assert sig_proteins, "Fixture proteomics differential produced no significant proteins"

    selected = sig_proteins[:100]
    results = pathway_enrichment(
        selected, str(PROTEOMICS), "goName", schema_dir=real_schema_dir,
    )

    annotations = pd.read_csv(PROTEOMICS, index_col="id")["goName"].str.split("; ")
    assert {r["term"] for r in results[:2]} == {"stress response", "protein folding"}
    assert sorted(r["term"] for r in results) == sorted(set(annotations.loc[selected].explode()))
    for r in results:
        carriers = {protein for protein, terms in annotations.items() if r["term"] in terms}
        hits = len(carriers.intersection(selected))
        assert (r["count_in_hits"], r["count_in_background"]) == (hits, len(carriers))
        assert (r["hit_size"], r["background_size"]) == (len(selected), 300)
        chance = stats.hypergeom.sf(hits - 1, 300, len(carriers), len(selected))
        assert r["p_value"] == pytest.approx(chance, abs=1e-6)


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
    """Lipidomics differential ranks all 120 lipids with the fold change and Welch p-value of their own row.
    The 30 planted lipids (about -1.5 log2 in Treated) take the first 30 ranks, all significantly lower.
    """
    values = _sample_values(LIPIDOMICS, "Metabolite name")
    reference = _welch_reference(_condition_values(values, "Control"), _condition_values(values, "Treated"))

    results = differential_abundance(
        str(LIPIDOMICS), "Control", "Treated", schema_dir=real_schema_dir,
    )

    assert len(results) == 120
    _assert_matches_reference(results, reference)
    assert {r["feature"] for r in results[:30]} == PLANTED_LIPIDS
    assert all(r["significant_005"] and r["log2_fold_change"] < 0 for r in results[:30])


# ── Full session store state ──

def test_full_session_store_state(tmp_path, real_schema_dir):
    """A session's dataset, PCA, differential and enrichment records reopen as exactly four entries. The first
    two findings cite the dataset, and the enrichment cites the differential finding it came from.
    """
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
    enrich_id = store.write_entry(
        "finding",
        f"Top: {enrich[0]['term']}" if enrich else "none",
        "system",
        derived_from=[diff_id],
    )

    reopened = KnowledgeStore(str(tmp_path / "store.jsonl"))
    all_entries = reopened.read_entries()
    findings = reopened.read_entries(entry_type="finding")

    assert len(all_entries) == 4
    assert sorted(f.entry_id for f in findings) == sorted([pca_id, diff_id, enrich_id])
    assert {entry.entry_id: entry.derived_from for entry in all_entries} == {
        ds_id: [],
        pca_id: [ds_id],
        diff_id: [ds_id],
        enrich_id: [diff_id],
    }
