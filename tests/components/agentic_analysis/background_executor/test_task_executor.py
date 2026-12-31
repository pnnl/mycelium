"""Test contract: the five scientific analysis primitives in
opal.agentic_analysis.task_executor — differential_abundance, pca_analysis,
pathway_enrichment, temporal_clustering, cross_omics_correlation — each
returns correct results when called against a synthetic CSV plus a hand-
crafted schema that declares condition / timepoint / replicate per sample.
load_matrix_with_metadata is exercised under each tool to confirm it
reads the schema (not pattern-matched column names) and excludes
annotation columns from the data matrix. The cross-tool contract test at
the bottom asserts that the feature IDs emitted by differential_abundance
round-trip back into pathway_enrichment for the same file — a real bug
in this contract was caught here once and would re-surface silently
without this guard.

How: each fixture builds a small synthetic DataFrame with a known signal
(e.g. ten features upregulated under Oscillation), writes it to tmp_path
as a CSV, and writes a matching schema__<name>.json next to it. Tests
then call the production analysis function with that file path plus
schema_dir=tmp_path.

Out of scope: LLM-driven schema inference itself (covered under
data_ingest/test_schema_semantics.py); multi-sheet resolution (covered
under data_ingest/test_sheet_resolution.py).
"""

import os
import sys
import json
import math
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.gate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from opal.agentic_analysis.task_executor import (
    SheetResolutionError,
    differential_abundance,
    pca_analysis,
    pathway_enrichment,
    temporal_clustering,
    cross_omics_correlation,
    load_matrix_with_metadata,
)


CONDITION_MAP = {"Ctrl": "Control", "Low": "Low_nitrogen", "Osc": "Oscillation"}


def _parse_corpus_col(col: str) -> dict:
    """Parse a PPI_Ylip_<Cond>_<TP>hr_<Rep> name into {name, condition, timepoint, replicate}.
    Used only by test fixtures to build ground-truth schemas."""
    parts = col.split("_")
    return {
        "name": col,
        "condition": CONDITION_MAP[parts[2]],
        "timepoint": parts[3].replace("hr", ""),
        "replicate": parts[4],
    }


def _write_schema(csv_path: str, schema_dir: str, df: pd.DataFrame, annotation_cols: list[str]):
    """Write a hand-crafted schema__<name>.json for a synthetic CSV. Samples are
    listed in the reverse of file order, so pairing the two by position
    mislabels them."""
    sample_cols = [c for c in df.columns if c not in annotation_cols]
    sample_entries = [_parse_corpus_col(c) for c in reversed(sample_cols)]
    data_matrix = df[sample_cols]
    conditions = sorted({s["condition"] for s in sample_entries})
    timepoints = sorted({s["timepoint"] for s in sample_entries}, key=float)

    sheet = {
        "sheet": "default",
        "status": "ok",
        "n_features": int(df.shape[0]),
        "n_samples": len(sample_cols),
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "conditions": conditions,
        "n_conditions": len(conditions),
        "timepoints": timepoints,
        "n_timepoints": len(timepoints),
        "annotation_columns": annotation_cols,
        "n_annotation_columns": len(annotation_cols),
        "sample_columns": sample_entries,
        "feature_index_name": df.index.name or "(row index)",
        "feature_names_sample": df.index[:5].tolist(),
        "value_range": [
            round(float(data_matrix.min().min()), 4),
            round(float(data_matrix.max().max()), 4),
        ],
        "na_count": int(data_matrix.isna().sum().sum()),
    }
    schema = {
        "file": os.path.basename(csv_path),
        "file_path": os.path.abspath(csv_path),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "file_type": "csv",
        "sheets": [sheet],
        "n_sheets_with_data": 1,
        "total_features": sheet["n_features"],
        "total_samples": sheet["n_samples"],
    }
    schema_path = os.path.join(schema_dir, f"schema__{os.path.splitext(os.path.basename(csv_path))[0]}.json")
    with open(schema_path, "w") as f:
        json.dump(schema, f)


@pytest.fixture
def synthetic_omics(tmp_path):
    """100 features, 3 conditions, 3 timepoints, 3 replicates.
    First 10 features are upregulated in Oscillation by +3 (log2 scale)."""
    np.random.seed(42)
    cols = []
    for cond in ("Ctrl", "Low", "Osc"):
        for tp in ("3", "24", "72"):
            for rep in range(3):
                cols.append(f"PPI_Ylip_{cond}_{tp}hr_{rep:02d}")

    data = np.random.normal(20, 3, (100, len(cols)))
    for i in range(10):
        osc_cols = [j for j, c in enumerate(cols) if "_Osc_" in c]
        data[i, osc_cols] += 3

    df = pd.DataFrame(data, index=[f"Protein_{i:04d}" for i in range(100)], columns=cols)
    df.index.name = "protein_id"
    path = str(tmp_path / "synthetic.csv")
    df.to_csv(path)
    _write_schema(path, str(tmp_path), df, annotation_cols=[])
    return path


@pytest.fixture
def synthetic_annotated(tmp_path):
    """50 features with a string annotation column. First 10 are 'fatty acid
    biosynthesis'. The next 10, 'TCA cycle', are the only ones raised in
    Oscillation, by 20 noise SDs; they sit away from the top of the file so
    that row position cannot stand in for feature identity."""
    np.random.seed(42)
    cols = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(3)] + \
           [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(3)]
    data = np.random.normal(20, 2, (50, len(cols)))
    data[10:20, 3:] += 40

    df = pd.DataFrame(data, index=[f"Protein_{i:04d}" for i in range(50)], columns=cols)
    df.index.name = "protein_id"
    df["goName"] = (["fatty acid biosynthesis"] * 10 + ["TCA cycle"] * 10 +
                    ["nitrogen metabolism"] * 10 + ["lipid transport"] * 10 + ["unknown"] * 10)
    path = str(tmp_path / "annotated.csv")
    df.to_csv(path)
    _write_schema(path, str(tmp_path), df, annotation_cols=["goName"])
    return path


# ── Schema-based loading ──

def test_load_reads_schema(synthetic_omics, tmp_path):
    """The schema leaves out one of the 27 sample-named columns and gives every
    other column a condition, timepoint and replicate that its header name
    contradicts. The loader must return exactly the 26 declared samples with
    their declared metadata, which pattern matching on the header cannot produce.
    """
    schema_path = tmp_path / "schema__synthetic.json"
    schema = json.loads(schema_path.read_text())
    declared = schema["sheets"][0]["sample_columns"]
    names = [sample["name"] for sample in declared]
    for sample, other_name in zip(declared, names[13:] + names[:13]):
        sample["name"] = other_name
    declared.pop()
    schema["sheets"][0]["n_samples"] = len(declared)
    schema_path.write_text(json.dumps(schema))

    data_matrix, sample_meta = load_matrix_with_metadata(synthetic_omics, schema_dir=str(tmp_path))

    metadata_fields = ["name", "condition", "timepoint", "replicate"]
    assert data_matrix.shape[1] == 26
    assert data_matrix.columns.tolist() == [sample["name"] for sample in declared]
    assert sample_meta[metadata_fields].to_dict("records") == declared


def test_load_excludes_annotations(synthetic_annotated, tmp_path):
    """The data matrix is the source table without its annotation column: every
    value stays under its own feature and sample, and the metadata rows follow
    the order of the matrix columns.
    """
    source = pd.read_csv(synthetic_annotated, index_col="protein_id")

    data_matrix, sample_meta = load_matrix_with_metadata(synthetic_annotated, schema_dir=str(tmp_path))

    assert "goName" not in data_matrix.columns
    assert data_matrix.shape[1] == 6
    pd.testing.assert_frame_equal(data_matrix, source.drop(columns="goName"), check_like=True)
    assert sample_meta["name"].tolist() == data_matrix.columns.tolist()


def test_load_missing_schema_raises(tmp_path):
    """A missing schema raises FileNotFoundError naming the path searched: beside
    the data file by default, and only inside schema_dir when one is given,
    even though a schema beside the data file would load.
    """
    frame = pd.DataFrame({"PPI_Ylip_Ctrl_3hr_01": [1]}, index=["a"])
    frame.index.name = "feature_id"
    path = str(tmp_path / "no_schema.csv")
    frame.to_csv(path)

    with pytest.raises(FileNotFoundError, match="No schema file") as default_search:
        load_matrix_with_metadata(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])
    with pytest.raises(FileNotFoundError, match="No schema file") as explicit_search:
        load_matrix_with_metadata(path, schema_dir=str(tmp_path / "schemas"))

    assert str(tmp_path / "schema__no_schema.json") in str(default_search.value)
    assert str(tmp_path / "schemas" / "schema__no_schema.json") in str(explicit_search.value)


# ── Differential abundance ──

def test_differential_returns_ranked_results(synthetic_omics, tmp_path):
    """Every result carries the required fields and the whole list, not only its
    ends, is in ascending p-value order."""
    results = differential_abundance(synthetic_omics, "Control", "Oscillation", schema_dir=str(tmp_path))
    assert len(results) > 0
    for result in results:
        assert {"feature", "log2_fold_change", "p_value"} <= result.keys()
    p_values = [result["p_value"] for result in results]
    assert p_values == sorted(p_values)


def test_differential_detects_synthetic_signal(synthetic_omics, tmp_path):
    """All 100 proteins have complete data, so each is ranked exactly once, and
    the 10 synthetically upregulated ones rank higher than average."""
    results = differential_abundance(synthetic_omics, "Control", "Oscillation", schema_dir=str(tmp_path))
    ranked_features = [r["feature"] for r in results]
    assert sorted(ranked_features) == [f"Protein_{i:04d}" for i in range(100)]
    expected = {f"Protein_{i:04d}" for i in range(10)}
    ranks = [ranked_features.index(f) for f in expected]
    median_rank = sorted(ranks)[len(ranks) // 2]
    assert median_rank < len(results) // 2, (
        f"Upregulated proteins should rank in top half. Median rank: {median_rank}/{len(results)}"
    )


def test_differential_fold_change_direction(synthetic_omics, tmp_path):
    """At least four different planted signals rank in the top ten and every such
    hit has a positive Oscillation-minus-Control fold change.
    """
    results = differential_abundance(synthetic_omics, "Control", "Oscillation", schema_dir=str(tmp_path))
    expected = {f"Protein_{i:04d}" for i in range(10)}
    planted_hits = [result for result in results[:10] if result["feature"] in expected]

    assert len({result["feature"] for result in planted_hits}) >= 4
    assert all(result["log2_fold_change"] > 0 for result in planted_hits)


def test_differential_matches_known_means_fold_change_and_welch_p_values(tmp_path):
    """Known equal-spread and unequal-spread groups return their exact means,
    fold changes, and rounded Welch p-values; the unequal case distinguishes
    Welch's test from the equal-variance alternative.
    """
    columns = [
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Ctrl_24hr_02",
        "PPI_Ylip_Osc_24hr_00",
        "PPI_Ylip_Osc_24hr_01",
        "PPI_Ylip_Osc_24hr_02",
    ]
    frame = pd.DataFrame(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 10, 20, 30],
            [1, 2, 3, 1, 2, 3],
        ],
        index=["known_shift", "unequal_spread", "unchanged"],
        columns=columns,
    )
    frame.index.name = "feature_id"
    path = str(tmp_path / "known_differential.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])

    results = differential_abundance(
        path,
        "Control",
        "Oscillation",
        schema_dir=str(tmp_path),
    )
    known_shift = next(result for result in results if result["feature"] == "known_shift")
    unequal_spread = next(
        result for result in results if result["feature"] == "unequal_spread"
    )

    assert known_shift["mean_a"] == 2.0
    assert known_shift["mean_b"] == 5.0
    assert known_shift["log2_fold_change"] == 3.0
    assert known_shift["p_value"] == 0.021312
    assert unequal_spread["mean_a"] == 2.0
    assert unequal_spread["mean_b"] == 20.0
    assert unequal_spread["log2_fold_change"] == 18.0
    assert unequal_spread["p_value"] == 0.087875


def test_differential_invalid_condition_raises(synthetic_omics, tmp_path):
    """Call differential_abundance with one valid condition and one that
    does not exist in the schema, in either position. The sheet resolver's own
    error must stop the call before any analysis runs, and it must include
    every condition the sheet carries so the calling agent can correct the typo.
    """
    for conditions in (("Control", "Nonexistent"), ("Nonexistent", "Control")):
        with pytest.raises(SheetResolutionError, match="Nonexistent") as exc:
            differential_abundance(synthetic_omics, *conditions, schema_dir=str(tmp_path))
        # The message also echoes the requested conditions, so the available
        # ones are checked on the candidate sheet as well.
        available = exc.value.candidate_details[0]["conditions"]
        assert sorted(available) == ["Control", "Low_nitrogen", "Oscillation"]
        assert all(condition in str(exc.value) for condition in available)


# ── PCA ──

def test_pca_sample_count(synthetic_omics, tmp_path):
    """Each of the 27 source samples appears exactly once in PCA output."""
    source = pd.read_csv(synthetic_omics, index_col="protein_id")
    result = pca_analysis(synthetic_omics, schema_dir=str(tmp_path))
    assert result["n_samples"] == 27
    assert sorted(sample["sample_id"] for sample in result["samples"]) == sorted(source.columns)


def test_pca_variance_explained(synthetic_omics, tmp_path):
    """Explained variance between 0 and 1."""
    result = pca_analysis(synthetic_omics, schema_dir=str(tmp_path))
    assert len(result["explained_variance_ratio"]) == 2
    assert 0 < result["total_variance_explained"] < 1


def test_pca_coordinates_and_metadata(synthetic_omics, tmp_path):
    """Each sample ID carries its own condition, timepoint and coordinates. The
    expected coordinates come from a singular value decomposition of the
    standardized source values; the sign of a component is arbitrary, so each
    one is aligned as a whole before comparison.
    """
    values = pd.read_csv(synthetic_omics, index_col="protein_id").T
    standardized = (values - values.mean()) / values.std(ddof=0)
    left, singular_values, _ = np.linalg.svd(standardized.to_numpy(), full_matrices=False)
    expected = pd.DataFrame(
        left[:, :2] * singular_values[:2], index=values.index, columns=["PC1", "PC2"],
    )

    result = pca_analysis(synthetic_omics, schema_dir=str(tmp_path))

    for sample in result["samples"]:
        declared = _parse_corpus_col(sample["sample_id"])
        assert sample["condition"] == declared["condition"]
        assert sample["timepoint"] == declared["timepoint"]
    observed = pd.DataFrame(result["samples"]).set_index("sample_id")[["PC1", "PC2"]]
    component_signs = np.sign((observed * expected).sum())
    pd.testing.assert_frame_equal(
        observed * component_signs, expected,
        check_like=True, check_names=False, rtol=0, atol=1e-3,
    )


def test_pca_separates_two_known_identical_groups(tmp_path):
    """Two identical Control samples and two identical Oscillation samples
    produce one-dimensional separation of 2√3 with all variance on PC1.
    """
    columns = [
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Osc_24hr_00",
        "PPI_Ylip_Osc_24hr_01",
    ]
    frame = pd.DataFrame(
        [[0, 0, 10, 10], [0, 0, 20, 20], [0, 0, 30, 30]],
        index=["feature_1", "feature_2", "feature_3"],
        columns=columns,
    )
    frame.index.name = "feature_id"
    path = str(tmp_path / "known_pca.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])

    result = pca_analysis(path, schema_dir=str(tmp_path))
    control_pc1 = [
        sample["PC1"] for sample in result["samples"]
        if sample["condition"] == "Control"
    ]
    oscillation_pc1 = [
        sample["PC1"] for sample in result["samples"]
        if sample["condition"] == "Oscillation"
    ]

    assert result["explained_variance_ratio"] == [1.0, 0.0]
    assert control_pc1[0] == control_pc1[1]
    assert oscillation_pc1[0] == oscillation_pc1[1]
    assert abs(control_pc1[0] - oscillation_pc1[0]) == 3.4642


def test_pca_too_few_samples_raises(tmp_path):
    """Two PCs cannot be computed from 1 sample, and the error says so; the same
    features with a second sample are just enough."""
    df = pd.DataFrame(
        {"PPI_Ylip_Ctrl_3hr_01": [1, 2, 3], "PPI_Ylip_Ctrl_3hr_02": [2, 4, 9]},
        index=["a", "b", "c"],
    )
    df.index.name = "feature_id"   # schema requires a named feature index
    one_sample = str(tmp_path / "one_sample.csv")
    two_samples = str(tmp_path / "two_samples.csv")
    df.iloc[:, :1].to_csv(one_sample)
    df.to_csv(two_samples)
    _write_schema(one_sample, str(tmp_path), df.iloc[:, :1], annotation_cols=[])
    _write_schema(two_samples, str(tmp_path), df, annotation_cols=[])

    with pytest.raises(ValueError, match=r"Cannot compute .*\b1 sample"):
        pca_analysis(one_sample, schema_dir=str(tmp_path), n_components=2)
    result = pca_analysis(two_samples, schema_dir=str(tmp_path), n_components=2)

    assert result["n_samples"] == 2


# ── Pathway enrichment ──

def test_enrichment_detects_known_term(synthetic_annotated):
    """First 10 proteins are 'fatty acid biosynthesis' — should rank first."""
    protein_ids = [f"Protein_{i:04d}" for i in range(15)]
    results = pathway_enrichment(protein_ids, synthetic_annotated, "goName")
    assert results[0]["term"] == "fatty acid biosynthesis"


def test_enrichment_pvalue_valid(synthetic_annotated):
    """Every p-value lies between 0 and 1. The 15 inputs hold all 10 'fatty acid
    biosynthesis' and 5 of the 10 'TCA cycle' proteins among 50, so those two
    terms must carry the chance of drawing at least that many."""
    protein_ids = [f"Protein_{i:04d}" for i in range(15)]
    draws = math.comb(50, 15)
    tca_draws = sum(math.comb(10, k) * math.comb(40, 15 - k) for k in range(5, 11))
    expected = {
        "fatty acid biosynthesis": math.comb(40, 5) / draws,
        "TCA cycle": tca_draws / draws,
    }

    results = pathway_enrichment(protein_ids, synthetic_annotated, "goName")

    for r in results:
        assert 0 <= r["p_value"] <= 1
    p_values = {r["term"]: r["p_value"] for r in results}
    assert len(p_values) == len(results)
    assert {term: p_values.get(term) for term in expected} == pytest.approx(expected, abs=1e-6)


def test_enrichment_matches_known_fisher_table(tmp_path):
    """Four selected target-bearing features from a ten-feature background
    produce table [[4, 0], [1, 5]], p=0.023810, and two-fold enrichment.
    """
    columns = [
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Ctrl_24hr_02",
        "PPI_Ylip_Osc_24hr_00",
        "PPI_Ylip_Osc_24hr_01",
        "PPI_Ylip_Osc_24hr_02",
    ]
    frame = pd.DataFrame(
        np.ones((10, len(columns))),
        index=[f"feature_{index}" for index in range(10)],
        columns=columns,
    )
    frame.index.name = "feature_id"
    frame["goName"] = ["target"] * 5 + ["other"] * 5
    frame.loc["feature_0", "goName"] = "target; target"
    path = str(tmp_path / "known_enrichment.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=["goName"])

    results = pathway_enrichment(
        [f"feature_{index}" for index in range(4)],
        path,
        "goName",
        schema_dir=str(tmp_path),
    )
    target = next(result for result in results if result["term"] == "target")

    assert target["count_in_hits"] == 4
    assert target["count_in_background"] == 5
    assert target["hit_size"] == 4
    assert target["background_size"] == 10
    assert target["p_value"] == 0.02381
    assert target["fold_enrichment"] == 2.0


def test_enrichment_no_matching_proteins_raises(synthetic_annotated):
    """ValueError when none of the input proteins exist."""
    with pytest.raises(ValueError, match="None of the"):
        pathway_enrichment(["FAKE_001", "FAKE_002"], synthetic_annotated, "goName")


# ── Temporal clustering ──

def test_temporal_clustering_assignments(synthetic_omics, tmp_path):
    """All 100 features are clustered and the cluster counts sum to 100."""
    result = temporal_clustering(synthetic_omics, "Control", schema_dir=str(tmp_path), n_clusters=2)
    assert result["condition"] == "Control"
    assert result["n_clusters"] == 2
    total = sum(c["n_features"] for c in result["clusters"].values())
    assert result["n_features_clustered"] == 100
    assert total == 100


def test_temporal_clustering_centroids(synthetic_omics, tmp_path):
    """Each cluster centroid has one value per timepoint. Weighted by cluster
    size, the centroids average to the mean Control value of all 100 source
    features, so a feature counted twice in place of another shows.
    """
    source = pd.read_csv(synthetic_omics, index_col="protein_id")
    result = temporal_clustering(synthetic_omics, "Control", schema_dir=str(tmp_path), n_clusters=2)
    clusters = result["clusters"].values()

    assert result["timepoints"] == ["3", "24", "72"]
    for cluster in clusters:
        assert len(cluster["centroid"]) == len(result["timepoints"])
    for timepoint in result["timepoints"]:
        source_mean = source.filter(like=f"_Ctrl_{timepoint}hr_").to_numpy().mean()
        weighted_sum = sum(c["n_features"] * c["centroid"][timepoint] for c in clusters)
        assert weighted_sum / 100 == pytest.approx(source_mean, abs=1e-4)


def test_temporal_clustering_recovers_known_opposing_profiles(tmp_path):
    """Two duplicated increasing profiles and two duplicated decreasing
    profiles form two equal clusters with their own members and exact raw
    centroids.
    """
    columns = [
        "PPI_Ylip_Ctrl_3hr_00",
        "PPI_Ylip_Ctrl_3hr_01",
        "PPI_Ylip_Ctrl_24hr_00",
        "PPI_Ylip_Ctrl_24hr_01",
        "PPI_Ylip_Ctrl_72hr_00",
        "PPI_Ylip_Ctrl_72hr_01",
    ]
    frame = pd.DataFrame(
        [
            [0, 0, 1, 1, 2, 2],
            [0, 0, 1, 1, 2, 2],
            [2, 2, 1, 1, 0, 0],
            [2, 2, 1, 1, 0, 0],
        ],
        index=["up_1", "up_2", "down_1", "down_2"],
        columns=columns,
    )
    frame.index.name = "feature_id"
    path = str(tmp_path / "known_temporal.csv")
    frame.to_csv(path)
    _write_schema(path, str(tmp_path), frame, annotation_cols=[])

    result = temporal_clustering(
        path,
        "Control",
        schema_dir=str(tmp_path),
        n_clusters=2,
    )
    cluster_sizes = sorted(cluster["n_features"] for cluster in result["clusters"].values())
    members_by_centroid = {}
    for cluster in result["clusters"].values():
        centroid = tuple(cluster["centroid"][timepoint] for timepoint in result["timepoints"])
        members_by_centroid[centroid] = sorted(cluster["features_sample"])

    assert cluster_sizes == [2, 2]
    assert members_by_centroid == {
        (0.0, 1.0, 2.0): ["up_1", "up_2"],
        (2.0, 1.0, 0.0): ["down_1", "down_2"],
    }


def test_temporal_clustering_bad_condition_raises(synthetic_omics, tmp_path):
    """Call temporal_clustering with a condition name that does not appear
    in the schema. The resolver's own error must stop the call before
    clustering runs, and its message must include every condition the sheet
    actually carries.
    """
    with pytest.raises(SheetResolutionError, match="Nonexistent") as exc:
        temporal_clustering(synthetic_omics, "Nonexistent", schema_dir=str(tmp_path))
    msg = str(exc.value)
    assert "Control" in msg and "Low_nitrogen" in msg and "Oscillation" in msg


# ── Cross-omics correlation ──

@pytest.fixture
def synthetic_cross_omics(tmp_path):
    """Two synthetic omics files + a sample-link table that maps them.

    The files name the same six samples differently and store them in different
    column orders, so only the link table pairs them correctly; its seventh row
    names samples in neither file. Feature 0 in dataset B rises with feature 0
    in dataset A over all six samples and falls with A's feature 1, which has
    one missing value; the rest are noise.
    """
    np.random.seed(0)
    sample_ids = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(3)] + \
                 [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(3)]
    sample_ids_b = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(10, 13)] + \
                   [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(10, 13)]

    # Dataset A: 20 features. Feature_0 rises and feature_1 falls across samples.
    a = np.random.normal(20, 1, (20, len(sample_ids)))
    a[0, :] = np.linspace(10, 30, len(sample_ids))
    a[1, :] = np.linspace(30, 10, len(sample_ids))
    a[1, 2] = np.nan
    df_a = pd.DataFrame(a, index=[f"FeatA_{i:03d}" for i in range(20)],
                        columns=sample_ids)
    df_a.index.name = "feature_a_id"
    path_a = str(tmp_path / "omics_a.csv")
    df_a.to_csv(path_a)
    _write_schema(path_a, str(tmp_path), df_a, annotation_cols=[])

    # Dataset B: 20 features. Feature_0 is twice A's feature_0 → correlation = 1.
    b = np.random.normal(50, 2, (20, len(sample_ids)))
    b[0, :] = np.linspace(10, 30, len(sample_ids)) * 2.0  # perfectly correlated
    df_b = pd.DataFrame(b, index=[f"FeatB_{i:03d}" for i in range(20)],
                        columns=sample_ids_b)[sample_ids_b[2:] + sample_ids_b[:2]]
    df_b.index.name = "feature_b_id"
    path_b = str(tmp_path / "omics_b.csv")
    df_b.to_csv(path_b)
    _write_schema(path_b, str(tmp_path), df_b, annotation_cols=[])

    # Link table: six matched sample IDs and one pair measured in neither file.
    links = pd.DataFrame({"id_a": sample_ids + ["unmeasured_a"],
                          "id_b": sample_ids_b + ["unmeasured_b"]})
    links_path = str(tmp_path / "links.csv")
    links.to_csv(links_path, index=False)

    return path_a, path_b, links_path


def test_correlation_finds_strong_pair(synthetic_cross_omics, tmp_path):
    """The two constructed correlations with FeatB_000 must lead the result
    list with their signs: +1 for FeatA_000 and -1 for FeatA_001."""
    path_a, path_b, links_path = synthetic_cross_omics
    results = cross_omics_correlation(
        path_a, path_b, links_path,
        col_a="id_a", col_b="id_b",
        schema_dir=str(tmp_path),
    )
    assert results, "No correlations returned"
    top_correlations = {
        (r["feature_a"], r["feature_b"]): r["correlation"] for r in results[:2]
    }
    assert top_correlations == pytest.approx({
        ("FeatA_000", "FeatB_000"): 1.0,
        ("FeatA_001", "FeatB_000"): -1.0,
    }, abs=0.01)


def test_correlation_returns_required_fields(synthetic_cross_omics, tmp_path):
    """Every returned pair has its required fields in range and counts the
    samples it rests on: the six matched ones, or five for FeatA_001, which
    lacks one value. Both constructed pairs must be among them.
    """
    path_a, path_b, links_path = synthetic_cross_omics
    results = cross_omics_correlation(
        path_a, path_b, links_path,
        col_a="id_a", col_b="id_b",
        schema_dir=str(tmp_path),
    )
    returned_pairs = {(r["feature_a"], r["feature_b"]) for r in results}
    assert {("FeatA_000", "FeatB_000"), ("FeatA_001", "FeatB_000")} <= returned_pairs
    for r in results:
        assert {"feature_a", "feature_b", "correlation", "p_value", "n_samples"} <= r.keys()
        assert -1.0 <= r["correlation"] <= 1.0
        assert 0.0 <= r["p_value"] <= 1.0
        assert r["n_samples"] == (5 if r["feature_a"] == "FeatA_001" else 6)


def test_correlation_missing_link_column_raises(synthetic_cross_omics, tmp_path):
    """If the link file doesn't have the column requested for either dataset,
    fail loudly, naming that column and the columns the file does have."""
    path_a, path_b, links_path = synthetic_cross_omics
    for col_a, col_b in (("bogus_col", "id_b"), ("id_a", "bogus_col")):
        with pytest.raises(ValueError, match="not found") as exc:
            cross_omics_correlation(
                path_a, path_b, links_path,
                col_a=col_a, col_b=col_b,
                schema_dir=str(tmp_path),
            )
        msg = str(exc.value)
        assert "bogus_col" in msg and "id_a" in msg and "id_b" in msg


def test_correlation_too_few_matches_raises(tmp_path):
    """Build two synthetic datasets with disjoint sample IDs and link tables
    that match none, one or two of their three samples. Each time,
    cross_omics_correlation must raise ValueError mentioning "matched
    samples" — there must be no silent degradation to a correlation over
    fewer than three samples.
    """
    # Build minimal A and B with disjoint sample IDs so only links can match.
    samples_a = [f"PPI_Ylip_Ctrl_24hr_{i:02d}" for i in range(3)]
    samples_b = [f"PPI_Ylip_Osc_24hr_{i:02d}" for i in range(3)]
    df_a = pd.DataFrame(np.random.rand(5, 3), index=[f"X{i}" for i in range(5)], columns=samples_a)
    df_a.index.name = "fid"
    df_b = pd.DataFrame(np.random.rand(5, 3), index=[f"Y{i}" for i in range(5)], columns=samples_b)
    df_b.index.name = "fid"
    path_a = str(tmp_path / "a.csv"); df_a.to_csv(path_a)
    path_b = str(tmp_path / "b.csv"); df_b.to_csv(path_b)
    _write_schema(path_a, str(tmp_path), df_a, annotation_cols=[])
    _write_schema(path_b, str(tmp_path), df_b, annotation_cols=[])

    links_path = str(tmp_path / "links.csv")
    for n_matched in (0, 1, 2):
        # Past the matched rows, id_b names samples that B does not have.
        linked_b = samples_b[:n_matched] + samples_a[n_matched:]
        pd.DataFrame({"id_a": samples_a, "id_b": linked_b}).to_csv(links_path, index=False)
        with pytest.raises(ValueError, match="matched samples"):
            cross_omics_correlation(
                path_a, path_b, links_path,
                col_a="id_a", col_b="id_b",
                schema_dir=str(tmp_path),
            )


# ── Cross-tool contract: differential output must be valid enrichment input ──

def test_differential_output_is_valid_enrichment_input(synthetic_annotated, tmp_path):
    """Run differential_abundance against the annotated fixture, take the
    top-ranked feature IDs, and pass them straight into pathway_enrichment
    for the same file. The ten raised proteins must come out on top, and
    enrichment must count all ten under the one term they share —
    index-handling drift between the two functions (e.g.
    differential returning int-strings while enrichment reads the index
    as floats with NaN) would break this round-trip at gate speed instead
    of surfacing later during a multi-step workflow run.
    """
    results = differential_abundance(
        synthetic_annotated, "Control", "Oscillation",
        schema_dir=str(tmp_path),
    )
    assert results, "Differential produced no results"

    top_ids = [r["feature"] for r in results[:10]]
    assert sorted(top_ids) == [f"Protein_{i:04d}" for i in range(10, 20)]
    # If enrichment can't find ANY of them, the two functions disagree on
    # what the file's feature IDs are. That's the bug we're guarding against.
    enriched = pathway_enrichment(top_ids, synthetic_annotated, "goName")
    assert enriched, (
        f"pathway_enrichment matched zero of differential's top IDs {top_ids[:5]}. "
        f"The two functions are reading the same file with incompatible indices."
    )
    assert enriched[0]["term"] == "TCA cycle"
    assert enriched[0]["count_in_hits"] == 10
    assert enriched[0]["hit_size"] == 10
