"""Test contract: ingest_file identifies the modality, condition labels,
and timepoints of real multi-omics data files.

How: for each file in EXPECTED, run ingest_file and compare three fields
of the produced schema against hand-labeled ground truth. Each field is
binary; per-file score is 0-3.

The per-file test is strict: every expected field must match. The aggregate
test reports distributional behavior across the fixture set and fails if
aggregate accuracy drops below 80% or any field family drops below 50%.

Out of scope: structural correctness of the schema (column roles, dimensions,
value ranges) — that is a separate concern from semantic field accuracy.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from opal.core_utils import llm_available
from opal.agentic_analysis.data_sensemaker import ingest_file


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(not llm_available(), reason="No LLM credentials configured"),
]


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_ROOT = PROJECT_ROOT / "data"


EXPECTED = {
    "yarrowia_proteomics": {
        "rel_path": "yarrowia/proteomics/PPI_yarrowia_protein_abundance_wAnnotations.csv",
        "modality_substr": "proteom",
        "expected_conditions": ["Control", "Low_nitrogen", "Oscillation"],
        "expected_timepoints": ["3", "4", "5", "24", "48", "72"],
    },
    "yarrowia_lipidomics": {
        "rel_path": "yarrowia/lipidomics/Lipidomics_process_csv.csv",
        "modality_substr": "lipid",
        "expected_conditions": ["Control", "Low_nitrogen", "Oscillation"],
        "expected_timepoints": ["3", "4", "5", "24", "48", "72"],
    },
    "yarrowia_metabolomics": {
        "rel_path": "yarrowia/metabolomics/YLIP_Metabolomics_ALL_Modes_Pmart_normalized.xlsx",
        "modality_substr": "metabol",
        "expected_conditions": ["Control", "Low_nitrogen", "Oscillation"],
        "expected_timepoints": ["3", "4", "5", "24", "48", "72"],
    },
    "putida_proteomics": {
        "rel_path": "example_workspace/example_results_protein_adjusted_pvalues.xlsx",
        "modality_substr": "proteom",
        "expected_conditions": [
            "KT 2440_Glucose",
            "KT 2440_Gluconate",
            "KT 3 x Sage LPs_Glucose",
            "KT 3 x Sage LPs_Gluconate",
        ],
        "expected_timepoints": ["12", "24"],
    },
}


def _file_available(name: str) -> bool:
    return (DATA_ROOT / EXPECTED[name]["rel_path"]).is_file()


def _ok_sheet(schema: dict) -> dict:
    for sheet in schema["sheets"]:
        if sheet.get("status") == "ok":
            return sheet
    raise AssertionError(f"No status=ok sheet in {[s.get('status') for s in schema['sheets']]}")


def _norm(s: str) -> str:
    return s.lower().replace("_", "").replace("-", "").replace(" ", "")


def _conditions_match(inferred: list[str], expected: list[str]) -> tuple[bool, str]:
    inferred_norm = {_norm(c) for c in inferred}
    missing = [c for c in expected if _norm(c) not in inferred_norm]
    if missing:
        return False, f"missing conditions: {missing} (inferred={inferred})"
    return True, ""


def _timepoints_match(inferred: list[str], expected: list[str]) -> tuple[bool, str]:
    def _to_int(v):
        try:
            return int(float(str(v)))
        except (TypeError, ValueError):
            return None

    inferred_ints = {_to_int(t) for t in inferred} - {None}
    expected_ints = {int(t) for t in expected}
    missing = expected_ints - inferred_ints
    if missing:
        return False, f"missing timepoints: {sorted(missing)} (inferred={sorted(inferred_ints)})"
    return True, ""


def _modality_match(inferred: str, substr: str) -> tuple[bool, str]:
    if substr.lower() not in (inferred or "").lower():
        return False, f"modality {inferred!r} does not contain {substr!r}"
    return True, ""


FIELDS = ("conditions", "timepoints", "modality")


def _score_one_file(name: str, tmp_path: Path) -> dict:
    spec = EXPECTED[name]
    src = DATA_ROOT / spec["rel_path"]
    tmp_path.mkdir(parents=True, exist_ok=True)
    dst = tmp_path / src.name
    shutil.copy2(src, dst)

    schema = ingest_file(str(dst), data_dir=str(tmp_path))
    sheet = _ok_sheet(schema)

    cond_ok, cond_msg = _conditions_match(sheet.get("conditions", []), spec["expected_conditions"])
    tp_ok, tp_msg = _timepoints_match(sheet.get("timepoints", []), spec["expected_timepoints"])
    mod_ok, mod_msg = _modality_match(sheet.get("data_type", ""), spec["modality_substr"])

    return {
        "file": name,
        "conditions": (cond_ok, cond_msg),
        "timepoints": (tp_ok, tp_msg),
        "modality": (mod_ok, mod_msg),
        "score": sum([cond_ok, tp_ok, mod_ok]),
    }


def _print_per_file_report(result: dict) -> None:
    print(f"\n[{result['file']}] score={result['score']}/3")
    for field in FIELDS:
        ok, msg = result[field]
        print(f"  {field}: {'PASS' if ok else 'FAIL'} {msg}")


def _collect_failures(result: dict) -> list[tuple[str, str]]:
    return [(f, result[f][1]) for f in FIELDS if not result[f][0]]


def _format_failure_message(name: str, failures: list[tuple[str, str]]) -> str:
    body = "\n".join(f"  - {field}: {msg}" for field, msg in failures)
    return f"{name}: {len(failures)} semantic field(s) failed:\n{body}"


def _per_field_accuracy(results: list[dict]) -> dict[str, float]:
    return {f: sum(1 for r in results if r[f][0]) / len(results) for f in FIELDS}


def _print_aggregate_report(results: list[dict], total: int, max_total: int,
                            per_field: dict[str, float]) -> None:
    print(f"\n=== Aggregate: {total}/{max_total} = {total / max_total:.2%} across {len(results)} files ===")
    for r in results:
        print(f"  {r['file']}: {r['score']}/3")
    print("Per-field accuracy:")
    for field, p in per_field.items():
        print(f"  {field}: {p:.0%}")
    worst_field, worst_pct = min(per_field.items(), key=lambda kv: kv[1])
    print(f"Worst field: {worst_field} @ {worst_pct:.0%}")


@pytest.mark.parametrize("name", list(EXPECTED.keys()))
def test_semantic_field_accuracy(name, tmp_path, capsys):
    """Pick one data file from EXPECTED, run ingest_file on a copy in tmp_path,
    and check that the produced schema correctly identifies its modality,
    condition labels, and timepoints against the hand-labeled ground truth.
    The test fails if any single one of those three fields is wrong.
    """
    if not _file_available(name):
        pytest.skip(f"{name} data file missing at {DATA_ROOT / EXPECTED[name]['rel_path']}")

    result = _score_one_file(name, tmp_path)
    _print_per_file_report(result)

    failures = _collect_failures(result)
    assert not failures, _format_failure_message(name, failures)


def test_aggregate_and_per_field_accuracy(tmp_path, capsys):
    """Run ingest_file on every available data file in EXPECTED, score each
    file out of 3 (one point per correct field: modality, conditions,
    timepoints), and assert two things: aggregate accuracy across all files
    is at least 80%, and no single field scores below 50%. We report
    per-field accuracy rather than p95 because this is a small fixture set.
    """
    results = []
    for name in EXPECTED:
        if not _file_available(name):
            print(f"[skip] {name} file missing")
            continue
        results.append(_score_one_file(name, tmp_path / name))

    if not results:
        pytest.skip("no data files available")

    total = sum(r["score"] for r in results)
    max_total = 3 * len(results)
    per_field = _per_field_accuracy(results)
    _print_aggregate_report(results, total, max_total, per_field)

    aggregate_pct = total / max_total
    worst_field, worst_pct = min(per_field.items(), key=lambda kv: kv[1])

    failures = []
    if aggregate_pct < 0.8:
        failures.append(f"aggregate {aggregate_pct:.2%} < 0.8")
    if worst_pct < 0.5:
        failures.append(f"worst-field {worst_field} @ {worst_pct:.0%} < 0.5")
    assert not failures, "; ".join(failures)
