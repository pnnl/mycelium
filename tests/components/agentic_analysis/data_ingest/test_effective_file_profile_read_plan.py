"""Test contract: a confirmed exact-hash file profile controls spreadsheet reads.

How: drive the production workspace executors against the synthetic multi-sheet
workbook (a banner row above the proteomics and metabolomics headers, repeated
mean and deviation blocks, and an ordinary transcriptomics sheet) while replacing only semantic LLM classification with deterministic
test labels. The tests prove that per-sheet physical header rows reach schema
generation and schema-driven analysis, stale schemas are reconciled, repeated
column blocks stay distinct, and ordinary spreadsheet defaults do not change.
Out of scope: model inference of the read plan, which requires the regression eval.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from opal import core_utils
from opal.agentic_analysis import data_sensemaker, file_profiles
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.agentic_analysis.task_executor import load_matrix_with_metadata
from opal.tool_executors import build_tool_executors

pytestmark = pytest.mark.gate

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SOURCE_WORKBOOK = (
    PROJECT_ROOT
    / "evals"
    / "capabilities"
    / "fixtures"
    / "public_reference_workspace"
    / "data"
    / "multi_omics_workbook.xlsx"
)
WORKBOOK_NAME = SOURCE_WORKBOOK.name
SHEET_HEADER_ROWS = {
    "proteomics": 2,
    "metabolomics": 2,
    "transcriptomics": 1,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile_json() -> str:
    return json.dumps({
        "profile_version": 1,
        "observed_structure": {
            "sheet_names": list(SHEET_HEADER_ROWS),
            "sheet_header_rows": SHEET_HEADER_ROWS,
        },
        "semantic_summary": "A multi-sheet table with sheet-specific headers.",
        "semantic_details": {},
        "read_guidance": {
            "method": "structured_tool",
            "requirements": ["Preserve duplicate measurement block labels."],
            "instructions": (
                "Use physical row 2 for proteomics and metabolomics, and "
                "physical row 1 for transcriptomics."
            ),
            "sheet_header_rows": SHEET_HEADER_ROWS,
        },
        "uncertainties": [],
        "validation": {
            "task": "Compare header candidates against row values and dimensions.",
            "evidence": "The selected headers expose identifiers and keep 95 proteins.",
            "result": "Validated all three sheet header rows.",
        },
    })


def _deterministic_semantic_schema(frame: pd.DataFrame) -> dict:
    names = [str(column) for column in frame.columns]
    preferred_ids = ("gene", "symbol", "Gene_ID", "id")
    feature_id = next((name for name in preferred_ids if name in names), names[0])
    annotation_names = [
        name for name in names
        if name in {"symbol", "pathway", "name"} and name != feature_id
    ]
    sample_names = [
        name for name in names
        if name != feature_id and name not in annotation_names
    ]
    columns = {name: {"role": "sample_value"} for name in sample_names}
    columns[feature_id] = {"role": "feature_id"}
    for name in annotation_names:
        columns[name] = {"role": "annotation"}
    return {
        "columns": columns,
        "feature_id_column": feature_id,
        "data_type": "unknown",
        "sample_columns": [{"name": name} for name in sample_names],
        "annotation_columns": annotation_names,
        "conditions": [],
        "timepoints": [],
        "data_notes": "Deterministic semantic stub; reading remains production code.",
    }


def _record_inference(monkeypatch) -> list[list[str]]:
    """Return a list that gains the column names of each frame sent to semantic inference."""
    inferred_columns = []

    def recorded_inference(frame: pd.DataFrame) -> dict:
        inferred_columns.append([str(column) for column in frame.columns])
        return _deterministic_semantic_schema(frame)

    monkeypatch.setattr(data_sensemaker, "_infer_schema_semantically", recorded_inference)
    return inferred_columns


def _executors(tmp_path: Path, monkeypatch) -> tuple[dict, Path, Path]:
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    workbook = data_dir / WORKBOOK_NAME
    shutil.copy2(SOURCE_WORKBOOK, workbook)

    monkeypatch.setattr(
        data_sensemaker,
        "_infer_schema_semantically",
        _deterministic_semantic_schema,
    )
    monkeypatch.setattr(
        data_sensemaker,
        "_infer_sheet_purposes",
        lambda schema: {
            sheet["sheet"]: f"Deterministic purpose for {sheet['sheet']}"
            for sheet in schema["sheets"]
        },
    )
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
    )
    return executors, workbook, schema_dir


def _confirm_read_plan(executors: dict) -> None:
    executors["file_profile"](
        op="save_draft",
        file_path=WORKBOOK_NAME,
        profile_json=_profile_json(),
    )
    executors["file_profile"](
        op="confirm",
        file_path=WORKBOOK_NAME,
        user_id="researcher",
    )


def _banner_csv_executors(tmp_path: Path, monkeypatch) -> tuple[dict, Path, Path]:
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    csv_path = data_dir / "banner.csv"
    csv_path.write_text("AVERAGE,\nid,value\na,1\nb,2\n")
    monkeypatch.setattr(
        data_sensemaker,
        "_infer_schema_semantically",
        _deterministic_semantic_schema,
    )
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
    )
    return executors, csv_path, schema_dir


def _confirm_csv_plan(executors: dict, csv_name: str, plan_key: str) -> None:
    profile = json.loads(_profile_json())
    profile["read_guidance"]["sheet_header_rows"] = {plan_key: 2}
    executors["file_profile"](
        op="save_draft",
        file_path=csv_name,
        profile_json=json.dumps(profile),
    )
    executors["file_profile"](
        op="confirm",
        file_path=csv_name,
        user_id="researcher",
    )


def _sheet(schema: dict, name: str) -> dict:
    return next(sheet for sheet in schema["sheets"] if sheet["sheet"] == name)


def test_confirmed_per_sheet_header_rows_control_schema_and_analysis(tmp_path, monkeypatch):
    """A confirmed exact-hash plan must yield 95 indexed proteomics rows,
    expose gene/symbol/pathway, preserve both repeated metabolomics blocks,
    and retain transcriptomics' physical-row-1 header without mutating bytes.
    Under every repeated condition label, the plain name must read the cells of
    the AVERAGE block and the `.1` name those of the STDEV block. The fixture
    annotates exactly five proteins to `pathway_c` (`other pathway_c` is a
    distinct label). Its sym041 protein maps to a gene whose transcript value is
    the one in that gene's row, and its sym042 protein has no transcript row."""
    executors, workbook, schema_dir = _executors(tmp_path, monkeypatch)
    hash_before = _sha256(workbook)
    _confirm_read_plan(executors)

    schema = json.loads(executors["analyze_schema"](file_path=WORKBOOK_NAME))
    full_schema = data_sensemaker.load_schema(str(workbook), data_dir=str(schema_dir))
    matrix, _metadata = load_matrix_with_metadata(
        str(workbook), sheet="proteomics", schema_dir=str(schema_dir)
    )
    transcripts, _transcript_metadata = load_matrix_with_metadata(
        str(workbook), sheet="transcriptomics", schema_dir=str(schema_dir)
    )
    metabolites, _metabolite_metadata = load_matrix_with_metadata(
        str(workbook), sheet="metabolomics", schema_dir=str(schema_dir)
    )
    pathway_matches = json.loads(executors["find_features_by_annotation"](
        annotation_file=WORKBOOK_NAME,
        query_terms_json='["pathway_c"]',
        annotation_columns_json='["pathway"]',
        match_mode="exact",
        sheet="proteomics",
    ))
    symbol_matches = json.loads(executors["find_features_by_annotation"](
        annotation_file=WORKBOOK_NAME,
        query_terms_json='["sym041", "sym042"]',
        annotation_columns_json='["symbol"]',
        match_mode="exact",
        sheet="proteomics",
    ))

    proteomics = _sheet(full_schema, "proteomics")
    metabolomics = _sheet(full_schema, "metabolomics")
    transcriptomics = _sheet(full_schema, "transcriptomics")
    metabolite_names = [entry["name"] for entry in metabolomics["sample_columns"]]
    gene_by_symbol = {match["matched_queries"][0]: match["feature_id"] for match in symbol_matches["matches"]}
    cells = openpyxl.load_workbook(workbook)
    _banner, metabolite_header, *metabolite_rows = cells["metabolomics"].iter_rows(values_only=True)
    condition_labels = metabolite_header[2:14]
    assert _sheet(schema, "proteomics")["n_features"] == 95
    assert proteomics["feature_id_column"] == "gene"
    assert {"gene", "symbol", "pathway"} <= set(proteomics["columns"])
    assert proteomics["feature_index_name"] != "Unnamed: 0"
    assert matrix.shape[0] == 95
    assert pathway_matches["n_matches"] == 5
    assert symbol_matches["feature_ids"] == ["GENE0041", "GENE0042"]
    assert gene_by_symbol == {"sym041": "GENE0041", "sym042": "GENE0042"}
    assert cells["transcriptomics"]["A42"].value == "GENE0041"
    assert "GENE0041" in transcripts.index
    assert transcripts.loc["GENE0041", "C_m3"] == cells["transcriptomics"]["M42"].value
    assert "GENE0042" not in transcripts.index
    assert "A_wt" in metabolite_names and "A_wt.1" in metabolite_names
    assert len(metabolite_names) == len(set(metabolite_names))
    for offset, label in enumerate(condition_labels):
        assert metabolites[label].tolist() == [row[2 + offset] for row in metabolite_rows]
        assert metabolites[f"{label}.1"].tolist() == [row[15 + offset] for row in metabolite_rows]
    assert transcriptomics["feature_id_column"] == "Gene_ID"
    assert full_schema["read_plan"]["sheet_header_rows"] == SHEET_HEADER_ROWS
    assert _sha256(workbook) == hash_before


def test_confirmed_plan_replaces_contradictory_cached_schema(tmp_path, monkeypatch):
    """A schema cached from the default header must report 96 rows first,
    then be regenerated to 95 after the same-hash profile is confirmed."""
    executors, workbook, schema_dir = _executors(tmp_path, monkeypatch)
    stale = json.loads(executors["analyze_schema"](file_path=WORKBOOK_NAME))
    _confirm_read_plan(executors)

    reconciled = json.loads(executors["get_schema"](file_path=WORKBOOK_NAME))
    cached = data_sensemaker.load_schema(str(workbook), data_dir=str(schema_dir))

    assert _sheet(stale, "proteomics")["n_features"] == 96
    assert _sheet(reconciled, "proteomics")["n_features"] == 95
    assert _sheet(cached, "proteomics")["feature_index_name"] == "gene"


def test_draft_plan_is_advisory_until_confirmed(tmp_path, monkeypatch):
    """Saving a draft alone must not silently change deterministic reads;
    only confirmation promotes its bounded header map into an effective plan."""
    executors, _workbook, _schema_dir = _executors(tmp_path, monkeypatch)
    executors["file_profile"](
        op="save_draft",
        file_path=WORKBOOK_NAME,
        profile_json=_profile_json(),
    )

    schema = json.loads(executors["analyze_schema"](file_path=WORKBOOK_NAME))

    assert _sheet(schema, "proteomics")["n_features"] == 96


def test_ordinary_csv_and_spreadsheets_keep_default_headers(tmp_path, monkeypatch):
    """With no confirmed header plan, CSV, single-sheet XLSX, and ordinary
    multi-sheet XLSX inputs must continue treating physical row 1 as headers:
    every sheet keeps its two data rows and the names written in row 1."""
    monkeypatch.setattr(
        data_sensemaker,
        "_infer_schema_semantically",
        _deterministic_semantic_schema,
    )
    monkeypatch.setattr(
        data_sensemaker,
        "_infer_sheet_purposes",
        lambda schema: {sheet["sheet"]: "fixture" for sheet in schema["sheets"]},
    )
    frame = pd.DataFrame({"id": ["a", "b"], "value": [1.0, 2.0]})
    csv_path = tmp_path / "ordinary.csv"
    single_path = tmp_path / "single.xlsx"
    multi_path = tmp_path / "multi.xlsx"
    frame.to_csv(csv_path, index=False)
    frame.to_excel(single_path, index=False)
    with pd.ExcelWriter(multi_path) as writer:
        frame.to_excel(writer, sheet_name="first", index=False)
        frame.to_excel(writer, sheet_name="second", index=False)

    schemas = [
        data_sensemaker.ingest_file(str(csv_path), data_dir=str(tmp_path / "csv-schema")),
        data_sensemaker.ingest_file(str(single_path), data_dir=str(tmp_path / "single-schema")),
        data_sensemaker.ingest_file(str(multi_path), data_dir=str(tmp_path / "multi-schema")),
    ]

    assert [[sheet["n_rows"] for sheet in schema["sheets"]] for schema in schemas] == [
        [2],
        [2],
        [2, 2],
    ]
    assert all("read_plan" not in schema for schema in schemas)
    for schema in schemas:
        for sheet in schema["sheets"]:
            assert set(sheet["columns"]) == {"id", "value"}
            assert sheet["feature_id_column"] == "id"


def test_confirmed_csv_plan_canonicalizes_filename_key_to_default(tmp_path, monkeypatch):
    """A single CSV header-row key written as the filename must canonicalize
    to ``default`` so schema generation and analysis read the same two rows."""
    executors, csv_path, schema_dir = _banner_csv_executors(tmp_path, monkeypatch)
    _confirm_csv_plan(executors, csv_path.name, csv_path.name)

    summary = json.loads(executors["analyze_schema"](file_path=csv_path.name))
    cached = data_sensemaker.load_schema(str(csv_path), data_dir=str(schema_dir))
    matrix, _metadata = load_matrix_with_metadata(
        str(csv_path),
        schema_dir=str(schema_dir),
    )
    effective_plan = file_profiles.confirmed_tabular_read_plan(
        str(csv_path),
        schema_dir=str(schema_dir),
    )

    assert _sheet(summary, "default")["n_features"] == 2
    assert cached["read_plan"] == {"sheet_header_rows": {"default": 2}}
    assert effective_plan == {"sheet_header_rows": {"default": 2}}
    assert list(matrix.index) == ["a", "b"]


def test_analysis_refuses_withdrawn_plan_until_schema_is_regenerated(
    tmp_path,
    monkeypatch,
):
    """Withdrawing a confirmed plan must stop analysis without an LLM call or
    schema inference; explicit analyze_schema then runs inference and replaces
    the old confirmed schema with a draft."""
    executors, csv_path, schema_dir = _banner_csv_executors(tmp_path, monkeypatch)
    _confirm_csv_plan(executors, csv_path.name, "default")
    executors["analyze_schema"](file_path=csv_path.name)
    executors["confirm_schema"](file_path=csv_path.name, user_id="researcher")
    profile = file_profiles.get(str(csv_path), schema_dir=str(schema_dir))
    corrected_guidance = dict(profile["read_guidance"])
    corrected_guidance.pop("sheet_header_rows")
    executors["file_profile"](
        op="confirm",
        file_path=csv_path.name,
        corrections_json=json.dumps({"read_guidance": corrected_guidance}),
        user_id="researcher",
    )
    inferred_columns = _record_inference(monkeypatch)
    llm_calls_before = core_utils.api_call_counter

    with pytest.raises(
        data_sensemaker.SchemaReconciliationRequired,
        match="confirmed.*cannot carry.*analyze_schema",
    ):
        executors["run_pca"](file_path=csv_path.name)
    assert inferred_columns == []
    assert core_utils.api_call_counter == llm_calls_before

    schema_path = schema_dir / "schema__banner.json"
    refused_schema = json.loads(schema_path.read_text())
    executors["analyze_schema"](file_path=csv_path.name)
    regenerated_schema = json.loads(schema_path.read_text())
    assert inferred_columns != []
    assert refused_schema["confirmed"] is True
    assert refused_schema["read_plan"] == {"sheet_header_rows": {"default": 2}}
    assert regenerated_schema["confirmed"] is False
    assert "read_plan" not in regenerated_schema


@pytest.mark.parametrize(
    ("sheet_header_rows", "message"),
    [
        ({"default": 1001}, "between 1 and 1000"),
        ({f"sheet-{index}": 1 for index in range(101)}, "at most 100 sheets"),
    ],
)
def test_ingest_file_enforces_read_plan_bounds(
    tmp_path,
    monkeypatch,
    sheet_header_rows,
    message,
):
    """Direct ingestion rejects header rows above 1000 and plans above 100
    sheets before any semantic inference or file parsing can begin. The file is
    not valid text, so parsing it first would raise a decoding error instead."""
    csv_path = tmp_path / "bounded.csv"
    csv_path.write_bytes(b"id,value\n\xff\xfe,1\n")
    inferred_columns = _record_inference(monkeypatch)

    with pytest.raises(ValueError, match=message):
        data_sensemaker.ingest_file(
            str(csv_path),
            data_dir=str(tmp_path / "schemas"),
            read_plan={"sheet_header_rows": sheet_header_rows},
        )
    assert inferred_columns == []
