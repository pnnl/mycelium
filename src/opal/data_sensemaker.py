"""Ingest a data file and produce the schema JSON that every downstream
analysis tool reads to find feature_id, sample columns, conditions, and
timepoints.

Strategy: read the file with pandas, optionally applying a bounded per-sheet
physical header-row plan supplied by the workspace tool boundary, then ask the
LLM to label each column's role and infer conditions/timepoints. Multi-sheet
xlsx files get one classified entry per sheet plus a one-line `purpose` per
sheet so the agent can map user intent to the right sheet. The effective read
plan is recorded in the schema so downstream analysis repeats the same read.
Schemas are written as drafts (confirmed=False; promotion to confirmed happens
in the ``confirm_schema`` workspace executor, not in this module).

Entry points:
  ingest_file(path)  read a file, write schema__{name}.json.
  load_schema(path)  load the cached schema, self-healing on content
                      drift: backfills source_sha256 onto legacy schemas
                      that predate hash tracking, and re-ingests (even a
                      confirmed schema) when the file's current content no
                      longer matches its cached hash.

Fails loudly if Bedrock creds are missing — no structural-only fallback. This
module does not guess header offsets: absent an externally validated plan,
physical row 1 remains the header for compatibility.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional

import pandas as pd


_READ_PLAN_UNSET = object()
_MAX_PLANNED_SHEETS = 100
_MAX_HEADER_ROW = 1000


class SchemaReconciliationRequired(RuntimeError):
    """Raised when analysis must wait for explicit schema regeneration."""


# ── Data Preview Extraction ──

def _extract_preview(df: pd.DataFrame) -> str:
    lines = [f"Shape: {df.shape[0]} rows x {df.shape[1]} columns", ""]
    lines.append(f"ALL {len(df.columns)} COLUMNS:")
    for col in df.columns:
        vals = df[col].dropna().head(3).tolist()
        vals_str = ", ".join(str(v)[:40] for v in vals)
        lines.append(f"  {col}  [{df[col].dtype}]  {vals_str}")
    return "\n".join(lines)


# ── LLM-based semantic inference ──

SCHEMA_PROMPT = """\
You are given a tabular data file. Identify three things:

1. The single column that uniquely identifies each row (the feature_id).
2. The columns that are categorical/textual annotations describing the row.
3. The sample-measurement columns and their experimental design (condition,
   timepoint, replicate inferred from each column's name).

Everything not in (1) or (2) is implicitly a sample-value column — you do
NOT need to list every column. Roles are: feature_id, annotation, sample_value.

Return ONE JSON object (no markdown, no commentary):

{
  "feature_id_column": "<column_name or null>",
  "annotation_columns": ["<column_name>", ...],
  "sample_metadata": [
    {"name": "<sample column name>", "condition": "<value>", "timepoint": "<value>", "replicate": "<value>"}
  ],
  "conditions": ["<unique conditions inferred from sample column names, if any>"],
  "timepoints": ["<unique timepoints, as strings>"],
  "data_type": "<short label, e.g. proteomics, lipidomics, catalysis_screen, unknown>",
  "notes": "<brief: data range, transformations, anything notable>"
}

Rules:
- "feature_id_column" is exactly one column or null if none qualifies.
- "annotation_columns" excludes the feature_id_column.
- "sample_metadata" may be empty for wide files; include it only when you can
  infer sample design compactly without risking truncated JSON.
- If the preview has more than 30 columns, "sample_metadata" MUST be [].
  Still fill "conditions" and "timepoints" from the column-name patterns.
- Leave "conditions" or "timepoints" empty if the design has none.

DATA PREVIEW:
"""


def _normalize_condition(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    canonical = {
        "ctrl": "Control",
        "control": "Control",
        "low": "Low_nitrogen",
        "low nitrogen": "Low_nitrogen",
        "low_nitrogen": "Low_nitrogen",
        "osc": "Oscillation",
        "oscillation": "Oscillation",
    }
    return canonical.get(text.lower().replace("-", "_"), text)


def _normalize_timepoint(value: Any) -> Optional[str]:
    if value is None:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if not match:
        return None
    return match.group(0)


def _metadata_from_column_name(column_name: str) -> Dict[str, str]:
    patterns = [
        # Numeric replicate, named condition, then timepoint.
        r"(?:^|_)(?P<replicate>\d+)_(?P<condition>Control|Low|Oscillation)_(?P<timepoint>\d+(?:\.\d+)?)(?:_|$)",
        # Named condition, timepoint with an hour suffix, then replicate.
        r"(?:^|_)(?P<condition>Ctrl|Low|Osc)_(?P<timepoint>\d+(?:\.\d+)?)hr_(?P<replicate>\d+)(?:_|$)",
        # Carbon source, timepoint, hour token, then a letter replicate.
        r"(?:^|_)(?P<condition>Gluconate|Glucose)_(?P<timepoint>\d+)_h_(?P<replicate>[A-Z])(?:_|$)",
        # Aggregate comparison columns such as Mean_KT 2440_Glucose_12 hr.
        r"(?P<condition>KT .+?_(?:Glucose|Gluconate))_(?P<timepoint>\d+)\s*hr",
    ]
    for pattern in patterns:
        match = re.search(pattern, column_name)
        if not match:
            continue
        metadata: Dict[str, str] = {}
        condition = _normalize_condition(match.groupdict().get("condition"))
        timepoint = _normalize_timepoint(match.groupdict().get("timepoint"))
        replicate = match.groupdict().get("replicate")
        if condition:
            metadata["condition"] = condition
        if timepoint:
            metadata["timepoint"] = timepoint
        if replicate:
            metadata["replicate"] = str(replicate)
        return metadata
    return {}


def _merge_ordered(values: List[Any], *, normalizer) -> List[str]:
    merged: List[str] = []
    seen = set()
    for value in values:
        normalized = normalizer(value)
        if normalized is None or normalized in seen:
            continue
        seen.add(normalized)
        merged.append(normalized)
    return merged


def _looks_like_lipidomics(df: pd.DataFrame) -> bool:
    first_col = str(df.columns[0]).lower() if len(df.columns) else ""
    if "metabolite" not in first_col:
        return False
    examples = " ".join(str(v) for v in df.iloc[:20, 0].dropna().tolist())
    lipid_tokens = ("Cer ", "TAG", "DAG", "LPC", "PC ", "PE ", "FA ", "Docosenamide")
    return any(token in examples for token in lipid_tokens)


def _infer_schema_semantically(df: pd.DataFrame) -> Dict[str, Any]:
    """Ask the LLM to identify feature_id + annotation columns; every
    other column is implicitly sample_value. Avoids per-column enumeration
    so wide files (thousands of proteomics columns) don't overflow output.
    """
    from opal.core_utils import llm_call

    raw = llm_call(
        task_prompt=SCHEMA_PROMPT + _extract_preview(df),
        sys_prompt="You respond only with valid JSON.",
        parse_json=True,
        reasoning_effort="high",
    )

    feature_id_column  = raw.get("feature_id_column")
    annotation_set     = set(raw.get("annotation_columns", []) or [])
    sample_metadata    = raw.get("sample_metadata", []) or []
    sample_meta_by_name = {s["name"]: s for s in sample_metadata if "name" in s}

    columns: Dict[str, Dict[str, str]] = {}
    sample_columns = []
    annotation_columns = []
    for col_name in df.columns:
        col_str = str(col_name)
        if col_str == feature_id_column:
            columns[col_str] = {"role": "feature_id"}
        elif col_str in annotation_set:
            columns[col_str] = {"role": "annotation"}
            annotation_columns.append(col_str)
        else:
            columns[col_str] = {"role": "sample_value"}
            entry = {"name": col_str}
            meta = {
                **sample_meta_by_name.get(col_str, {}),
                **_metadata_from_column_name(col_str),
            }
            for k in ("condition", "timepoint", "replicate"):
                if k in meta:
                    if k == "condition":
                        normalized_condition = _normalize_condition(meta[k])
                        if normalized_condition:
                            entry[k] = normalized_condition
                    elif k == "timepoint":
                        normalized_timepoint = _normalize_timepoint(meta[k])
                        if normalized_timepoint:
                            entry[k] = normalized_timepoint
                    else:
                        entry[k] = str(meta[k])
            sample_columns.append(entry)

    data_type = raw.get("data_type", "unknown")
    if _looks_like_lipidomics(df):
        data_type = "lipidomics"

    condition_values = list(raw.get("conditions", []) or [])
    condition_values.extend(s.get("condition") for s in sample_columns)
    timepoint_values = list(raw.get("timepoints", []) or [])
    timepoint_values.extend(s.get("timepoint") for s in sample_columns)

    return {
        "columns":            columns,
        "feature_id_column":  feature_id_column,
        "data_type":          data_type,
        "sample_columns":     sample_columns,
        "annotation_columns": annotation_columns,
        "conditions":         _merge_ordered(condition_values, normalizer=_normalize_condition),
        "timepoints":         _merge_ordered(timepoint_values, normalizer=_normalize_timepoint),
        "data_notes":         raw.get("notes", ""),
    }


# ── Schema Enrichment ──

def _enrich_schema(df: pd.DataFrame, inferred: Dict[str, Any], sheet_name: str) -> Dict[str, Any]:
    sample_names = [s["name"] for s in inferred.get("sample_columns", [])]
    valid_samples = [s for s in sample_names if s in df.columns]

    base = {
        "sheet":     sheet_name,
        "n_rows":    int(df.shape[0]),
        "n_columns": int(df.shape[1]),
    }

    if not valid_samples:
        # Annotation-only files (no sample columns by design — e.g. UniProt
        # annotation csv with KEGG/GO/Pathway columns) still have a feature_id.
        # Propagate the LLM's pick so pathway_enrichment can use it.
        fid = inferred.get("feature_id_column")
        feature_index_name = fid if fid and fid in df.columns else "(row index)"
        return {
            **base,
            "status": "no_recognizable_samples",
            "feature_index_name": feature_index_name,
            "columns": df.columns.tolist()[:20],
            "inferred": inferred,
        }

    data_matrix = df[valid_samples]
    numeric_matrix = data_matrix.apply(pd.to_numeric, errors="coerce")
    numeric_values = numeric_matrix.stack().dropna()
    na_count = int(numeric_matrix.isna().sum().sum())
    total_values = int(data_matrix.size)
    median_val = float(numeric_values.median()) if not numeric_values.empty else 0.0
    if numeric_values.empty:
        value_range = [0.0, 0.0]
    else:
        value_range = [
            round(float(numeric_values.min()), 4),
            round(float(numeric_values.max()), 4),
        ]

    feature_id_column = inferred.get("feature_id_column")
    if feature_id_column and feature_id_column in df.columns:
        feature_names_sample = df[feature_id_column].head(5).tolist()
        feature_index_name = feature_id_column
    else:
        feature_names_sample = []
        feature_index_name = "(row index)"

    return {
        **base,
        "status":               "ok",
        "data_type":            inferred.get("data_type", "unknown"),
        "n_features":           data_matrix.shape[0],
        "n_samples":            data_matrix.shape[1],
        "conditions":           inferred.get("conditions", []),
        "n_conditions":         len(inferred.get("conditions", [])),
        "timepoints":           inferred.get("timepoints", []),
        "n_timepoints":         len(inferred.get("timepoints", [])),
        "annotation_columns":   inferred.get("annotation_columns", []),
        "n_annotation_columns": len(inferred.get("annotation_columns", [])),
        "columns":              inferred.get("columns", {}),
        "feature_id_column":    feature_id_column,
        "feature_index_name":   feature_index_name,
        "feature_names_sample": feature_names_sample,
        "na_count":             na_count,
        "na_fraction":          round(na_count / total_values, 4) if total_values > 0 else 0,
        "likely_log2_transformed": 10 < median_val < 35,
        "value_range": value_range,
        "sample_columns": inferred["sample_columns"],
        "notes":          inferred.get("data_notes", ""),
    }


# ── Public API ──

SHEET_PURPOSE_PROMPT = """\
You are looking at a multi-sheet spreadsheet. Several sheets share most of
their column structure but represent different views of the underlying
experiment (e.g. one sheet aggregates by strain, another by timepoint,
another by carbon source; one sheet holds the canonical normalized matrix).

For each sheet, write a SHORT one-line purpose describing how it differs
from the others — what axis of comparison or aggregation it represents, or
whether it is the canonical/normalized matrix, or annotation/metadata only.
The purpose must be useful to an analyst deciding which sheet to use for a
given analysis (PCA, differential, clustering, enrichment).

Return ONLY a JSON object mapping sheet name to purpose string. No prose
around it. Example:
{
  "Comp Strain": "Per-strain aggregation; samples grouped along strain axis with carbon and timepoint held mixed.",
  "Comp Time":   "Per-timepoint aggregation; samples grouped along the time axis.",
  "Normalized Data": "Canonical normalized expression matrix; the default sheet for PCA or clustering.",
  "Sheet1":      "Single metadata/labels column; not analysis-grade."
}

Sheets:
"""


def _infer_sheet_purposes(schema: Dict[str, Any]) -> Dict[str, str]:
    """One LLM call that produces a one-line `purpose` per sheet, so the
    chat agent can pick a sheet by intent ("compare strains" → Comp Strain)
    instead of bare name matching. Skipped for single-sheet files.
    """
    from opal.core_utils import llm_call

    payload_sheets = []
    for s in schema["sheets"]:
        payload_sheets.append({
            "sheet":              s.get("sheet"),
            "status":             s.get("status"),
            "data_type":          s.get("data_type"),
            "n_features":         s.get("n_features", 0),
            "n_samples":          s.get("n_samples", 0),
            "conditions":         s.get("conditions") or [],
            "timepoints":         s.get("timepoints") or [],
            "annotation_columns": s.get("annotation_columns") or [],
            "sample_columns_preview": [c.get("name") for c in (s.get("sample_columns") or [])[:6]],
        })

    raw = llm_call(
        task_prompt=SHEET_PURPOSE_PROMPT + json.dumps(payload_sheets, indent=2),
        sys_prompt="You respond only with valid JSON.",
        parse_json=True,
        reasoning_effort="high",
    )

    if not isinstance(raw, dict):
        raise ValueError(
            f"LLM returned non-dict for sheet purposes: {type(raw).__name__}. "
            f"Expected {{sheet_name: purpose_string}}."
        )
    return {str(k): str(v) for k, v in raw.items()}


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_read_plan(
    read_plan: Optional[Dict[str, Any]],
    *,
    file_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not read_plan:
        return None
    sheet_header_rows = read_plan.get("sheet_header_rows")
    if not isinstance(sheet_header_rows, dict) or not sheet_header_rows:
        raise ValueError("read_plan.sheet_header_rows must be a non-empty object")
    if len(sheet_header_rows) > _MAX_PLANNED_SHEETS:
        raise ValueError(
            f"read_plan.sheet_header_rows may contain at most {_MAX_PLANNED_SHEETS} sheets"
        )
    normalized: Dict[str, int] = {}
    for sheet_name, physical_row in sheet_header_rows.items():
        if not isinstance(sheet_name, str) or not sheet_name.strip():
            raise ValueError("read_plan sheet names must be non-empty strings")
        if isinstance(physical_row, bool) or not isinstance(physical_row, int):
            raise ValueError("read_plan physical header rows must be integers")
        if physical_row < 1 or physical_row > _MAX_HEADER_ROW:
            raise ValueError(
                "read_plan physical header rows must be between "
                f"1 and {_MAX_HEADER_ROW}"
            )
        normalized[sheet_name] = physical_row
    if file_path and Path(file_path).suffix.lower() == ".csv":
        if len(normalized) != 1:
            raise ValueError("CSV read plans must contain exactly one header row")
        normalized = {"default": next(iter(normalized.values()))}
    return {"sheet_header_rows": normalized}


def _pandas_header(read_plan: Optional[Dict[str, Any]], sheet_name: str) -> int:
    if read_plan is None:
        return 0
    physical_row = read_plan["sheet_header_rows"].get(sheet_name, 1)
    return physical_row - 1


def _validate_planned_sheets(
    read_plan: Optional[Dict[str, Any]],
    available_sheets: List[str],
) -> None:
    if read_plan is None:
        return
    planned = set(read_plan["sheet_header_rows"])
    unknown = planned - set(available_sheets)
    if unknown:
        raise ValueError(
            f"read_plan names unknown sheet(s) {sorted(unknown)}; "
            f"available sheets: {available_sheets}"
        )


def _reingest_or_raise(
    file_path: str,
    data_dir: Optional[str],
    read_plan: Any,
    cached_schema: Dict[str, Any],
    reason: str,
    reingest_on_mismatch: bool,
) -> Dict[str, Any]:
    if not reingest_on_mismatch:
        confirmation_note = ""
        if cached_schema.get("confirmed"):
            confirmation_note = (
                " The cached schema is confirmed, but that confirmation cannot "
                "carry across a changed file or reading plan."
            )
        file_name = Path(file_path).name
        raise SchemaReconciliationRequired(
            f"Schema reconciliation required for {file_name}: {reason}."
            f"{confirmation_note} Run analyze_schema for this file before "
            "analysis; regeneration produces a draft whose column roles must "
            "be reviewed with confirm_schema."
        )
    if read_plan is _READ_PLAN_UNSET:
        return ingest_file(file_path, data_dir=data_dir)
    return ingest_file(file_path, data_dir=data_dir, read_plan=read_plan)


def ingest_file(
    file_path: str,
    data_dir: Optional[str] = None,
    read_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read a CSV or XLSX, infer its schema, write schema__{filename}.json
    into data_dir (defaults to the file's own directory), and return the
    schema dict. Raises FileNotFoundError if the file is missing.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    target_dir = Path(data_dir) if data_dir else path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    classify = _infer_schema_semantically
    effective_read_plan = _normalize_read_plan(read_plan, file_path=str(path))

    schema = {
        "file":            str(path.name),
        "file_path":       str(path.absolute()),
        "ingested_at":     datetime.now(timezone.utc).isoformat(),
        "file_size_bytes": path.stat().st_size,
        "source_sha256":   _sha256_file(str(path.absolute())),
        # Schemas are drafts until the dataset owner confirms via the
        # confirm_schema MCP tool. Downstream planners should treat
        # confirmed=False as "verify before relying on column roles."
        "confirmed":       False,
        "confirmed_by":    None,
        "confirmed_at":    None,
        "sheets":          [],
    }
    if effective_read_plan is not None:
        schema["read_plan"] = effective_read_plan

    if path.suffix == ".csv":
        # Read WITHOUT index_col=0. The LLM picks the feature_id column
        # by inspecting all column names + values, instead of pandas
        # silently promoting whatever column is leftmost.
        _validate_planned_sheets(effective_read_plan, ["default"])
        df = pd.read_csv(
            file_path,
            header=_pandas_header(effective_read_plan, "default"),
        )
        schema["sheets"].append(_enrich_schema(df, classify(df), "default"))
        schema["file_type"] = "csv"

    elif path.suffix in (".xlsx", ".xls"):
        xls = pd.ExcelFile(file_path)
        schema["file_type"] = "excel"
        schema["sheet_names"] = xls.sheet_names
        _validate_planned_sheets(effective_read_plan, xls.sheet_names)

        for sheet_name in xls.sheet_names:
            df = pd.read_excel(
                file_path,
                sheet_name=sheet_name,
                header=_pandas_header(effective_read_plan, sheet_name),
            )
            if df.empty:
                schema["sheets"].append({
                    "sheet": sheet_name, "status": "empty",
                    "n_rows": 0, "n_columns": 0,
                })
                continue
            schema["sheets"].append(_enrich_schema(df, classify(df), sheet_name))
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}. Supported: .csv, .xlsx, .xls")

    ok_sheets = [s for s in schema["sheets"] if s.get("status") == "ok"]
    schema["n_sheets_with_data"] = len(ok_sheets)
    schema["total_features"] = sum(s.get("n_features", 0) for s in ok_sheets)
    schema["total_samples"] = max((s.get("n_samples", 0) for s in ok_sheets), default=0)

    # Per-sheet purpose: one LLM call that gives the agent a semantic anchor
    # for picking sheets by intent rather than by name pattern matching.
    # Skip for single-sheet files (the purpose is implicit).
    if len(schema["sheets"]) > 1:
        purposes = _infer_sheet_purposes(schema)
        for s in schema["sheets"]:
            s["purpose"] = purposes.get(s.get("sheet"), "")
    else:
        for s in schema["sheets"]:
            s["purpose"] = ""

    schema_path = target_dir / f"schema__{path.stem}.json"
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    schema["schema_path"] = str(schema_path)
    return schema


def load_schema(
    file_path: str,
    data_dir: Optional[str] = None,
    read_plan: Any = _READ_PLAN_UNSET,
    *,
    reingest_on_mismatch: bool = True,
) -> Dict[str, Any]:
    """Load a cached schema and reconcile supplied content/read identities.

    Legacy schemas get a hash backfilled without an LLM call unless a supplied
    effective read plan contradicts them. Changed bytes or a contradictory
    plan force re-ingestion, even for a previously confirmed schema. Callers
    running in non-LLM worker lanes can set reingest_on_mismatch=False to raise
    SchemaReconciliationRequired instead. Omitting read_plan preserves the
    historical hash-only behavior. Raises FileNotFoundError if no schema has
    ever been written for this file.
    """
    path = Path(file_path)
    target_dir = Path(data_dir) if data_dir else path.parent
    schema_path = target_dir / f"schema__{path.stem}.json"

    if not schema_path.exists():
        raise FileNotFoundError(
            f"No schema found for {path.name}. "
            f"Expected at {schema_path}. Run analyze_schema first."
        )

    with open(schema_path) as f:
        schema = json.load(f)

    if not path.exists():
        # Can't hash a file that's gone -- return the last-known schema.
        return schema

    current_hash = _sha256_file(str(path.absolute()))
    cached_hash = schema.get("source_sha256")
    expected_read_plan = (
        _READ_PLAN_UNSET
        if read_plan is _READ_PLAN_UNSET
        else _normalize_read_plan(read_plan, file_path=str(path))
    )

    if (
        cached_hash is None
        and expected_read_plan is not _READ_PLAN_UNSET
        and schema.get("read_plan") != expected_read_plan
    ):
        return _reingest_or_raise(
            file_path,
            data_dir,
            expected_read_plan,
            schema,
            "the legacy cached schema does not record the effective read plan",
            reingest_on_mismatch,
        )

    if cached_hash is None:
        schema["source_sha256"] = current_hash
        with open(schema_path, "w") as f:
            json.dump(schema, f, indent=2)
        return schema

    if cached_hash != current_hash:
        return _reingest_or_raise(
            file_path,
            data_dir,
            expected_read_plan,
            schema,
            "the source content hash changed",
            reingest_on_mismatch,
        )

    if (
        expected_read_plan is not _READ_PLAN_UNSET
        and schema.get("read_plan") != expected_read_plan
    ):
        return _reingest_or_raise(
            file_path,
            data_dir,
            expected_read_plan,
            schema,
            "the cached schema read plan differs from the effective confirmed plan",
            reingest_on_mismatch,
        )

    return schema


def get_sample_columns(schema: Dict[str, Any], sheet: str = "default",
                       condition: Optional[str] = None,
                       timepoint: Optional[str] = None) -> List[str]:
    """Extract sample column names from a schema, with optional filtering."""
    for s in schema["sheets"]:
        if s["sheet"] == sheet and s.get("status") == "ok":
            cols = s["sample_columns"]
            if condition:
                cols = [c for c in cols if c.get("condition") == condition]
            if timepoint:
                cols = [c for c in cols if c.get("timepoint") == timepoint]
            return [c["name"] for c in cols]

    available = [s["sheet"] for s in schema["sheets"]]
    raise ValueError(f"Sheet '{sheet}' not found or has no data. Available: {available}")
