"""Statistical analysis primitives — differential abundance, PCA, pathway
enrichment, temporal clustering, cross-omics correlation — that the
background investigator and chat-tier agents call to answer scientific
questions against a workspace's data files.

Strategy: every analysis function reads its data through
load_matrix_with_metadata, which loads the schema__<file>.json next to the
data file and uses it as the sole source of truth for the effective header
plan, feature ID, sample values, and annotations (no pattern matching, no
index_col=0). Multi-sheet xlsx files route through _resolve_sheet, which picks
the one sheet that satisfies the caller's constraints or raises
SheetResolutionError carrying every candidate's conditions so the agent can
disambiguate. The resolver does not call the LLM — picking a sheet by user
intent is the agent's job. All functions fail loudly: bad inputs raise with
diagnostic context rather than silently degrading.

Entry points:
  load_matrix_with_metadata(path, ...)
                                  read file + schema, return (matrix, sample_meta).
  differential_abundance(file, condition_a, condition_b, ...)
                                  t-test between two condition groups.
  pca_analysis(file, ...)         PCA on the sample matrix.
  pathway_enrichment(protein_ids, file, annotation_column)
                                  hypergeometric enrichment over annotation terms.
  find_features_by_annotation(file, query_terms, ...)
                                  deterministic concept-to-feature grounding.
  temporal_clustering(file, condition, n_clusters, ...)
                                  k-means clustering across timepoints.
  cross_omics_correlation(file_a, file_b, links_file, ...)
                                  per-sample correlation across two files.
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Any, Optional
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class SheetResolutionError(ValueError):
    """Raised when a multi-sheet file's schema does not yield exactly one sheet
    for the requested analysis. Carries the candidate sheet names AND each
    candidate's available conditions/timepoints so the agent can diagnose
    whether the issue is sheet ambiguity or a typo in the condition name."""

    def __init__(
        self, file_name: str, candidates: List[str], constraints: dict,
        reason: str, candidate_details: Optional[List[Dict[str, Any]]] = None,
    ):
        self.file_name = file_name
        self.candidates = candidates
        self.constraints = constraints
        self.reason = reason
        self.candidate_details = candidate_details or []
        details_str = ""
        if candidate_details:
            details_str = " Candidate details: " + json.dumps(candidate_details)
        super().__init__(
            f"{reason} in {file_name}. "
            f"Candidate sheets: {candidates}. "
            f"Constraints tried: {constraints}.{details_str} "
            f"Re-issue the call with sheet=<one of the candidates>, or correct "
            f"the condition/timepoint names if they don't appear above."
        )


# ── Helpers ──

def _timepoint_sort_key(x) -> float:
    """Numeric sort key tolerant of suffixes ('12 hr', '24h', '3.5 hour').

    Schemas across datasets are not consistent about format: some use bare
    numbers and others use strings with units. Sort on the leading number;
    fail loudly if there is not one."""
    m = re.search(r'-?\d+\.?\d*', str(x))
    if m is None:
        raise ValueError(f"Cannot parse a numeric timepoint from {x!r}")
    return float(m.group())


# ── Schema-based file reading ──

# Known feature ID columns, checked in order. The first match becomes the row index.
# Sentinel produced by data_sensemaker._enrich_schema when df.index.name is
# None — meaning the file had no usable index column. Distinct from any
# real column name a file might use.
_NO_INDEX_SENTINEL = "(row index)"
_MISSING_ANNOTATION_VALUES = {"", "nan", "none", "na", "n/a", "\\n", "\\N", "-"}


def _load_schema(file_path: str, schema_dir: Optional[str] = None) -> dict:
    """Load the schema JSON for a data file."""
    path = Path(file_path)
    s_dir = Path(schema_dir) if schema_dir else path.parent
    schema_path = s_dir / f"schema__{path.stem}.json"

    if not schema_path.exists():
        raise FileNotFoundError(
            f"No schema file found at {schema_path}. "
            f"Run data_sensemaker.ingest_file('{file_path}') first."
        )

    with open(schema_path) as f:
        return json.load(f)


def _resolve_sheet(
    schema: dict,
    *,
    sheet: Optional[str] = None,
    conditions: Optional[Sequence[str]] = None,
    timepoints_required: bool = False,
    require_samples: bool = True,
) -> dict:
    """Pick the one sheet from a multi-sheet schema that matches the analysis.

    The schema producer (`data_sensemaker.ingest_file`) already records every
    sheet in `schema["sheets"]`. This resolver narrows that list to exactly
    one sheet using the constraints the calling analysis already has:

    - `sheet`               — explicit override; if given, must match by name.
    - `conditions`          — sheet's `conditions` must contain every name listed.
    - `timepoints_required` — sheet must have a non-empty `timepoints[]`.
    - `require_samples`     — True (default) accepts only `status=="ok"`;
                              False also accepts `"no_recognizable_samples"`
                              (annotation-only files used by enrichment).

    Returns the unique matching sheet dict. Raises `SheetResolutionError` if
    zero or multiple sheets match — caller sees the candidate sheet names so
    it can re-issue the call with `sheet=` set.
    """
    file_name = schema.get("file", "<unknown>")
    ok_statuses = ("ok",) if require_samples else ("ok", "no_recognizable_samples")

    candidates = [s for s in schema["sheets"] if s.get("status") in ok_statuses]
    constraints_tried: Dict[str, Any] = {"require_samples": require_samples}

    if sheet is not None:
        constraints_tried["sheet"] = sheet
        matched = [s for s in candidates if s.get("sheet") == sheet]
        if not matched:
            raise SheetResolutionError(
                file_name,
                [s["sheet"] for s in candidates],
                constraints_tried,
                f"No usable sheet named '{sheet}'",
            )
        if len(matched) > 1:
            raise SheetResolutionError(
                file_name,
                [s["sheet"] for s in matched],
                constraints_tried,
                f"Multiple sheets named '{sheet}' (schema is malformed)",
            )
        target = matched[0]
        # Don't trust the name alone. If the caller also passed conditions
        # or timepoint requirements, verify they hold on the named sheet —
        # otherwise downstream blows up two layers later with a less
        # actionable error.
        sheet_conditions = target.get("conditions") or []
        if conditions:
            missing = [c for c in conditions if c not in sheet_conditions]
            if missing:
                constraints_tried["conditions"] = list(conditions)
                raise SheetResolutionError(
                    file_name, [sheet], constraints_tried,
                    f"Sheet '{sheet}' does not contain condition(s) {missing}",
                    candidate_details=[{
                        "sheet": sheet,
                        "conditions": sheet_conditions,
                        "timepoints": target.get("timepoints") or [],
                    }],
                )
        if timepoints_required and not target.get("timepoints"):
            constraints_tried["timepoints_required"] = True
            raise SheetResolutionError(
                file_name, [sheet], constraints_tried,
                f"Sheet '{sheet}' has no timepoints",
                candidate_details=[{
                    "sheet": sheet,
                    "conditions": sheet_conditions,
                    "timepoints": [],
                }],
            )
        return target

    if conditions:
        constraints_tried["conditions"] = list(conditions)
        candidates = [
            s for s in candidates
            if all(c in (s.get("conditions") or []) for c in conditions)
        ]

    if timepoints_required:
        constraints_tried["timepoints_required"] = True
        candidates = [s for s in candidates if s.get("timepoints")]

    if len(candidates) == 1:
        return candidates[0]

    def _describe(s):
        return {
            "sheet": s.get("sheet"),
            "conditions": s.get("conditions") or [],
            "timepoints": s.get("timepoints") or [],
        }

    candidate_names = [s["sheet"] for s in candidates]
    if not candidates:
        # When constraints exclude every sheet, list every status="ok"
        # sheet's conditions+timepoints so the caller can spot a typo.
        all_ok = [s for s in schema["sheets"] if s.get("status") in ok_statuses]
        raise SheetResolutionError(
            file_name,
            [s["sheet"] for s in all_ok],
            constraints_tried,
            "No sheet matches the requested constraints",
            candidate_details=[_describe(s) for s in all_ok],
        )
    raise SheetResolutionError(
        file_name, candidate_names, constraints_tried,
        f"{len(candidates)} sheets match the constraints; cannot pick automatically",
        candidate_details=[_describe(s) for s in candidates],
    )


def _header_index(
    read_plan: Optional[dict],
    sheet_name: str,
    *,
    require_sheet_key: bool = False,
) -> int:
    if not read_plan:
        return 0
    sheet_header_rows = read_plan.get("sheet_header_rows") or {}
    if require_sheet_key and sheet_name not in sheet_header_rows:
        raise ValueError(
            f"read_plan has no header row for {sheet_name!r}; "
            f"available keys: {sorted(sheet_header_rows)}"
        )
    physical_row = sheet_header_rows.get(sheet_name, 1)
    return int(physical_row) - 1


def _read_raw(
    file_path: str,
    sheet_name: str = "default",
    read_plan: Optional[dict] = None,
) -> pd.DataFrame:
    """Read without index_col, replaying the schema's physical header row."""
    path = Path(file_path)
    if path.suffix == ".csv":
        return pd.read_csv(
            file_path,
            header=_header_index(
                read_plan,
                "default",
                require_sheet_key=read_plan is not None,
            ),
        )
    elif path.suffix in (".xlsx", ".xls"):
        return pd.read_excel(
            file_path,
            sheet_name=sheet_name,
            header=_header_index(read_plan, sheet_name),
        )
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


def _set_feature_index(df: pd.DataFrame, feature_index_name: str) -> pd.DataFrame:
    """Set the feature index using the column name recorded by the schema.

    The schema is the contract: data_sensemaker's LLM picks `feature_id_column`
    (mirrored as `feature_index_name`) when it ingests the file. Every
    downstream reader uses that same column, which is why differential and
    enrichment can't drift apart on which column counts as the feature ID.

    Fails loudly if the schema reports no feature column or the named column
    isn't present — no silent RangeIndex fallback, no hardcoded ID-column
    guesses.
    """
    if feature_index_name == _NO_INDEX_SENTINEL:
        raise ValueError(
            "Schema reports feature_index_name='(row index)' — the LLM could "
            "not identify a feature_id column when the file was ingested. "
            "Re-run data_sensemaker.ingest_file() against a corrected file or "
            "have the dataset owner override the role via confirm_schema."
        )
    if feature_index_name not in df.columns:
        raise ValueError(
            f"Schema's feature_index_name {feature_index_name!r} is not in the "
            f"file's columns {df.columns.tolist()[:10]}. Schema may be stale — "
            f"re-run data_sensemaker.ingest_file()."
        )
    return df.set_index(feature_index_name)


def _load_annotation_frame(
    annotation_file: str,
    schema_dir: Optional[str] = None,
    sheet: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    """Load a schema-indexed frame that may contain annotations only."""
    path = Path(annotation_file)
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    schema = _load_schema(annotation_file, schema_dir)
    sheet_schema = _resolve_sheet(schema, sheet=sheet, require_samples=False)
    df = _read_raw(
        annotation_file,
        sheet_schema["sheet"],
        read_plan=schema.get("read_plan"),
    )
    df = _set_feature_index(df, sheet_schema["feature_index_name"])
    df.index = df.index.astype(str)
    return df, sheet_schema


def _is_missing_annotation(value: Any) -> bool:
    if pd.isna(value):
        return True
    text = str(value).strip()
    return text in _MISSING_ANNOTATION_VALUES or text.lower() in _MISSING_ANNOTATION_VALUES


def _split_annotation_terms(value: Any, annotation_column: str) -> set[str]:
    """Return feature-level annotation terms from one cell.

    GO-style fields often contain several identifiers or names in one cell.
    Pathway names also contain commas, so comma splitting is restricted to
    columns whose names look like GO fields. ORA then counts features bearing
    each term, not raw term occurrences.
    """
    if _is_missing_annotation(value):
        return set()

    text = str(value).strip()
    # Schemas consistently name Gene Ontology columns with "go" tokens
    # (goName, goAcc, Gene_Ontology_*). Restrict comma splitting to those
    # fields so pathway names with internal commas stay intact.
    if "go" in annotation_column.lower():
        delimiter = ";" if ";" in text else ","
        pieces = re.split(rf"\s*{re.escape(delimiter)}\s*", text)
    else:
        pieces = re.split(r"\s*(?:;|\|)\s*", text)

    terms = {piece.strip() for piece in pieces if piece.strip()}
    return {
        term for term in terms
        if term not in _MISSING_ANNOTATION_VALUES
        and term.lower() not in _MISSING_ANNOTATION_VALUES
    }


def _annotation_columns_from_schema(df: pd.DataFrame, sheet_schema: dict) -> list[str]:
    columns = [
        col for col in sheet_schema.get("annotation_columns", [])
        if col in df.columns
    ]
    if columns:
        return columns
    return [
        col for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]


def _match_annotation_text(
    text: str,
    query: str,
    match_mode: str,
    case_sensitive: bool,
) -> bool:
    if match_mode == "regex":
        flags = 0 if case_sensitive else re.IGNORECASE
        return re.search(query, text, flags=flags) is not None
    if match_mode == "exact":
        if case_sensitive:
            return text == query
        return text.lower() == query.lower()
    if match_mode == "contains":
        if case_sensitive:
            return query in text
        return query.lower() in text.lower()
    raise ValueError(
        f"Unknown match_mode {match_mode!r}. Supported: contains, exact, regex."
    )


def load_matrix_with_metadata(
    file_path: str,
    sheet: Optional[str] = None,
    schema_dir: Optional[str] = None,
    *,
    conditions: Optional[Sequence[str]] = None,
    timepoints_required: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load an omics data file using its schema.

    The schema file is the single source of truth for which columns are samples
    and which are annotations. For multi-sheet xlsx files the right sheet is
    picked via `_resolve_sheet`: pass `conditions`/`timepoints_required` to
    let the resolver disambiguate from constraints, or `sheet=` as the explicit
    override.

    Returns:
        (data_matrix, sample_metadata) where data_matrix has samples as columns
        and features as rows, and sample_metadata has one row per sample.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    schema = _load_schema(file_path, schema_dir)
    sheet_schema = _resolve_sheet(
        schema,
        sheet=sheet,
        conditions=conditions,
        timepoints_required=timepoints_required,
    )

    # Read raw — no index_col
    df = _read_raw(
        file_path,
        sheet_schema["sheet"],
        read_plan=schema.get("read_plan"),
    )

    # Get column lists from schema
    sample_col_entries = sheet_schema["sample_columns"]
    sample_names = [s["name"] for s in sample_col_entries]
    annotation_cols = sheet_schema.get("annotation_columns", [])

    # Set meaningful feature index — schema is the single source of truth
    df = _set_feature_index(df, sheet_schema["feature_index_name"])

    # Validate sample columns exist
    missing = [c for c in sample_names if c not in df.columns]
    if missing:
        raise ValueError(
            f"Schema lists {len(missing)} sample columns not found in {path.name}: "
            f"{missing[:5]}. Schema may be stale — re-run ingest_file()."
        )

    data_matrix = df[sample_names]
    sample_metadata = pd.DataFrame(sample_col_entries)

    if annotation_cols:
        data_matrix.attrs["annotation_columns"] = annotation_cols

    return data_matrix, sample_metadata


# ── Analysis functions ──

def differential_abundance(
    file_path: str,
    condition_a: str,
    condition_b: str,
    method: str = "ttest",
    schema_dir: Optional[str] = None,
    sheet: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Compute differential abundance between two conditions.

    Returns a ranked list of features with fold changes and p-values.

    For multi-sheet xlsx the right sheet is auto-picked from the schema: the
    sheet whose `conditions[]` contains both `condition_a` and `condition_b`.
    If multiple sheets match (or none), raises `SheetResolutionError` listing
    the candidates — re-issue with `sheet=` set.
    """
    data_matrix, sample_meta = load_matrix_with_metadata(
        file_path,
        sheet=sheet,
        schema_dir=schema_dir,
        conditions=(condition_a, condition_b),
    )

    cols_a = sample_meta[sample_meta["condition"] == condition_a]["name"].tolist()
    cols_b = sample_meta[sample_meta["condition"] == condition_b]["name"].tolist()

    if not cols_a:
        raise ValueError(
            f"No samples found for condition '{condition_a}'. "
            f"Available conditions: {sorted(sample_meta['condition'].unique().tolist())}"
        )
    if not cols_b:
        raise ValueError(
            f"No samples found for condition '{condition_b}'. "
            f"Available conditions: {sorted(sample_meta['condition'].unique().tolist())}"
        )

    results = []
    for feature in data_matrix.index:
        vals_a = data_matrix.loc[feature, cols_a].values.flatten().astype(float)
        vals_b = data_matrix.loc[feature, cols_b].values.flatten().astype(float)
        vals_a = vals_a[~np.isnan(vals_a)]
        vals_b = vals_b[~np.isnan(vals_b)]

        if len(vals_a) < 2 or len(vals_b) < 2:
            continue

        mean_a = float(np.mean(vals_a))
        mean_b = float(np.mean(vals_b))
        fold_change = mean_b - mean_a  # log2 space: difference = log2 fold change

        if method == "ttest":
            stat, pval = stats.ttest_ind(vals_a, vals_b, equal_var=False)
        else:
            raise ValueError(f"Unknown method '{method}'. Supported: 'ttest'")

        results.append({
            "feature": str(feature),
            "mean_a": round(mean_a, 4),
            "mean_b": round(mean_b, 4),
            "log2_fold_change": round(fold_change, 4),
            "p_value": round(float(pval), 6),
            "condition_a": condition_a,
            "condition_b": condition_b,
        })

    if not results:
        raise ValueError(
            f"No features had sufficient data for comparison. "
            f"condition_a ({condition_a}): {len(cols_a)} samples, "
            f"condition_b ({condition_b}): {len(cols_b)} samples"
        )

    results.sort(key=lambda x: x["p_value"])

    for i, r in enumerate(results):
        r["rank"] = i + 1
        r["significant_005"] = r["p_value"] < 0.05

    return results


def pca_analysis(
    file_path: str,
    n_components: int = 2,
    schema_dir: Optional[str] = None,
    sheet: Optional[str] = None,
) -> Dict[str, Any]:
    """Run PCA on an omics matrix.

    Returns PC coordinates, explained variance, and per-sample metadata.

    For multi-sheet xlsx, PCA has no constraint-based way to pick a sheet
    (every ok sheet is a valid PCA input). Pass `sheet=` explicitly or run
    `analyze_schema` first to see the sheet list; otherwise the resolver
    fails loudly with the candidates.
    """
    data_matrix, sample_meta = load_matrix_with_metadata(
        file_path, sheet=sheet, schema_dir=schema_dir,
    )

    # Transpose: samples as rows, features as columns
    X = data_matrix.T.values.astype(float)

    # Handle NAs with column means
    col_means = np.nanmean(X, axis=0)
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    if X.shape[0] < n_components:
        raise ValueError(
            f"Cannot compute {n_components} PCs from {X.shape[0]} samples. "
            f"Need at least {n_components} samples."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = PCA(n_components=n_components)
    coords = model.fit_transform(X_scaled)

    samples = []
    for i, col in enumerate(data_matrix.columns):
        row = {"sample_id": col}
        for pc in range(n_components):
            row[f"PC{pc+1}"] = round(float(coords[i, pc]), 4)
        if i < len(sample_meta):
            row["condition"] = sample_meta.iloc[i].get("condition", "unknown")
            row["timepoint"] = sample_meta.iloc[i].get("timepoint", "unknown")
        samples.append(row)

    return {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "explained_variance_ratio": [round(float(v), 4) for v in model.explained_variance_ratio_],
        "total_variance_explained": round(float(sum(model.explained_variance_ratio_)), 4),
        "samples": samples,
    }


def pathway_enrichment(
    protein_ids: List[str],
    annotation_file: str,
    annotation_column: str = "goName",
    background_size: Optional[int] = None,
    schema_dir: Optional[str] = None,
    sheet: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Run pathway/GO enrichment on grounded proteins using Fisher's exact test.

    Schema-driven: feature_index_name from the schema controls the index, so
    differential and enrichment always agree on what counts as a feature ID.
    No silent fallback — if the schema is missing, ingest the file first.

    Multi-valued annotation cells are treated as feature-level term sets:
    Fisher's exact test counts features bearing a term, not raw term
    occurrences.

    For multi-sheet annotation files, pass `sheet=` to disambiguate.
    """
    df, _ = _load_annotation_frame(annotation_file, schema_dir=schema_dir, sheet=sheet)

    if annotation_column not in df.columns:
        raise ValueError(
            f"Annotation column '{annotation_column}' not found. "
            f"Available columns: {[c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]}"
        )

    input_ids = [str(p) for p in protein_ids]
    unique_input_ids = list(dict.fromkeys(input_ids))
    matched_ids = [feature_id for feature_id in unique_input_ids if feature_id in df.index]
    missing_ids = [feature_id for feature_id in unique_input_ids if feature_id not in df.index]

    if not matched_ids:
        raise ValueError(
            f"None of the {len(protein_ids)} input proteins found in annotation file. "
            f"Sample protein IDs in file: {df.index[:5].tolist()}. "
            f"Sample input IDs: {input_ids[:5]}"
        )

    feature_terms = {
        feature_id: _split_annotation_terms(value, annotation_column)
        for feature_id, value in df[annotation_column].items()
    }
    hit_terms = {
        feature_id: feature_terms[feature_id]
        for feature_id in matched_ids
    }

    bg_size = background_size or len(df)
    hit_size = len(matched_ids)
    unannotated_hit_ids = [
        feature_id for feature_id, terms in hit_terms.items()
        if not terms
    ]

    all_terms = sorted({term for terms in feature_terms.values() for term in terms})
    hit_term_set = {term for terms in hit_terms.values() for term in terms}

    results = []
    for term in all_terms:
        if term not in hit_term_set:
            continue

        a = sum(1 for terms in hit_terms.values() if term in terms)
        b = hit_size - a
        count_in_bg = sum(1 for terms in feature_terms.values() if term in terms)
        c = count_in_bg - a
        d = bg_size - hit_size - c

        if d < 0:
            d = 0

        _, pval = stats.fisher_exact([[a, b], [c, d]], alternative="greater")

        results.append({
            "term": str(term),
            "count_in_hits": a,
            "count_in_background": count_in_bg,
            "hit_size": hit_size,
            "background_size": bg_size,
            "input_size": len(unique_input_ids),
            "matched_input_size": len(matched_ids),
            "unmatched_input_size": len(missing_ids),
            "unannotated_hit_size": len(unannotated_hit_ids),
            "unmatched_input_ids_sample": missing_ids[:10],
            "unannotated_hit_ids_sample": unannotated_hit_ids[:10],
            "p_value": round(float(pval), 6),
            "fold_enrichment": round(
                (a / hit_size) / (count_in_bg / bg_size), 2
            ) if count_in_bg > 0 and bg_size > 0 else 0,
        })

    results.sort(key=lambda x: x["p_value"])
    for i, r in enumerate(results):
        r["rank"] = i + 1

    return results


def find_features_by_annotation(
    annotation_file: str,
    query_terms: Sequence[str],
    annotation_columns: Optional[Sequence[str]] = None,
    match_mode: str = "contains",
    case_sensitive: bool = False,
    max_matches: int = 100,
    schema_dir: Optional[str] = None,
    sheet: Optional[str] = None,
) -> Dict[str, Any]:
    """Ground biological concepts to feature IDs by searching annotations.

    This is deterministic and provenance-bearing by design: it searches the
    annotation columns declared by the schema, records exactly which columns
    and snippets matched, and returns feature IDs that downstream analysis
    tools can consume.
    """
    terms = [str(term).strip() for term in query_terms if str(term).strip()]
    if not terms:
        raise ValueError("query_terms must include at least one non-empty term.")
    if max_matches < 1:
        raise ValueError("max_matches must be at least 1.")

    df, sheet_schema = _load_annotation_frame(
        annotation_file, schema_dir=schema_dir, sheet=sheet,
    )
    candidate_columns = _annotation_columns_from_schema(df, sheet_schema)
    if annotation_columns:
        search_columns = [col for col in annotation_columns if col in df.columns]
        missing_columns = [col for col in annotation_columns if col not in df.columns]
    else:
        search_columns = candidate_columns
        missing_columns = []

    if not search_columns:
        raise ValueError(
            "No annotation columns available to search. "
            f"Requested columns: {list(annotation_columns or [])}. "
            f"Available annotation columns: {candidate_columns}"
        )

    matches = []
    counts_by_query = {term: 0 for term in terms}
    counts_by_column = {col: 0 for col in search_columns}

    for feature_id, row in df[search_columns].iterrows():
        feature_matches = []
        feature_queries = set()
        feature_columns = set()
        for column in search_columns:
            value = row[column]
            if _is_missing_annotation(value):
                continue
            text = str(value)
            for term in terms:
                if _match_annotation_text(text, term, match_mode, case_sensitive):
                    feature_queries.add(term)
                    feature_columns.add(column)
                    feature_matches.append({
                        "query": term,
                        "column": column,
                        "text": text[:240],
                    })

        if feature_matches:
            for term in feature_queries:
                counts_by_query[term] += 1
            for column in feature_columns:
                counts_by_column[column] += 1
            matches.append({
                "feature_id": str(feature_id),
                "matches": feature_matches,
                "matched_columns": sorted({m["column"] for m in feature_matches}),
                "matched_queries": sorted({m["query"] for m in feature_matches}),
            })

    matches.sort(key=lambda item: item["feature_id"])
    feature_ids = [match["feature_id"] for match in matches]
    truncated = len(matches) > max_matches

    return {
        "query_terms": terms,
        "match_mode": match_mode,
        "case_sensitive": case_sensitive,
        "searched_columns": search_columns,
        "missing_requested_columns": missing_columns,
        "n_features_scanned": int(df.shape[0]),
        "n_matches": len(matches),
        "match_fraction": round(len(matches) / max(len(df), 1), 4),
        "truncated": truncated,
        "max_matches": max_matches,
        "feature_ids": feature_ids[:max_matches],
        "counts_by_query": counts_by_query,
        "counts_by_column": counts_by_column,
        "matches": matches[:max_matches],
    }


def cross_omics_correlation(
    file_a: str,
    file_b: str,
    sample_links_file: str,
    col_a: str = "prot_redox_id",
    col_b: str = "lipidomics_id",
    top_n: int = 50,
    schema_dir: Optional[str] = None,
    sheet_a: Optional[str] = None,
    sheet_b: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Compute cross-omics correlations between matched samples.

    Uses sample_links_file to align sample IDs across two omics datasets.
    Returns top correlated feature pairs.

    For multi-sheet inputs, pass `sheet_a` / `sheet_b` to disambiguate.
    """
    links = pd.read_csv(sample_links_file)
    if col_a not in links.columns or col_b not in links.columns:
        raise ValueError(
            f"Link columns '{col_a}' and/or '{col_b}' not found in {sample_links_file}. "
            f"Available: {links.columns.tolist()}"
        )

    data_a, _ = load_matrix_with_metadata(file_a, sheet=sheet_a, schema_dir=schema_dir)
    data_b, _ = load_matrix_with_metadata(file_b, sheet=sheet_b, schema_dir=schema_dir)

    matched_a = []
    matched_b = []
    for _, row in links.iterrows():
        sa = row[col_a]
        sb = row[col_b]
        if sa in data_a.columns and sb in data_b.columns:
            matched_a.append(sa)
            matched_b.append(sb)

    if len(matched_a) < 3:
        raise ValueError(
            f"Only {len(matched_a)} matched samples found between datasets. "
            f"Need at least 3 for correlation. "
            f"data_a columns sample: {data_a.columns[:3].tolist()}, "
            f"data_b columns sample: {data_b.columns[:3].tolist()}, "
            f"link col_a sample: {links[col_a][:3].tolist()}"
        )

    mat_a = data_a[matched_a].values.astype(float)
    mat_b = data_b[matched_b].values.astype(float)

    var_a = np.nanvar(mat_a, axis=1)
    var_b = np.nanvar(mat_b, axis=1)
    top_a = np.argsort(var_a)[-top_n:]
    top_b = np.argsort(var_b)[-top_n:]

    results = []
    for ia in top_a:
        for ib in top_b:
            x = mat_a[ia, :]
            y = mat_b[ib, :]
            mask = ~(np.isnan(x) | np.isnan(y))
            if mask.sum() < 3:
                continue
            r, p = stats.pearsonr(x[mask], y[mask])
            if abs(r) > 0.5:
                results.append({
                    "feature_a": str(data_a.index[ia]),
                    "feature_b": str(data_b.index[ib]),
                    "correlation": round(float(r), 4),
                    "p_value": round(float(p), 6),
                    "n_samples": int(mask.sum()),
                })

    results.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return results[:100]


def temporal_clustering(
    file_path: str,
    condition: str,
    n_clusters: int = 3,
    schema_dir: Optional[str] = None,
    sheet: Optional[str] = None,
) -> Dict[str, Any]:
    """Cluster features by their temporal profile within a condition.

    Returns cluster assignments and cluster centroids (mean temporal profile).

    For multi-sheet xlsx the right sheet is auto-picked: must contain
    `condition` and have non-empty timepoints. Pass `sheet=` to override.
    """
    data_matrix, sample_meta = load_matrix_with_metadata(
        file_path,
        sheet=sheet,
        schema_dir=schema_dir,
        conditions=(condition,),
        timepoints_required=True,
    )

    cond_meta = sample_meta[sample_meta["condition"] == condition]
    if cond_meta.empty:
        raise ValueError(
            f"No samples for condition '{condition}'. "
            f"Available: {sorted(sample_meta['condition'].unique().tolist())}"
        )

    timepoints = sorted(cond_meta["timepoint"].unique().tolist(), key=_timepoint_sort_key)
    tp_means = {}
    for tp in timepoints:
        tp_samples = cond_meta[cond_meta["timepoint"] == tp]["name"].tolist()
        tp_means[tp] = data_matrix[tp_samples].mean(axis=1)

    profile_matrix = pd.DataFrame(tp_means)
    profile_matrix = profile_matrix.dropna()

    if profile_matrix.shape[0] < n_clusters:
        raise ValueError(
            f"Only {profile_matrix.shape[0]} features with complete data. "
            f"Need at least {n_clusters} for {n_clusters} clusters."
        )

    scaler = StandardScaler()
    X = scaler.fit_transform(profile_matrix.values)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    clusters = {}
    for c in range(n_clusters):
        mask = labels == c
        cluster_features = profile_matrix.index[mask].tolist()
        centroid = profile_matrix.iloc[mask].mean().to_dict()
        clusters[f"cluster_{c}"] = {
            "n_features": int(mask.sum()),
            "features_sample": cluster_features[:10],
            "centroid": {k: round(v, 4) for k, v in centroid.items()},
        }

    return {
        "condition": condition,
        "timepoints": timepoints,
        "n_features_clustered": int(profile_matrix.shape[0]),
        "n_clusters": n_clusters,
        "clusters": clusters,
    }
