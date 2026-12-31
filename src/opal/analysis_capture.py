"""Publish attributable observations keyed by analysis inputs, resource versions, and result.

Capture boundaries snapshot input files before execution, including workspace-relative
paths, and check for intervening changes before publication. Stable identities make
repeated identical results idempotent while different users or file bytes remain
separate. Changed inputs produce qualified observations excluded from Pollinate.

Start with analysis_input_scope around execution and capture_analysis after a
successful result. build_analysis_metadata and build_analysis_summary format source
metadata; find_duplicate remains a legacy compatibility helper.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

log = logging.getLogger(__name__)

ANALYSIS_METADATA_SCHEMA = {
    "analyze_differential": {
        "analysis_type": "differential_abundance",
        "param_keys": ["file_path", "condition_a", "condition_b"],
        "method_template": "Differential abundance (t-test) between {condition_a} and {condition_b} on {file_path}",
    },
    "analyze_pca": {
        "analysis_type": "pca",
        "param_keys": ["file_path", "n_components"],
        "method_template": "PCA with {n_components} components on {file_path}",
    },
    "analyze_enrichment": {
        "analysis_type": "pathway_enrichment",
        "param_keys": ["protein_ids_json", "annotation_file", "annotation_column"],
        "method_template": "Pathway/GO enrichment using {annotation_column} annotations from {annotation_file}",
    },
    "analyze_correlation": {
        "analysis_type": "cross_omics_correlation",
        "param_keys": ["file_a", "file_b", "sample_links_file"],
        "method_template": "Cross-omics correlation between {file_a} and {file_b}",
    },
    "analyze_temporal": {
        "analysis_type": "temporal_clustering",
        "param_keys": ["file_path", "condition", "n_clusters"],
        "method_template": "Temporal clustering ({n_clusters} clusters) for {condition} condition on {file_path}",
    },
}

ANALYSIS_TOOLS = set(ANALYSIS_METADATA_SCHEMA.keys())
_ACTIVE_INPUTS = ContextVar('analysis_capture_inputs', default=None)


def _file_state(path):
    if path is None:
        return None
    try:
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        return None


def _snapshot_inputs(tool_name, arguments, data_dir):
    snapshot = {}
    metadata = build_analysis_metadata(tool_name, arguments)
    for resource in dict.fromkeys(metadata.get('dataset_refs', [])):
        path = Path(resource)
        if not path.is_absolute() and data_dir is not None:
            path = Path(data_dir) / path
        if data_dir is not None and not path.resolve().is_relative_to(Path(data_dir).resolve()):
            # Raw executors validate workspace paths themselves. Capture must
            # not open a rejected input before that validation has happened.
            snapshot[resource] = dict(path=None, state=None, version='unavailable', consistent=True)
            continue
        before = _file_state(path)
        version = 'unavailable'
        if before is not None and path.is_file():
            try:
                with path.open('rb') as source:
                    version = hashlib.file_digest(source, 'sha256').hexdigest()
            except OSError:
                pass
        after = _file_state(path)
        snapshot[resource] = dict(path=path, state=after, version=version,
                                  consistent=before == after)
    return snapshot


@contextmanager
def analysis_input_scope(tool_name, arguments, *, data_dir=None):
    """Snapshot resource versions before execution and isolate capture state per call."""
    snapshot = _snapshot_inputs(tool_name, arguments, data_dir) if is_analysis_tool(tool_name) else None
    token = _ACTIVE_INPUTS.set(snapshot)
    try:
        yield
    finally:
        _ACTIVE_INPUTS.reset(token)


def analysis_inputs_changed():
    """Report an input change while the current analysis scope is still active."""
    inputs = _ACTIVE_INPUTS.get() or {}
    return any(not snapshot['consistent'] or _file_state(snapshot['path']) != snapshot['state']
               for snapshot in inputs.values())


def is_analysis_tool(tool_name: str) -> bool:
    return tool_name in ANALYSIS_TOOLS


def build_analysis_metadata(tool_name: str, arguments: dict) -> dict:
    """Return the metadata dict for an auto-captured observation, with
    analysis_type, input_params (only the schema-declared keys),
    dataset_refs (string args that look like file paths), and a
    computation block carrying a human-readable method_summary. Returns
    an empty dict if the tool is not in ANALYSIS_METADATA_SCHEMA.
    """
    schema = ANALYSIS_METADATA_SCHEMA.get(tool_name)
    if not schema:
        return {}
    input_params = {
        k: arguments.get(k)
        for k in schema["param_keys"]
        if k in arguments
    }
    # Extract file paths as dataset references
    dataset_refs = [
        v for k, v in input_params.items()
        if isinstance(v, str) and ("file" in k or "path" in k)
    ]
    # Build method summary from template, using filenames only for paths
    summary_args = {}
    for k, v in input_params.items():
        if isinstance(v, str) and "/" in v:
            summary_args[k] = v.rsplit("/", 1)[-1]
        else:
            summary_args[k] = v
    method_summary = schema["method_template"].format_map(
        {k: summary_args.get(k, "?") for k in schema["param_keys"]}
    )

    return {
        "analysis_type": schema["analysis_type"],
        "input_params": input_params,
        "dataset_refs": dataset_refs,
        "auto_captured": True,
        "computation": {
            "tool": schema["analysis_type"],
            "inputs": input_params,
            "method_summary": method_summary,
        },
    }


def build_analysis_summary(
    tool_name: str,
    arguments: dict,
    result_json: str,
) -> str | None:
    """Render a deterministic conclusion-first summary from a known analysis result."""
    schema = ANALYSIS_METADATA_SCHEMA.get(tool_name)
    if schema is None:
        return None
    try:
        result = json.loads(result_json)
    except (json.JSONDecodeError, TypeError):
        return None
    analysis_type = schema["analysis_type"]
    if analysis_type == "differential_abundance":
        return _summarize_differential(arguments, result)
    if analysis_type == "pca":
        return _summarize_pca(arguments, result)
    if analysis_type == "pathway_enrichment":
        return _summarize_enrichment(arguments, result)
    if analysis_type == "cross_omics_correlation":
        return _summarize_correlation(arguments, result)
    if analysis_type == "temporal_clustering":
        return _summarize_temporal(arguments, result)
    return None


def capture_analysis(store, tool_name: str, arguments: dict, result_json: str, *, user_id: str, data_dir=None) -> str | None:
    """Publish one versioned analysis per user, input identity, and returned result."""
    metadata = build_analysis_metadata(tool_name, arguments)
    if not metadata:
        return None
    inputs = _ACTIVE_INPUTS.get()
    captured_only = inputs is None
    if captured_only:
        inputs = _snapshot_inputs(tool_name, arguments, data_dir)
    versions, consistency = {}, {}
    for resource, snapshot in inputs.items():
        versions[resource] = snapshot['version']
        if not snapshot['consistent'] or _file_state(snapshot['path']) != snapshot['state']:
            consistency[resource] = 'changed_during_analysis'
        elif snapshot['version'] == 'unavailable':
            consistency[resource] = 'unavailable'
        else:
            consistency[resource] = 'capture_only' if captured_only else 'stable'
    # All supplied parameters count, including options outside the summary schema.
    identity = dict(tool=tool_name, arguments=arguments, resource_versions=versions, resource_consistency=consistency,
                    result_sha256=hashlib.sha256(result_json.encode()).hexdigest())
    operation = 'analysis:' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    summary = build_analysis_summary(tool_name, arguments, result_json)
    metadata.update(resource_versions=versions, resource_consistency=consistency, result_preview=result_json[:2000],
                    pollinate_eligible=summary is not None, producer='analysis',
                    validation_status='generated')
    if summary:
        metadata['summary_text'] = summary
    if 'changed_during_analysis' in consistency.values():
        metadata.update(pending_review=True, pollinate_eligible=False, validation_status='source_changed_during_analysis')
        summary = 'Input files changed during analysis; the result requires recomputation. ' + (summary or metadata['analysis_type'])
        metadata['summary_text'] = summary
    metadata.setdefault('entity_refs', [])
    output = dict(output_id='observation', entry_type='observation',
                  content=summary or f"Auto-captured {metadata['analysis_type']}: {arguments}",
                  metadata=metadata)
    return store.publish(operation, [output], source_user=user_id)[0]


def find_duplicate(store: Any, metadata: dict) -> str | None:
    """Scan the store's observation entries for one that already records
    the same (analysis_type, input_params) pair and is not flagged stale,
    and return its entry_id. Returns None if no match exists. Used by the
    auto-capture wrapper to skip writing a duplicate observation.
    """
    existing = store.read_entries(entry_type="observation")
    target_type = metadata.get("analysis_type")
    target_params = metadata.get("input_params")
    for entry in existing:
        em = getattr(entry, "metadata", None) or {}
        if (em.get("analysis_type") == target_type
                and em.get("input_params") == target_params
                and not getattr(entry, "stale", False)):
            return entry.entry_id
    return None


def _summarize_differential(arguments: dict, result: Any) -> str | None:
    if not isinstance(result, list) or not result:
        return None
    rows = [row for row in result if isinstance(row, dict)]
    significant = [row for row in rows if row.get("significant_005") is True]
    ranked = sorted(
        rows,
        key=lambda row: abs(_number(row.get("log2_fold_change")) or 0.0),
        reverse=True,
    )
    leaders = _feature_effects(ranked[:3], "log2_fold_change")
    condition_a = str(arguments.get("condition_a") or "condition A")
    condition_b = str(arguments.get("condition_b") or "condition B")
    summary = (
        f"Differential abundance for {condition_a} versus {condition_b} returned "
        f"{len(rows)} ranked features, with {len(significant)} marked significant at p<0.05."
    )
    if leaders:
        summary += f" Largest absolute effects: {leaders}."
    return summary


def _summarize_pca(arguments: dict, result: Any) -> str | None:
    if not isinstance(result, dict):
        return None
    ratios = result.get("explained_variance_ratio")
    if not isinstance(ratios, list) or not ratios:
        legacy = _number(result.get("explained_variance"))
        if legacy is None:
            return None
        ratios = [legacy]
    rendered = ", ".join(
        f"PC{index + 1}={100 * float(value):.1f}%"
        for index, value in enumerate(ratios[:3])
        if _number(value) is not None
    )
    n_samples = result.get("n_samples")
    sample_phrase = f" across {n_samples} samples" if n_samples is not None else ""
    total = _number(result.get("total_variance_explained"))
    total_phrase = f" ({100 * total:.1f}% total)" if total is not None else ""
    return f"PCA{sample_phrase} explained variance as {rendered}{total_phrase}."


def _summarize_enrichment(arguments: dict, result: Any) -> str | None:
    if not isinstance(result, list) or not result:
        return None
    rows = [row for row in result if isinstance(row, dict)][:3]
    terms = []
    for row in rows:
        term = row.get("term")
        p_value = _number(row.get("p_value"))
        fold = _number(row.get("fold_enrichment"))
        if not term:
            continue
        detail = str(term)
        if fold is not None:
            detail += f" ({fold:.2g}x enrichment"
            detail += f", p={p_value:.2g})" if p_value is not None else ")"
        elif p_value is not None:
            detail += f" (p={p_value:.2g})"
        terms.append(detail)
    if not terms:
        return None
    return f"Pathway enrichment returned {len(result)} ranked terms. Top terms: {'; '.join(terms)}."


def _summarize_correlation(arguments: dict, result: Any) -> str | None:
    if not isinstance(result, list) or not result:
        return None
    rows = [row for row in result if isinstance(row, dict)]
    rows.sort(key=lambda row: abs(_number(row.get("correlation")) or 0.0), reverse=True)
    pairs = []
    for row in rows[:3]:
        feature_a = row.get("feature_a")
        feature_b = row.get("feature_b")
        coefficient = _number(row.get("correlation"))
        if feature_a and feature_b and coefficient is not None:
            pairs.append(f"{feature_a}↔{feature_b} r={coefficient:.3f}")
    if not pairs:
        return None
    return f"Cross-omics correlation returned {len(rows)} ranked pairs. Strongest: {'; '.join(pairs)}."


def _summarize_temporal(arguments: dict, result: Any) -> str | None:
    if not isinstance(result, dict):
        return None
    clusters = result.get("clusters")
    if not isinstance(clusters, dict) or not clusters:
        return None
    sizes = []
    for cluster_id, cluster in list(clusters.items())[:8]:
        if isinstance(cluster, dict) and cluster.get("n_features") is not None:
            sizes.append(f"{cluster_id}={cluster['n_features']} features")
    condition = result.get("condition") or arguments.get("condition") or "the selected condition"
    total = result.get("n_features_clustered")
    total_phrase = f" assigned {total} features" if total is not None else ""
    detail = f" Cluster sizes: {', '.join(sizes)}." if sizes else ""
    return f"Temporal clustering for {condition}{total_phrase} across {len(clusters)} clusters.{detail}"


def _feature_effects(rows: list[dict], key: str) -> str:
    rendered = []
    for row in rows:
        feature = row.get("feature")
        effect = _number(row.get(key))
        if feature and effect is not None:
            rendered.append(f"{feature} {effect:+.3g}")
    return ", ".join(rendered)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
