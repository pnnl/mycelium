"""Populate typed reference metadata for live context entries.

The enrichment layer turns entry prose into the `metadata.dataset_refs` and
`metadata.entity_refs` fields that Pollinate already consumes. It stays outside
KnowledgeStore so storage remains dependency-free; live write adapters call it
before persisting entries.

Entry points:
  enrich_reference_metadata  merge supported refs into a metadata dict.
  infer_dataset_derived_from add dataset-entry provenance from dataset_refs.
  should_enrich_entry_type   identify context entries that Pollinate can use.

The deterministic pass is candidate-grounded: dataset candidates come from the
project config and entity candidates come from schema metadata. An optional
LLM annotator may add refs, but unsupported refs are dropped rather than
persisted blindly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


ENRICHED_ENTRY_TYPES = {
    "hypothesis",
    "finding",
    "open_question",
    "observation",
    "interpretation",
}

_WORDY_VALUE_MIN_LENGTH = 3
_SCHEMA_GLOB = "schema__*.json"


@dataclass
class ReferenceCandidates:
    """Supported references available to the current workspace."""

    dataset_aliases: dict[str, str] = field(default_factory=dict)
    entities: set[str] = field(default_factory=set)


LLMAnnotator = Callable[[str, ReferenceCandidates], dict[str, list[str]]]


def should_enrich_entry_type(entry_type: str) -> bool:
    """Return true when an entry type participates in context overlap."""
    return entry_type in ENRICHED_ENTRY_TYPES


def enrich_reference_metadata(
    *,
    content: str,
    metadata: dict[str, Any] | None,
    project_config: Any = None,
    schema_dir: str | Path | None = None,
    llm_annotator: LLMAnnotator | None = None,
) -> dict[str, Any]:
    """Return metadata with dataset_refs and entity_refs always populated.

    Existing refs are preserved. New refs are grounded in project/schema
    candidates, with optional LLM annotations filtered through the same
    candidate set.
    """
    enriched = dict(metadata or {})
    candidates = build_reference_candidates(
        project_config=project_config,
        schema_dir=schema_dir,
    )

    reference_text = _reference_text(content, enriched)
    dataset_refs = _merge_refs(
        _as_ref_list(enriched.get("dataset_refs")),
        _extract_dataset_refs(reference_text, candidates),
    )
    entity_refs = _merge_refs(
        _as_ref_list(enriched.get("entity_refs")),
        _extract_entity_refs(content, candidates),
    )

    if llm_annotator is not None:
        llm_refs = llm_annotator(content, candidates) or {}
        dataset_refs = _merge_refs(
            dataset_refs,
            _supported_dataset_refs(llm_refs.get("dataset_refs", []), candidates),
        )
        entity_refs = _merge_refs(
            entity_refs,
            _supported_entity_refs(llm_refs.get("entity_refs", []), candidates),
        )

    enriched["dataset_refs"] = dataset_refs
    enriched["entity_refs"] = entity_refs
    return enriched


def _reference_text(content: str, metadata: dict[str, Any]) -> str:
    """Combine prose and metadata so file refs survive summarizing writes."""
    try:
        metadata_text = json.dumps(metadata, sort_keys=True)
    except TypeError:
        metadata_text = str(metadata)
    return f"{content}\n{metadata_text}"


def infer_dataset_derived_from(
    *,
    store: Any,
    refs: list[str],
    metadata: dict[str, Any],
    project_config: Any = None,
) -> list[str]:
    """Return refs plus dataset entry ids implied by metadata.dataset_refs.

    This is intentionally deterministic and narrow: it only links datasets
    already grounded by enrich_reference_metadata. Missing config-backed
    dataset entries are created lazily so later findings can cite them.
    """
    out = list(dict.fromkeys(refs))
    candidates = build_reference_candidates(project_config=project_config)
    for dataset_ref in _as_ref_list(metadata.get("dataset_refs")):
        dataset_id = _canonical_dataset_id(dataset_ref, candidates)
        entry_id = _find_or_create_dataset_entry(store, dataset_id, project_config)
        if entry_id and entry_id not in out:
            out.append(entry_id)
    return out


def _canonical_dataset_id(
    dataset_ref: str,
    candidates: ReferenceCandidates,
) -> str:
    """Resolve a config filename, stem, type, or id to its dataset id."""
    normalized = _normalized_text(dataset_ref)
    direct = candidates.dataset_aliases.get(normalized)
    if direct:
        return direct

    path = Path(dataset_ref)
    for alias in (path.name, path.stem):
        canonical = candidates.dataset_aliases.get(_normalized_text(alias))
        if canonical:
            return canonical
    return dataset_ref


def build_reference_candidates(
    *,
    project_config: Any = None,
    schema_dir: str | Path | None = None,
) -> ReferenceCandidates:
    """Collect reference candidates from config and schema sidecars."""
    candidates = ReferenceCandidates()
    _add_project_datasets(candidates, project_config)
    _add_schema_candidates(candidates, schema_dir)
    return candidates


def _find_or_create_dataset_entry(
    store: Any,
    dataset_id: str,
    project_config: Any = None,
) -> str | None:
    existing = _find_dataset_entry(store, dataset_id, project_config)
    if existing:
        return existing

    datasets = getattr(project_config, "datasets", None) if project_config is not None else None
    if not isinstance(datasets, dict):
        return None
    info = datasets.get(dataset_id)
    if not isinstance(info, dict):
        return None

    file_path = str(info.get("file") or "")
    description = str(info.get("description") or "")
    dataset_type = str(info.get("type") or "")
    content_parts = [f"Dataset {dataset_id}"]
    if file_path:
        content_parts.append(f"file: {file_path}")
    if dataset_type:
        content_parts.append(f"type: {dataset_type}")
    if description:
        content_parts.append(description)
    return store.write_entry(
        entry_type="dataset",
        content="; ".join(content_parts),
        source_user="system",
        metadata={
            "dataset_id": dataset_id,
            "file": file_path,
            "type": dataset_type,
            "origin": "project_config",
        },
    )


def _find_dataset_entry(
    store: Any,
    dataset_id: str,
    project_config: Any = None,
) -> str | None:
    candidates = _dataset_match_terms(dataset_id, project_config)
    for entry in store.read_entries(entry_type="dataset"):
        metadata = entry.metadata or {}
        if metadata.get("dataset_id") == dataset_id:
            return entry.entry_id
        haystack = " ".join([
            str(entry.content or ""),
            str(metadata.get("file") or ""),
            str(metadata.get("file_path") or ""),
        ])
        if any(_contains_supported_phrase(haystack, term) for term in candidates):
            return entry.entry_id
    return None


def _dataset_match_terms(dataset_id: str, project_config: Any = None) -> list[str]:
    terms = [dataset_id]
    datasets = getattr(project_config, "datasets", None) if project_config is not None else None
    info = datasets.get(dataset_id) if isinstance(datasets, dict) else None
    if isinstance(info, dict):
        file_value = info.get("file")
        if file_value:
            path = Path(str(file_value))
            terms.extend([str(file_value), path.name, path.stem])
    return _dedupe([term for term in terms if term])


def _add_project_datasets(candidates: ReferenceCandidates, project_config: Any) -> None:
    datasets = getattr(project_config, "datasets", None) if project_config is not None else None
    if not isinstance(datasets, dict):
        return

    for dataset_id, info in datasets.items():
        _add_dataset_alias(candidates, str(dataset_id), str(dataset_id))
        if not isinstance(info, dict):
            continue
        for key in ("file", "type"):
            value = info.get(key)
            if value:
                _add_dataset_alias(candidates, str(value), str(dataset_id))
                _add_dataset_alias(candidates, Path(str(value)).name, str(dataset_id))
                _add_dataset_alias(candidates, Path(str(value)).stem, str(dataset_id))


def _add_schema_candidates(
    candidates: ReferenceCandidates,
    schema_dir: str | Path | None,
) -> None:
    if schema_dir is None:
        return
    root = Path(schema_dir)
    if not root.exists():
        return

    for path in sorted(root.glob(_SCHEMA_GLOB)):
        try:
            schema = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue

        dataset_id = Path(str(schema.get("file") or path.stem)).stem
        _add_dataset_alias(candidates, dataset_id, dataset_id)
        if schema.get("file"):
            _add_dataset_alias(candidates, str(schema["file"]), dataset_id)
            _add_dataset_alias(candidates, Path(str(schema["file"])).name, dataset_id)

        for sheet in schema.get("sheets", []) or []:
            if not isinstance(sheet, dict):
                continue
            _add_entity_values(candidates, sheet.get("conditions", []))
            _add_entity_values(candidates, sheet.get("timepoints", []))
            _add_entity_values(candidates, sheet.get("feature_names_sample", []))
            for sample_col in sheet.get("sample_columns", []) or []:
                if isinstance(sample_col, dict):
                    _add_entity_candidate(candidates, sample_col.get("name"))
                    _add_sample_column_fragments(candidates, sample_col.get("name"))


def _add_dataset_alias(
    candidates: ReferenceCandidates,
    alias: str | None,
    dataset_id: str,
) -> None:
    normalized = _normalized_text(alias)
    if not normalized:
        return
    candidates.dataset_aliases.setdefault(normalized, dataset_id)


def _add_entity_values(candidates: ReferenceCandidates, values: Any) -> None:
    if not isinstance(values, list):
        return
    for value in values:
        _add_entity_candidate(candidates, value)


def _add_entity_candidate(candidates: ReferenceCandidates, value: Any) -> None:
    if value is None:
        return
    text = str(value).strip()
    if len(text) < _WORDY_VALUE_MIN_LENGTH:
        return
    candidates.entities.add(text)


def _add_sample_column_fragments(candidates: ReferenceCandidates, value: Any) -> None:
    if value is None:
        return
    text = str(value).strip()
    if not text:
        return
    pieces = [
        p.strip()
        for p in re.split(r"[_/,()]+", text)
        if p.strip()
    ]
    for piece in pieces:
        if piece.lower() in {"count", "mean", "median", "log2", "hr"}:
            continue
        _add_entity_candidate(candidates, piece)


def _extract_dataset_refs(
    content: str,
    candidates: ReferenceCandidates,
) -> list[str]:
    refs: list[str] = []
    for alias, dataset_id in candidates.dataset_aliases.items():
        if _contains_supported_phrase(content, alias):
            refs.append(dataset_id)
    return _dedupe(refs)


def _extract_entity_refs(
    content: str,
    candidates: ReferenceCandidates,
) -> list[str]:
    refs = [
        entity
        for entity in sorted(candidates.entities, key=lambda x: (-len(x), x.lower()))
        if _contains_supported_phrase(content, entity)
    ]
    return _dedupe(refs)


def _supported_dataset_refs(
    refs: Any,
    candidates: ReferenceCandidates,
) -> list[str]:
    supported_ids = set(candidates.dataset_aliases.values())
    return [ref for ref in _as_ref_list(refs) if ref in supported_ids]


def _supported_entity_refs(
    refs: Any,
    candidates: ReferenceCandidates,
) -> list[str]:
    supported = {_normalized_text(ref): ref for ref in candidates.entities}
    results: list[str] = []
    for ref in _as_ref_list(refs):
        canonical = supported.get(_normalized_text(ref))
        if canonical:
            results.append(canonical)
    return results


def _contains_supported_phrase(content: str, phrase: str) -> bool:
    if not content or not phrase:
        return False
    pattern = r"(?<![A-Za-z0-9])" + re.escape(str(phrase)) + r"(?![A-Za-z0-9])"
    return re.search(pattern, content, flags=re.IGNORECASE) is not None


def _as_ref_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return []


def _merge_refs(existing: list[str], extracted: list[str]) -> list[str]:
    return _dedupe(existing + extracted)


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _normalized_text(value: Any) -> str:
    return str(value or "").strip().lower()
