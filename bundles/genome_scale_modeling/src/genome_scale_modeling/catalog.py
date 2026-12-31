"""Resolve reviewed workspace model names to contained, hash-verified SBML files.

The catalog is the authoritative name-to-file mapping. Resolution normalizes
case and separators but never uses partial or approximate matching. Start with
``ModelCatalog.from_workspace`` and call ``resolve`` before loading a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CATALOG_RELATIVE_PATH = Path("genome_scale_metabolic_models/model_catalog.json")
SUPPORTED_MODEL_SUFFIXES = frozenset({".xml", ".sbml"})
MAX_MODEL_BYTES = 100 * 1024 * 1024


class ModelCatalogError(ValueError):
    """Raised when a catalog or model reference violates the provider contract."""


class ModelNotFoundError(ModelCatalogError):
    """Raised when no exact normalized catalog alias matches a model request."""


class AmbiguousModelError(ModelCatalogError):
    """Raised when a normalized catalog alias refers to multiple models."""


@dataclass(frozen=True)
class ModelRecord:
    """One immutable catalog entry and its verified workspace path."""

    model_id: str
    aliases: tuple[str, ...]
    relative_file: str
    sha256: str
    size_bytes: int
    path: Path

    def public_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "aliases": list(self.aliases),
            "relative_file": self.relative_file,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


class ModelCatalog:
    """Exact alias index for the models staged in one OPAL workspace."""

    def __init__(self, *, catalog_path: Path, records: tuple[ModelRecord, ...]):
        self.catalog_path = catalog_path
        self.records = records
        self._aliases = _build_alias_index(records)

    @classmethod
    def from_workspace(cls, workspace_data_dir: str | Path | None = None):
        """Load the reviewed catalog under a trusted workspace data directory."""
        data_root = _workspace_data_root(workspace_data_dir)
        catalog_path = (data_root / CATALOG_RELATIVE_PATH).resolve()
        _require_contained_path(catalog_path, data_root, "model catalog")
        if not catalog_path.is_file():
            raise FileNotFoundError(
                f"Model catalog not found at {catalog_path}. Stage the workspace "
                "models before running genome-scale modeling."
            )
        document = json.loads(catalog_path.read_text())
        records = _load_records(document, catalog_path, data_root)
        return cls(catalog_path=catalog_path, records=records)

    def list_models(self, query: str = "") -> list[dict[str, Any]]:
        """Return catalog entries, optionally filtered by a literal name fragment."""
        normalized_query = normalize_model_name(query) if query.strip() else ""
        matches = []
        for record in self.records:
            searchable = [record.model_id, *record.aliases]
            if normalized_query and not any(
                normalized_query in normalize_model_name(value)
                for value in searchable
            ):
                continue
            matches.append(record.public_dict())
        return matches

    def resolve(self, requested_name: str) -> ModelRecord:
        """Resolve one exact normalized ID/alias and verify its file receipt."""
        normalized = normalize_model_name(requested_name)
        if not normalized:
            raise ModelNotFoundError("Model name is required.")
        candidates = self._aliases.get(normalized, ())
        if not candidates:
            available = ", ".join(record.model_id for record in self.records)
            raise ModelNotFoundError(
                f"No cataloged model matches {requested_name!r}. Available models: "
                f"{available}."
            )
        if len(candidates) > 1:
            candidate_ids = ", ".join(record.model_id for record in candidates)
            raise AmbiguousModelError(
                f"Model name {requested_name!r} is ambiguous: {candidate_ids}."
            )
        record = candidates[0]
        _verify_model_file(record)
        return record


def normalize_model_name(value: str) -> str:
    """Normalize case and separators without applying approximate matching."""
    words = re.findall(r"[a-z0-9]+", str(value).casefold())
    replacements = {
        "wildtype": "wt",
        "wild": "wt",
        "type": "",
        "citrate": "cit",
        "glucose": "glu",
        "malate": "mal",
    }
    normalized_words = [replacements.get(word, word) for word in words]
    return "".join(word for word in normalized_words if word)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _workspace_data_root(workspace_data_dir: str | Path | None) -> Path:
    raw_root = workspace_data_dir or os.getenv("OPAL_WORKSPACE_DATA_DIR", "")
    if not str(raw_root).strip():
        raise ModelCatalogError("OPAL_WORKSPACE_DATA_DIR is required.")
    data_root = Path(raw_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Workspace data directory not found at {data_root}.")
    return data_root


def _load_records(
    document: dict[str, Any],
    catalog_path: Path,
    data_root: Path,
) -> tuple[ModelRecord, ...]:
    if document.get("schema_version") != 1:
        raise ModelCatalogError(f"{catalog_path}: schema_version must be 1")
    raw_models = document.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ModelCatalogError(f"{catalog_path}: models must be a non-empty list")
    records = tuple(
        _load_record(raw_record, catalog_path.parent, data_root)
        for raw_record in raw_models
    )
    model_ids = [record.model_id for record in records]
    if len(model_ids) != len(set(model_ids)):
        raise ModelCatalogError(f"{catalog_path}: model IDs must be unique")
    return records


def _load_record(
    raw_record: Any,
    model_root: Path,
    data_root: Path,
) -> ModelRecord:
    if not isinstance(raw_record, dict):
        raise ModelCatalogError("Every catalog model must be a mapping.")
    model_id = str(raw_record.get("model_id") or "").strip()
    relative_file = str(raw_record.get("file") or "").strip()
    sha256 = str(raw_record.get("sha256") or "").strip().lower()
    size_bytes = raw_record.get("size_bytes")
    raw_aliases = raw_record.get("aliases") or []
    _validate_record_fields(model_id, relative_file, sha256, size_bytes, raw_aliases)
    path = (model_root / relative_file).resolve()
    _require_contained_path(path, model_root, f"model {model_id!r}")
    return ModelRecord(
        model_id=model_id,
        aliases=tuple(str(alias) for alias in raw_aliases),
        relative_file=str(path.relative_to(data_root)),
        sha256=sha256,
        size_bytes=int(size_bytes),
        path=path,
    )


def _validate_record_fields(
    model_id: str,
    relative_file: str,
    sha256: str,
    size_bytes: Any,
    raw_aliases: Any,
) -> None:
    if not model_id or not relative_file:
        raise ModelCatalogError("Every model requires model_id and file.")
    if Path(relative_file).is_absolute():
        raise ModelCatalogError(f"Model file must be relative: {relative_file!r}")
    if Path(relative_file).suffix.casefold() not in SUPPORTED_MODEL_SUFFIXES:
        raise ModelCatalogError(f"Unsupported model extension: {relative_file!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ModelCatalogError(f"Invalid SHA-256 for model {model_id!r}.")
    if not isinstance(size_bytes, int) or not 0 < size_bytes <= MAX_MODEL_BYTES:
        raise ModelCatalogError(f"Invalid size_bytes for model {model_id!r}.")
    valid_aliases = isinstance(raw_aliases, list) and all(
        isinstance(alias, str) and alias.strip() for alias in raw_aliases
    )
    if not valid_aliases:
        raise ModelCatalogError(f"Aliases for model {model_id!r} must be names.")


def _build_alias_index(
    records: tuple[ModelRecord, ...],
) -> dict[str, tuple[ModelRecord, ...]]:
    aliases: dict[str, list[ModelRecord]] = {}
    for record in records:
        for value in (record.model_id, *record.aliases):
            normalized = normalize_model_name(value)
            if not normalized:
                raise ModelCatalogError(
                    f"Model {record.model_id!r} has an empty normalized alias."
                )
            aliases.setdefault(normalized, []).append(record)
    return {name: tuple(dict.fromkeys(found)) for name, found in aliases.items()}


def _require_contained_path(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError:
        raise ModelCatalogError(f"{label} resolves outside {root}.")


def _verify_model_file(record: ModelRecord) -> None:
    if not record.path.is_file():
        raise FileNotFoundError(f"Cataloged model file not found at {record.path}.")
    if record.path.is_symlink():
        raise ModelCatalogError(f"Cataloged model may not be a symlink: {record.path}.")
    actual_size = record.path.stat().st_size
    if actual_size != record.size_bytes:
        raise ModelCatalogError(
            f"Size mismatch for {record.model_id}: catalog={record.size_bytes}, "
            f"actual={actual_size}."
        )
    actual_sha256 = sha256_file(record.path)
    if actual_sha256 != record.sha256:
        raise ModelCatalogError(
            f"SHA-256 mismatch for {record.model_id}: expected {record.sha256}, "
            f"found {actual_sha256}."
        )
