"""Load reviewed MICOM community presets from private workspace data.

Presets name a cataloged model community, abundances, medium, and default
cooperative-tradeoff fraction while retaining a hash receipt for the supplied
source script. Start with ``MicomPresetCatalog.from_workspace`` and resolve a
preset before constructing a community.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genome_scale_modeling.catalog import (
    ModelCatalogError,
    _require_contained_path,
    _workspace_data_root,
    normalize_model_name,
    sha256_file,
)


PRESET_RELATIVE_PATH = Path("genome_scale_metabolic_models/micom_presets.json")


@dataclass(frozen=True)
class MicomPreset:
    """One reviewed community configuration and its source-script receipt."""

    preset_id: str
    aliases: tuple[str, ...]
    models: tuple[str, ...]
    abundances: tuple[float, ...]
    medium: dict[str, float]
    default_fraction: float
    source_relative_file: str
    source_sha256: str
    source_path: Path

    def public_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "aliases": list(self.aliases),
            "models": list(self.models),
            "abundances": list(self.abundances),
            "medium": dict(sorted(self.medium.items())),
            "default_fraction": self.default_fraction,
            "source_relative_file": self.source_relative_file,
            "source_sha256": self.source_sha256,
        }


class MicomPresetCatalog:
    """Exact alias index for reviewed MICOM presets in one workspace."""

    def __init__(self, presets: tuple[MicomPreset, ...]):
        self.presets = presets
        self._aliases = _build_alias_index(presets)

    @classmethod
    def from_workspace(cls, workspace_data_dir: str | Path | None = None):
        """Load and verify the private preset catalog under a trusted data root."""
        data_root = _workspace_data_root(workspace_data_dir)
        preset_path = (data_root / PRESET_RELATIVE_PATH).resolve()
        _require_contained_path(preset_path, data_root, "MICOM preset catalog")
        if not preset_path.is_file():
            raise FileNotFoundError(f"MICOM preset catalog not found at {preset_path}.")
        document = json.loads(preset_path.read_text())
        presets = _load_presets(document, preset_path, data_root)
        return cls(presets)

    def list_presets(self, query: str = "") -> list[dict[str, Any]]:
        """Return reviewed presets, optionally filtered by a literal name fragment."""
        normalized_query = normalize_model_name(query) if query.strip() else ""
        matches = []
        for preset in self.presets:
            searchable = (preset.preset_id, *preset.aliases)
            if normalized_query and not any(
                normalized_query in normalize_model_name(value)
                for value in searchable
            ):
                continue
            matches.append(preset.public_dict())
        return matches

    def resolve(self, requested_name: str) -> MicomPreset:
        """Resolve one exact normalized preset ID or alias."""
        normalized = normalize_model_name(requested_name)
        candidates = self._aliases.get(normalized, ())
        if not candidates:
            available = ", ".join(preset.preset_id for preset in self.presets)
            raise ModelCatalogError(
                f"No MICOM preset matches {requested_name!r}. Available presets: "
                f"{available}."
            )
        if len(candidates) > 1:
            candidate_ids = ", ".join(preset.preset_id for preset in candidates)
            raise ModelCatalogError(
                f"MICOM preset {requested_name!r} is ambiguous: {candidate_ids}."
            )
        preset = candidates[0]
        _verify_source(preset)
        return preset


def _load_presets(
    document: dict[str, Any],
    preset_path: Path,
    data_root: Path,
) -> tuple[MicomPreset, ...]:
    if document.get("schema_version") != 1:
        raise ModelCatalogError(f"{preset_path}: schema_version must be 1")
    raw_presets = document.get("presets")
    if not isinstance(raw_presets, list) or not raw_presets:
        raise ModelCatalogError(f"{preset_path}: presets must be a non-empty list")
    presets = tuple(
        _load_preset(raw_preset, preset_path.parent, data_root)
        for raw_preset in raw_presets
    )
    preset_ids = [preset.preset_id for preset in presets]
    if len(preset_ids) != len(set(preset_ids)):
        raise ModelCatalogError(f"{preset_path}: preset IDs must be unique")
    return presets


def _load_preset(raw: Any, preset_root: Path, data_root: Path) -> MicomPreset:
    if not isinstance(raw, dict):
        raise ModelCatalogError("Every MICOM preset must be a mapping.")
    preset_id = str(raw.get("preset_id") or "").strip()
    aliases = raw.get("aliases") or []
    models = raw.get("models") or []
    abundances = raw.get("abundances") or []
    medium = raw.get("medium") or {}
    default_fraction = raw.get("default_fraction")
    source_file = str(raw.get("source_file") or "").strip()
    source_sha256 = str(raw.get("source_sha256") or "").strip().lower()
    _validate_preset_fields(
        preset_id,
        aliases,
        models,
        abundances,
        medium,
        default_fraction,
        source_file,
        source_sha256,
    )
    source_path = (preset_root / source_file).resolve()
    _require_contained_path(source_path, preset_root, f"MICOM preset {preset_id!r}")
    return MicomPreset(
        preset_id=preset_id,
        aliases=tuple(aliases),
        models=tuple(models),
        abundances=tuple(float(value) for value in abundances),
        medium={str(key): float(value) for key, value in medium.items()},
        default_fraction=float(default_fraction),
        source_relative_file=str(source_path.relative_to(data_root)),
        source_sha256=source_sha256,
        source_path=source_path,
    )


def _validate_preset_fields(
    preset_id: str,
    aliases: Any,
    models: Any,
    abundances: Any,
    medium: Any,
    default_fraction: Any,
    source_file: str,
    source_sha256: str,
) -> None:
    valid_names = isinstance(aliases, list) and all(
        isinstance(alias, str) and alias.strip() for alias in aliases
    )
    valid_models = isinstance(models, list) and len(models) >= 2 and all(
        isinstance(model, str) and model.strip() for model in models
    )
    valid_abundances = (
        isinstance(abundances, list)
        and len(abundances) == len(models)
        and all(_positive_finite(value) for value in abundances)
        and math.isclose(sum(abundances), 1.0, abs_tol=1e-9)
    )
    valid_medium = isinstance(medium, dict) and bool(medium) and all(
        isinstance(key, str)
        and key.strip()
        and _nonnegative_finite(value)
        for key, value in medium.items()
    )
    if not preset_id or not valid_names:
        raise ModelCatalogError("Every MICOM preset requires an ID and name aliases.")
    if not valid_models or not valid_abundances:
        raise ModelCatalogError(
            f"MICOM preset {preset_id!r} requires aligned models and abundances."
        )
    if not valid_medium:
        raise ModelCatalogError(f"MICOM preset {preset_id!r} has invalid medium.")
    if not _fraction(default_fraction):
        raise ModelCatalogError(
            f"MICOM preset {preset_id!r} has invalid default_fraction."
        )
    if Path(source_file).is_absolute() or not source_file:
        raise ModelCatalogError(f"MICOM preset {preset_id!r} has invalid source_file.")
    if len(source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in source_sha256
    ):
        raise ModelCatalogError(
            f"MICOM preset {preset_id!r} has invalid source SHA-256."
        )


def _build_alias_index(
    presets: tuple[MicomPreset, ...],
) -> dict[str, tuple[MicomPreset, ...]]:
    aliases: dict[str, list[MicomPreset]] = {}
    for preset in presets:
        for value in (preset.preset_id, *preset.aliases):
            normalized = normalize_model_name(value)
            if not normalized:
                raise ModelCatalogError(
                    f"MICOM preset {preset.preset_id!r} has an empty alias."
                )
            aliases.setdefault(normalized, []).append(preset)
    return {
        name: tuple({preset.preset_id: preset for preset in found}.values())
        for name, found in aliases.items()
    }


def _verify_source(preset: MicomPreset) -> None:
    if not preset.source_path.is_file() or preset.source_path.is_symlink():
        raise FileNotFoundError(
            f"MICOM preset source not found at {preset.source_path}."
        )
    actual_sha256 = sha256_file(preset.source_path)
    if actual_sha256 != preset.source_sha256:
        raise ModelCatalogError(
            f"SHA-256 mismatch for MICOM preset {preset.preset_id}: expected "
            f"{preset.source_sha256}, found {actual_sha256}."
        )


def _positive_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _nonnegative_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def _fraction(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 < value <= 1
