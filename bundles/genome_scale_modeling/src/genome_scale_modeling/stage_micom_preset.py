"""Stage a reviewed MICOM example script as a reusable workspace preset.

The command statically parses the script's ``taxonomy`` and ``medium``
assignments without executing supplied code. It verifies referenced models
against the private model catalog, copies the source script for provenance,
and atomically updates ``micom_presets.json``. Run this only after reviewing
the supplied script and choosing a stable preset ID and aliases.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
from pathlib import Path
from typing import Any

from genome_scale_modeling.catalog import ModelCatalog, sha256_file
from genome_scale_modeling.micom_presets import PRESET_RELATIVE_PATH


def stage_micom_preset(
    script_path: Path,
    workspace_data_dir: Path,
    preset_id: str,
    aliases: list[str],
    default_fraction: float,
) -> Path:
    """Parse and stage one reviewed script, returning the preset catalog path."""
    script = script_path.resolve()
    workspace_root = workspace_data_dir.resolve()
    if not script.is_file() or script.suffix.casefold() != ".py":
        raise FileNotFoundError(f"MICOM Python script not found at {script}.")
    script_text = script.read_text()
    taxonomy, medium = _parse_reviewed_script(script_text)
    catalog = ModelCatalog.from_workspace(workspace_root)
    canonical_models = _verify_taxonomy_models(taxonomy, catalog)
    abundances = _validated_abundances(taxonomy)

    preset_root = workspace_root / PRESET_RELATIVE_PATH.parent
    source_root = preset_root / "micom_sources"
    source_root.mkdir(parents=True, exist_ok=True)
    staged_script = source_root / script.name
    script_sha256 = sha256_file(script)
    _copy_without_divergent_overwrite(script, staged_script, script_sha256)

    record = {
        "preset_id": preset_id,
        "aliases": aliases,
        "models": canonical_models,
        "abundances": abundances,
        "medium": medium,
        "default_fraction": default_fraction,
        "source_file": str(staged_script.relative_to(preset_root)),
        "source_sha256": script_sha256,
    }
    preset_path = preset_root / PRESET_RELATIVE_PATH.name
    records = _merge_preset_record(preset_path, record)
    _write_presets(preset_path, records)
    return preset_path


def _parse_reviewed_script(script_text: str) -> tuple[dict[str, list], dict[str, float]]:
    tree = ast.parse(script_text)
    taxonomy = None
    medium = None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "medium":
            medium = ast.literal_eval(node.value)
        if target.id == "taxonomy":
            taxonomy = _literal_dataframe_argument(node.value)
    if not isinstance(taxonomy, dict):
        raise ValueError("MICOM script must assign taxonomy from a literal DataFrame.")
    if not isinstance(medium, dict) or not medium:
        raise ValueError("MICOM script must assign a non-empty literal medium mapping.")
    return taxonomy, medium


def _literal_dataframe_argument(value: ast.AST) -> dict[str, list] | None:
    if not isinstance(value, ast.Call) or len(value.args) != 1:
        return None
    function = value.func
    is_dataframe = (
        isinstance(function, ast.Attribute)
        and function.attr == "DataFrame"
    )
    if not is_dataframe:
        return None
    literal = ast.literal_eval(value.args[0])
    return literal if isinstance(literal, dict) else None


def _verify_taxonomy_models(taxonomy: dict[str, list], catalog: ModelCatalog) -> list[str]:
    model_names = taxonomy.get("id")
    filenames = taxonomy.get("file")
    if not isinstance(model_names, list) or not isinstance(filenames, list):
        raise ValueError("MICOM taxonomy requires literal id and file lists.")
    if len(model_names) != len(filenames) or len(model_names) < 2:
        raise ValueError("MICOM taxonomy requires aligned id and file lists.")
    canonical = []
    for model_name, filename in zip(model_names, filenames):
        record = catalog.resolve(str(model_name))
        if record.path.name != str(filename):
            raise ValueError(
                f"MICOM taxonomy maps {model_name!r} to {filename!r}, but the "
                f"catalog resolves it to {record.path.name!r}."
            )
        canonical.append(record.model_id)
    return canonical


def _validated_abundances(taxonomy: dict[str, list]) -> list[float]:
    raw_abundances = taxonomy.get("abundance")
    if not isinstance(raw_abundances, list):
        raise ValueError("MICOM taxonomy requires a literal abundance list.")
    abundances = [float(value) for value in raw_abundances]
    if any(value <= 0 for value in abundances):
        raise ValueError("MICOM abundances must be positive.")
    if abs(sum(abundances) - 1.0) > 1e-9:
        raise ValueError("MICOM abundances must sum to 1.0.")
    return abundances


def _copy_without_divergent_overwrite(
    source: Path,
    destination: Path,
    source_sha256: str,
) -> None:
    if destination.exists():
        if not destination.is_file() or destination.is_symlink():
            raise ValueError(f"Unsafe MICOM source destination: {destination}.")
        if sha256_file(destination) != source_sha256:
            raise FileExistsError(
                f"Refusing to overwrite divergent MICOM source {destination}."
            )
        return
    shutil.copyfile(source, destination)


def _merge_preset_record(preset_path: Path, record: dict[str, Any]) -> list[dict]:
    existing = []
    if preset_path.exists():
        document = json.loads(preset_path.read_text())
        if document.get("schema_version") != 1:
            raise ValueError(f"{preset_path}: schema_version must be 1")
        existing = list(document.get("presets") or [])
    for current in existing:
        if current.get("preset_id") != record["preset_id"]:
            continue
        if current != record:
            raise FileExistsError(
                f"Refusing to overwrite divergent MICOM preset {record['preset_id']!r}."
            )
        return existing
    return sorted([*existing, record], key=lambda item: item["preset_id"])


def _write_presets(preset_path: Path, records: list[dict]) -> None:
    document = {"schema_version": 1, "presets": records}
    temporary_path = preset_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(preset_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--workspace-data-dir", type=Path, required=True)
    parser.add_argument("--preset-id", required=True)
    parser.add_argument("--alias", action="append", default=[])
    parser.add_argument("--default-fraction", type=float, required=True)
    arguments = parser.parse_args()
    preset_path = stage_micom_preset(
        arguments.script,
        arguments.workspace_data_dir,
        arguments.preset_id,
        arguments.alias,
        arguments.default_fraction,
    )
    print(preset_path)


if __name__ == "__main__":
    main()
