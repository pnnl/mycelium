"""Stage SBML files into one workspace and build their exact alias catalog.

The command copies only immediate ``.xml``/``.sbml`` files, refuses divergent
overwrites, records size and SHA-256, and writes the catalog atomically. Run
``python -m genome_scale_modeling.stage_models`` as the operator entry point.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from genome_scale_modeling.catalog import (
    CATALOG_RELATIVE_PATH,
    MAX_MODEL_BYTES,
    SUPPORTED_MODEL_SUFFIXES,
    sha256_file,
)


GENOTYPE_ALIASES = {
    "WT": ("WT", "wild type", "wild-type"),
    "IDP": ("IDP",),
    "MAE": ("MAE",),
    "ZWF": ("ZWF",),
}
CARBON_ALIASES = {
    "Cit": ("Cit", "citrate"),
    "Glu": ("Glu", "glucose"),
    "Mal": ("Mal", "malate"),
}


def stage_models(source_dir: Path, workspace_data_dir: Path) -> Path:
    """Copy a reviewed model set and return the generated catalog path."""
    source_root = source_dir.resolve()
    workspace_root = workspace_data_dir.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Model source directory not found at {source_root}.")
    workspace_root.mkdir(parents=True, exist_ok=True)
    destination_root = workspace_root / CATALOG_RELATIVE_PATH.parent
    destination_root.mkdir(parents=True, exist_ok=True)

    source_models = _source_models(source_root)
    staged_records = [
        _stage_one_model(source_path, destination_root)
        for source_path in source_models
    ]
    catalog_path = destination_root / CATALOG_RELATIVE_PATH.name
    records = _merge_with_existing_catalog(
        catalog_path,
        workspace_root,
        staged_records,
    )
    _write_catalog(catalog_path, records)
    return catalog_path


def _source_models(source_root: Path) -> list[Path]:
    models = sorted(
        path
        for path in source_root.iterdir()
        if path.is_file() and path.suffix.casefold() in SUPPORTED_MODEL_SUFFIXES
    )
    if not models:
        raise ValueError(f"No .xml or .sbml model files found under {source_root}.")
    return models


def _stage_one_model(source_path: Path, destination_root: Path) -> dict:
    _validate_sbml_source(source_path)
    source_sha256 = sha256_file(source_path)
    destination_path = destination_root / source_path.name
    _copy_without_divergent_overwrite(source_path, destination_path, source_sha256)
    return {
        "model_id": source_path.stem,
        "file": source_path.name,
        "aliases": _model_aliases(source_path.stem),
        "sha256": source_sha256,
        "size_bytes": source_path.stat().st_size,
    }


def _validate_sbml_source(source_path: Path) -> None:
    size_bytes = source_path.stat().st_size
    if not 0 < size_bytes <= MAX_MODEL_BYTES:
        raise ValueError(
            f"Model {source_path.name} is empty or exceeds {MAX_MODEL_BYTES} bytes."
        )
    content = source_path.read_bytes()
    upper_content = content.upper()
    if b"<!DOCTYPE" in upper_content or b"<!ENTITY" in upper_content:
        raise ValueError(
            f"Model {source_path.name} contains a forbidden XML document type/entity."
        )
    if b"<SBML" not in upper_content[:4096]:
        raise ValueError(f"Model {source_path.name} does not start as SBML XML.")


def _copy_without_divergent_overwrite(
    source_path: Path,
    destination_path: Path,
    source_sha256: str,
) -> None:
    if destination_path.exists():
        if not destination_path.is_file() or destination_path.is_symlink():
            raise ValueError(f"Unsafe existing model destination: {destination_path}.")
        if sha256_file(destination_path) != source_sha256:
            raise FileExistsError(
                f"Refusing to overwrite divergent model {destination_path}."
            )
        return
    shutil.copyfile(source_path, destination_path)


def _model_aliases(model_id: str) -> list[str]:
    parts = model_id.split("_")
    if len(parts) != 2:
        return []
    genotype, carbon = parts
    genotype_names = GENOTYPE_ALIASES.get(genotype, (genotype,))
    carbon_names = CARBON_ALIASES.get(carbon, (carbon,))
    aliases = {
        f"{genotype_name}_{carbon_name}"
        for genotype_name in genotype_names
        for carbon_name in carbon_names
    }
    aliases.update(
        f"{carbon_name}_{genotype_name}"
        for genotype_name in genotype_names
        for carbon_name in carbon_names
    )
    aliases.update(
        f"{genotype_name} {carbon_name}"
        for genotype_name in genotype_names
        for carbon_name in carbon_names
    )
    return sorted(aliases - {model_id})


def _merge_with_existing_catalog(
    catalog_path: Path,
    workspace_root: Path,
    staged_records: list[dict],
) -> list[dict]:
    if not catalog_path.exists():
        return staged_records
    from genome_scale_modeling.catalog import ModelCatalog

    existing_catalog = ModelCatalog.from_workspace(workspace_root)
    existing_records = [
        {
            "model_id": record.model_id,
            "file": record.path.name,
            "aliases": list(record.aliases),
            "sha256": record.sha256,
            "size_bytes": record.size_bytes,
        }
        for record in existing_catalog.records
    ]
    records_by_id = {record["model_id"]: record for record in existing_records}
    ids_by_file = {record["file"]: record["model_id"] for record in existing_records}
    for staged in staged_records:
        existing = records_by_id.get(staged["model_id"])
        if existing and existing != staged:
            raise FileExistsError(
                f"Refusing to replace divergent catalog model {staged['model_id']!r}."
            )
        existing_id = ids_by_file.get(staged["file"])
        if existing_id and existing_id != staged["model_id"]:
            raise FileExistsError(
                f"Model file {staged['file']!r} is already cataloged as {existing_id!r}."
            )
        records_by_id[staged["model_id"]] = staged
    return sorted(records_by_id.values(), key=lambda record: record["model_id"])


def _write_catalog(catalog_path: Path, records: list[dict]) -> None:
    document = {
        "schema_version": 1,
        "models": records,
    }
    temporary_path = catalog_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(catalog_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workspace-data-dir", type=Path, required=True)
    arguments = parser.parse_args()
    catalog_path = stage_models(arguments.source, arguments.workspace_data_dir)
    print(catalog_path)


if __name__ == "__main__":
    main()
