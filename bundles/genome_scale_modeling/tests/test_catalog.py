"""Test contract: model names resolve only through a contained hash catalog.

How: create tiny cataloged files and check exact aliases, unknown names, and
post-catalog mutation. Out of scope: SBML parsing and solver behavior.
"""

from __future__ import annotations

import shutil

import pytest

from genome_scale_modeling.catalog import ModelCatalog, ModelCatalogError, ModelNotFoundError
from genome_scale_modeling.stage_models import stage_models


def test_condition_order_and_long_names_resolve_to_one_model(cataloged_workspace):
    """Canonical, reversed-condition, and long-form aliases resolve to WT_Cit."""
    cataloged_workspace()
    catalog = ModelCatalog.from_workspace()

    resolved_ids = {
        catalog.resolve(name).model_id
        for name in ("WT_Cit", "Cit_WT", "WT citrate", "wild-type citrate")
    }

    assert resolved_ids == {"WT_Cit"}


def test_unknown_model_fails_with_available_catalog_names(cataloged_workspace):
    """An unknown model never falls back to a fuzzy or neighboring match."""
    cataloged_workspace()

    with pytest.raises(ModelNotFoundError, match="Available models: WT_Cit"):
        ModelCatalog.from_workspace().resolve("WT glucose")


def test_catalog_hash_mismatch_blocks_model_use(cataloged_workspace):
    """A model altered after cataloging is refused, even when its length is unchanged."""
    workspace = cataloged_workspace()
    model_path = workspace / "genome_scale_metabolic_models/WT_Cit.xml"
    cataloged_bytes = model_path.read_bytes()

    model_path.write_bytes(cataloged_bytes + b"\n")
    with pytest.raises(ModelCatalogError, match="Size mismatch"):
        ModelCatalog.from_workspace().resolve("WT_Cit")

    model_path.write_bytes(cataloged_bytes[:-1] + b"#")
    with pytest.raises(ModelCatalogError, match="SHA-256 mismatch"):
        ModelCatalog.from_workspace().resolve("WT_Cit")


def test_staging_an_additional_model_set_merges_the_verified_catalog(
    cataloged_workspace,
    tmp_path,
):
    """A later reviewed model set is added without dropping existing catalog entries."""
    workspace = cataloged_workspace()
    source = tmp_path / "additional_models"
    source.mkdir()
    shutil.copyfile(
        workspace / "genome_scale_metabolic_models/WT_Cit.xml",
        source / "IDP_Cit.xml",
    )

    stage_models(source, workspace)
    model_ids = {record.model_id for record in ModelCatalog.from_workspace().records}

    assert model_ids == {"WT_Cit", "IDP_Cit"}
