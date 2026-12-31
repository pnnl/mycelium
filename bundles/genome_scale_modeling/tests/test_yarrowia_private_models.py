"""Test contract: staged Yarrowia and LANL models complete their solver chains.

How: opt in with ``OPAL_RUN_GSMM_PRIVATE=1`` and point the provider at the
private workspace data root, run real FBA, pFBA, and GND FVA for the 12
condition models, and run the LANL MICOM preset. Out of scope: biological pass
ranges, which require Niaz review.
"""

from __future__ import annotations

import os

import pytest

from genome_scale_modeling.analyses import run_cobra_task, run_micom_tradeoff
from genome_scale_modeling.catalog import ModelCatalog


pytestmark = pytest.mark.private_models

if os.getenv("OPAL_RUN_GSMM_PRIVATE") != "1":
    pytest.skip(
        "set OPAL_RUN_GSMM_PRIVATE=1 to run staged Yarrowia models",
        allow_module_level=True,
    )


CONDITION_MODEL_IDS = {
    "IDP_Cit",
    "IDP_Glu",
    "IDP_Mal",
    "MAE_Cit",
    "MAE_Glu",
    "MAE_Mal",
    "WT_Cit",
    "WT_Glu",
    "WT_Mal",
    "ZWF_Cit",
    "ZWF_Glu",
    "ZWF_Mal",
}
MICOM_MODEL_IDS = {"iBA999", "iMS595"}


def test_private_catalog_contains_exactly_the_reviewed_model_set():
    """The 12 condition and two LANL model IDs each name their own staged file."""
    staged_files = {
        record.model_id: record.path.name
        for record in ModelCatalog.from_workspace().records
    }

    assert staged_files == {
        model_id: f"{model_id}.xml"
        for model_id in CONDITION_MODEL_IDS | MICOM_MODEL_IDS
    }


@pytest.mark.parametrize("model_id", sorted(CONDITION_MODEL_IDS))
def test_each_yarrowia_model_runs_fba_pfba_and_gnd_fva(model_id):
    """Each real model returns optimal FBA/pFBA receipts and an ordered GND FVA range."""
    fba = run_cobra_task("fba", model_id, reactions=["GND"])
    parsimonious = run_cobra_task("pfba", model_id, reactions=["GND"])
    variability = run_cobra_task("fva", model_id, reactions=["GND"])
    flux_range = variability["flux_ranges"][0]

    assert fba["solver"]["status"] == "optimal"
    assert parsimonious["solver"]["status"] == "optimal"
    assert parsimonious["solver"]["objective_value"] == pytest.approx(
        fba["solver"]["objective_value"]
    )
    assert flux_range["minimum"] <= flux_range["maximum"]
    assert isinstance(flux_range["forced_to_zero"], bool)


def test_lanl_default_preset_runs_real_micom_tradeoff():
    """The supplied two-member preset returns an optimal MICOM solver receipt."""
    result = run_micom_tradeoff(
        preset_name="lanl_iba999_ims595_default",
        fraction=0.5,
    )

    member_ids = {
        row["member"]
        for row in result["members"]
        if row["member"] != "medium"
    }
    assert result["solver"]["status"] == "optimal"
    assert result["preset"]["source_sha256"]
    assert member_ids == MICOM_MODEL_IDS
