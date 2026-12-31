"""Test contract: COBRA tasks execute real optimizations and preserve semantics.

How: solve a tiny model with two equivalent pathways and one blocked reaction.
Out of scope: biological acceptance values for Niaz's private Yarrowia models.
"""

from __future__ import annotations

import pytest

from genome_scale_modeling.analyses import inspect_model, run_cobra_task


def test_inspection_reports_real_model_objective_and_solver(cataloged_workspace):
    """Inspection loads the SBML model and returns structure plus a hash receipt."""
    cataloged_workspace()

    result = inspect_model("Cit_WT")

    assert result["ok"] is True
    assert result["structure"]["reaction_count"] == 6
    assert result["model"]["sha256"]
    assert result["model"]["solver"] != "unknown"


def test_fba_and_pfba_report_the_real_optimal_objective(cataloged_workspace):
    """FBA and pFBA both preserve the biomass optimum while reporting selected fluxes."""
    cataloged_workspace()

    fba = run_cobra_task("fba", "WT citrate", reactions=["GND"])
    parsimonious = run_cobra_task("pfba", "WT_Cit", reactions=["PRIMARY"])

    assert fba["solver"]["status"] == "optimal"
    assert fba["solver"]["objective_value"] == pytest.approx(10)
    assert parsimonious["solver"]["objective_value"] == pytest.approx(10)
    assert "does not prove" in parsimonious["interpretation"]


def test_fva_distinguishes_degenerate_and_forced_zero_flux(cataloged_workspace):
    """Parallel flux ranges remain variable while an unavailable reaction is forced to zero."""
    cataloged_workspace()

    result = run_cobra_task(
        "fva",
        "WT_Cit",
        reactions=["GND", "blocked reaction"],
        fraction_of_optimum=1.0,
    )
    ranges = {row["reaction_id"]: row for row in result["flux_ranges"]}

    assert ranges["PRIMARY"]["minimum"] == pytest.approx(0)
    assert ranges["PRIMARY"]["maximum"] == pytest.approx(10)
    assert ranges["PRIMARY"]["forced_to_zero"] is False
    assert ranges["BLOCKED"]["forced_to_zero"] is True


def test_fva_requires_bounded_explicit_reactions(cataloged_workspace):
    """An unbounded all-reaction FVA request is rejected before optimization."""
    cataloged_workspace()

    with pytest.raises(ValueError, match="FVA requires"):
        run_cobra_task("fva", "WT_Cit")
