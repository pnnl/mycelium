"""Expose the bounded COBRApy and MICOM provider as a stdio MCP server.

The server is deliberately thin: each tool delegates to deterministic domain
code and converts failures into explicit structured envelopes. Start it with
``python -m genome_scale_modeling.mcp_server``.
"""

from __future__ import annotations

from typing import Literal

from fastmcp import FastMCP

from genome_scale_modeling.analyses import (
    inspect_model as inspect_cataloged_model,
)
from genome_scale_modeling.analyses import (
    run_cobra_task as execute_cobra_task,
)
from genome_scale_modeling.analyses import (
    run_micom_tradeoff as execute_micom_tradeoff,
)
from genome_scale_modeling.catalog import ModelCatalog
from genome_scale_modeling.micom_presets import MicomPresetCatalog


mcp = FastMCP("genome-scale-modeling")


@mcp.tool()
def list_models(query: str = "") -> dict:
    """List cataloged workspace models and exact aliases.

    Use this before an analysis when a model name has not already been resolved.
    `query` is only a literal normalized filter; it is not fuzzy matching.
    """
    return _structured_call(
        "list_models",
        lambda: {
            "ok": True,
            "operation": "list_models",
            "models": ModelCatalog.from_workspace().list_models(query),
        },
    )


@mcp.tool()
def inspect_model(model: str) -> dict:
    """Load one catalog-resolved SBML model and report its objective and structure."""
    return _structured_call(
        "inspect_model",
        lambda: inspect_cataloged_model(model),
    )


@mcp.tool()
def run_cobra_task(
    task: Literal["fba", "pfba", "fva"],
    model: str,
    reactions: list[str] | None = None,
    objective: str | None = None,
    fraction_of_optimum: float = 1.0,
    loopless: bool = False,
) -> dict:
    """Run solver-backed FBA, pFBA, or bounded FVA on one cataloged model.

    FVA requires explicit reactions. Reactions may use an exact SBML ID, name,
    or annotation such as a BiGG reaction identifier. A pFBA zero is one
    parsimonious solution; only an FVA range with both bounds at zero supports
    a forced-zero claim.
    """
    return _structured_call(
        f"cobra_{task}",
        lambda: execute_cobra_task(
            task,
            model,
            reactions=reactions,
            objective=objective,
            fraction_of_optimum=fraction_of_optimum,
            loopless=loopless,
        ),
    )


@mcp.tool()
def list_micom_presets(query: str = "") -> dict:
    """List reviewed MICOM presets and their source-script receipts."""
    return _structured_call(
        "list_micom_presets",
        lambda: {
            "ok": True,
            "operation": "list_micom_presets",
            "presets": MicomPresetCatalog.from_workspace().list_presets(query),
        },
    )


@mcp.tool()
def run_micom_tradeoff(
    models: list[str] | None = None,
    abundances: list[float] | None = None,
    medium: dict[str, float] | None = None,
    fraction: float | None = None,
    fluxes: bool = False,
    pfba: bool = False,
    preset: str | None = None,
) -> dict:
    """Build a catalog-resolved MICOM community and run cooperative tradeoff.

    Supply at least two unique catalog model names, positive abundances summing
    to one, a non-empty medium, and a fraction in `(0, 1]`, or name a reviewed
    preset. Explicit values override the corresponding preset fields.
    """
    return _structured_call(
        "micom_cooperative_tradeoff",
        lambda: execute_micom_tradeoff(
            models,
            abundances,
            medium,
            fraction,
            fluxes=fluxes,
            pfba_fluxes=pfba,
            preset_name=preset,
        ),
    )


def _structured_call(operation: str, call) -> dict:
    try:
        return call()
    except Exception as error:
        return {
            "ok": False,
            "operation": operation,
            "error_type": type(error).__name__,
            "error": str(error),
            "successful_solver_receipt": False,
        }


if __name__ == "__main__":
    mcp.run()
