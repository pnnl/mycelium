"""Execute bounded, solver-backed COBRApy and MICOM workflows with receipts.

Every entry point resolves catalog names, verifies model hashes, loads fresh
models, and returns structured provenance with the numeric result. Start with
``inspect_model``, ``run_cobra_task``, or ``run_micom_tradeoff``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import cobra
import pandas as pd
from cobra.flux_analysis import flux_variability_analysis, pfba
from cobra.io import read_sbml_model

from genome_scale_modeling.catalog import ModelCatalog, ModelRecord
from genome_scale_modeling.micom_presets import MicomPreset, MicomPresetCatalog


MAX_SELECTED_REACTIONS = 100
MAX_REPORTED_FLUXES = 25
ZERO_TOLERANCE = 1e-9
FVA_INTERVAL_TOLERANCE = 1e-8


class AnalysisInputError(ValueError):
    """Raised before a solver call when an analysis request is invalid."""


class AnalysisExecutionError(RuntimeError):
    """Raised when a solver fails to return an optimal result."""


def inspect_model(model_name: str) -> dict[str, Any]:
    """Load one cataloged SBML model and return bounded structural metadata."""
    catalog = ModelCatalog.from_workspace()
    record = catalog.resolve(model_name)
    model = _load_model(record)
    return {
        "ok": True,
        "operation": "inspect_model",
        "model": _model_receipt(record, model),
        "structure": {
            "model_id": model.id,
            "model_name": model.name,
            "reaction_count": len(model.reactions),
            "metabolite_count": len(model.metabolites),
            "gene_count": len(model.genes),
            "compartments": dict(model.compartments),
            "exchange_reactions": [
                {"id": reaction.id, "name": reaction.name}
                for reaction in list(model.exchanges)[:MAX_REPORTED_FLUXES]
            ],
        },
    }


def run_cobra_task(
    task: Literal["fba", "pfba", "fva"],
    model_name: str,
    reactions: list[str] | None = None,
    objective: str | None = None,
    fraction_of_optimum: float = 1.0,
    loopless: bool = False,
) -> dict[str, Any]:
    """Run one explicit COBRA task against a catalog-resolved model."""
    normalized_task = str(task).casefold()
    if normalized_task not in {"fba", "pfba", "fva"}:
        raise AnalysisInputError("task must be one of: fba, pfba, fva")
    catalog = ModelCatalog.from_workspace()
    record = catalog.resolve(model_name)
    model = _load_model(record)
    objective_id = _set_objective(model, objective)
    selected_ids = _selected_reaction_ids(model, reactions or [])
    if normalized_task == "fva" and not selected_ids:
        raise AnalysisInputError(
            "FVA requires one or more explicit reaction IDs, names, or annotations."
        )
    if not 0 < fraction_of_optimum <= 1:
        raise AnalysisInputError("fraction_of_optimum must be greater than 0 and at most 1")

    if normalized_task == "fba":
        return _run_fba(model, record, selected_ids, objective_id)
    if normalized_task == "pfba":
        return _run_pfba(model, record, selected_ids, objective_id)
    return _run_fva(
        model,
        record,
        selected_ids,
        objective_id,
        fraction_of_optimum,
        loopless,
    )


def run_micom_tradeoff(
    model_names: list[str] | None = None,
    abundances: list[float] | None = None,
    medium: dict[str, float] | None = None,
    fraction: float | None = None,
    fluxes: bool = False,
    pfba_fluxes: bool = False,
    preset_name: str | None = None,
) -> dict[str, Any]:
    """Build a MICOM community and run one cooperative-tradeoff optimization."""
    preset = _resolve_micom_preset(preset_name)
    model_names, abundances, medium, fraction = _apply_micom_preset(
        preset,
        model_names,
        abundances,
        medium,
        fraction,
    )
    records, normalized_abundances = _validate_micom_inputs(
        model_names,
        abundances,
        medium,
        fraction,
    )
    from micom import Community

    taxonomy = pd.DataFrame(
        {
            "id": [record.model_id for record in records],
            "file": [str(record.path) for record in records],
            "abundance": normalized_abundances,
        }
    )
    community = Community(taxonomy, progress=False)
    community.medium = medium
    solution = community.cooperative_tradeoff(
        fraction=fraction,
        fluxes=fluxes,
        pfba=pfba_fluxes,
    )
    solution_status = getattr(solution, "status", None)
    solver_status = getattr(community.solver, "status", None)
    status = str(solution_status or solver_status or "unknown")
    if status != "optimal":
        raise AnalysisExecutionError(
            f"MICOM cooperative tradeoff returned solver status {status!r}."
        )
    member_abundances = dict(
        zip(
            [record.model_id for record in records],
            normalized_abundances,
        )
    )
    return {
        "ok": True,
        "operation": "micom_cooperative_tradeoff",
        "models": [record.public_dict() for record in records],
        "runtime": _runtime_receipt(community),
        "preset": preset.public_dict() if preset else None,
        "configuration": {
            "abundances": member_abundances,
            "medium": dict(sorted(medium.items())),
            "medium_summary": _medium_summary(medium),
            "medium_units": "not specified by the reviewed preset or request",
            "fraction": fraction,
            "fluxes": fluxes,
            "pfba": pfba_fluxes,
        },
        "solver": {
            "status": status,
            "community_growth_rate": _finite_or_none(
                getattr(solution, "growth_rate", None)
            ),
            "growth_rate_units": "not specified by the provider input models",
        },
        "members": _micom_member_records(solution),
        "flux_summary": _micom_flux_summary(solution) if fluxes else [],
        "executed_at": _utc_now(),
    }


def _resolve_micom_preset(preset_name: str | None) -> MicomPreset | None:
    if not preset_name:
        return None
    return MicomPresetCatalog.from_workspace().resolve(preset_name)


def _apply_micom_preset(
    preset: MicomPreset | None,
    model_names: list[str] | None,
    abundances: list[float] | None,
    medium: dict[str, float] | None,
    fraction: float | None,
) -> tuple[list[str], list[float], dict[str, float], float]:
    if preset:
        model_names = model_names if model_names is not None else list(preset.models)
        abundances = abundances if abundances is not None else list(preset.abundances)
        medium = medium if medium is not None else dict(preset.medium)
        fraction = fraction if fraction is not None else preset.default_fraction
    missing = []
    if model_names is None:
        missing.append("models")
    if abundances is None:
        missing.append("abundances")
    if medium is None:
        missing.append("medium")
    if fraction is None:
        missing.append("fraction")
    if missing:
        raise AnalysisInputError(
            "MICOM requires explicit " + ", ".join(missing) + " or a reviewed preset."
        )
    return model_names, abundances, medium, fraction


def _load_model(record: ModelRecord):
    _reject_unsafe_xml(record.path)
    try:
        return read_sbml_model(str(record.path))
    except Exception as error:
        raise AnalysisInputError(
            f"COBRApy could not load {record.model_id}: {error}"
        ) from error


def _reject_unsafe_xml(path: Path) -> None:
    content = path.read_bytes()
    upper_content = content.upper()
    if b"<!DOCTYPE" in upper_content or b"<!ENTITY" in upper_content:
        raise AnalysisInputError(
            f"SBML file {path.name} contains a forbidden XML document type/entity."
        )


def _set_objective(model, objective: str | None) -> str:
    if objective:
        objective_id = _resolve_reaction_ids(model, [objective])[0]
        model.objective = objective_id
        return objective_id
    objective_reactions = [
        reaction.id
        for reaction in model.reactions
        if abs(float(reaction.objective_coefficient)) > ZERO_TOLERANCE
    ]
    if len(objective_reactions) == 1:
        return objective_reactions[0]
    return str(model.objective.expression)


def _selected_reaction_ids(model, reactions: list[str]) -> list[str]:
    if len(reactions) > MAX_SELECTED_REACTIONS:
        raise AnalysisInputError(
            f"At most {MAX_SELECTED_REACTIONS} reactions may be requested."
        )
    return _resolve_reaction_ids(model, reactions)


def _resolve_reaction_ids(model, requested: list[str]) -> list[str]:
    alias_index = _reaction_alias_index(model)
    resolved: list[str] = []
    for value in requested:
        normalized = _normalize_reaction_name(value)
        candidates = alias_index.get(normalized, ())
        if not candidates:
            raise AnalysisInputError(
                f"Reaction {value!r} did not exactly match an ID, name, or annotation."
            )
        if len(candidates) > 1:
            raise AnalysisInputError(
                f"Reaction {value!r} is ambiguous: {', '.join(candidates)}."
            )
        resolved.append(candidates[0])
    return list(dict.fromkeys(resolved))


def _reaction_alias_index(model) -> dict[str, tuple[str, ...]]:
    index: dict[str, list[str]] = {}
    for reaction in model.reactions:
        aliases = [reaction.id, reaction.name]
        for value in reaction.annotation.values():
            aliases.extend(value if isinstance(value, list) else [value])
        for alias in aliases:
            normalized = _normalize_reaction_name(alias)
            if normalized:
                index.setdefault(normalized, []).append(reaction.id)
    return {
        alias: tuple(dict.fromkeys(reaction_ids))
        for alias, reaction_ids in index.items()
    }


def _normalize_reaction_name(value: Any) -> str:
    return "".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


def _run_fba(model, record: ModelRecord, reaction_ids: list[str], objective: str):
    solution = model.optimize()
    _require_optimal(solution.status, "FBA")
    return _cobra_solution_result(
        operation="fba",
        model=model,
        record=record,
        solution=solution,
        reaction_ids=reaction_ids,
        objective=objective,
        interpretation=(
            "This is one optimal flux solution; alternative optimal flux "
            "distributions may exist."
        ),
    )


def _run_pfba(model, record: ModelRecord, reaction_ids: list[str], objective: str):
    optimum = model.optimize()
    _require_optimal(optimum.status, "pFBA prerequisite FBA")
    solution = pfba(model)
    _require_optimal(solution.status, "pFBA")
    result = _cobra_solution_result(
        operation="pfba",
        model=model,
        record=record,
        solution=solution,
        reaction_ids=reaction_ids,
        objective=objective,
        interpretation=(
            "This is one parsimonious optimal solution. A zero flux here does "
            "not prove the reaction is forced to zero; use FVA for that claim."
        ),
        objective_value=optimum.objective_value,
    )
    result["solver"]["parsimonious_total_flux"] = _finite_or_none(
        solution.objective_value
    )
    return result


def _run_fva(
    model,
    record: ModelRecord,
    reaction_ids: list[str],
    objective: str,
    fraction_of_optimum: float,
    loopless: bool,
):
    optimum = model.optimize()
    _require_optimal(optimum.status, "FVA prerequisite FBA")
    frame = flux_variability_analysis(
        model,
        reaction_list=reaction_ids,
        fraction_of_optimum=fraction_of_optimum,
        loopless="fastSNP" if loopless else None,
    )
    ranges = []
    for reaction_id, row in frame.iterrows():
        minimum, maximum = _ordered_fva_interval(
            reaction_id,
            float(row["minimum"]),
            float(row["maximum"]),
        )
        ranges.append(
            {
                "reaction_id": reaction_id,
                "minimum": minimum,
                "maximum": maximum,
                "forced_to_zero": (
                    abs(minimum) <= ZERO_TOLERANCE
                    and abs(maximum) <= ZERO_TOLERANCE
                ),
            }
        )
    return {
        "ok": True,
        "operation": "fva",
        "model": _model_receipt(record, model),
        "configuration": {
            "objective": objective,
            "reactions": reaction_ids,
            "fraction_of_optimum": fraction_of_optimum,
            "loopless": loopless,
            "zero_tolerance": ZERO_TOLERANCE,
            "interval_order_tolerance": FVA_INTERVAL_TOLERANCE,
        },
        "solver": {
            "status": str(optimum.status),
            "optimal_objective_value": _finite_or_none(optimum.objective_value),
            "objective_units": "not specified by the SBML model",
            "flux_units": "not specified by the SBML model",
        },
        "flux_ranges": ranges,
        "interpretation": (
            "Only reactions with forced_to_zero=true have both FVA bounds at "
            "zero within the reported tolerance."
        ),
        "executed_at": _utc_now(),
    }


def _cobra_solution_result(
    *,
    operation: str,
    model,
    record: ModelRecord,
    solution,
    reaction_ids: list[str],
    objective: str,
    interpretation: str,
    objective_value: Any | None = None,
) -> dict[str, Any]:
    reported_ids = reaction_ids or _top_flux_ids(solution.fluxes)
    return {
        "ok": True,
        "operation": operation,
        "model": _model_receipt(record, model),
        "configuration": {
            "objective": objective,
            "requested_reactions": reaction_ids,
            "reported_flux_limit": MAX_REPORTED_FLUXES,
        },
        "solver": {
            "status": str(solution.status),
            "objective_value": _finite_or_none(
                solution.objective_value
                if objective_value is None
                else objective_value
            ),
            "objective_units": "not specified by the SBML model",
            "flux_units": "not specified by the SBML model",
        },
        "fluxes": [
            {
                "reaction_id": reaction_id,
                "flux": float(solution.fluxes[reaction_id]),
            }
            for reaction_id in reported_ids
        ],
        "interpretation": interpretation,
        "executed_at": _utc_now(),
    }


def _top_flux_ids(fluxes) -> list[str]:
    ordered = fluxes.abs().sort_values(ascending=False)
    nonzero = ordered[ordered > ZERO_TOLERANCE]
    return list(nonzero.head(MAX_REPORTED_FLUXES).index)


def _ordered_fva_interval(
    reaction_id: str,
    minimum: float,
    maximum: float,
) -> tuple[float, float]:
    if minimum <= maximum:
        return minimum, maximum
    inversion = minimum - maximum
    if inversion > FVA_INTERVAL_TOLERANCE:
        raise AnalysisExecutionError(
            f"FVA returned an invalid interval for {reaction_id}: "
            f"minimum={minimum}, maximum={maximum}."
        )
    midpoint = (minimum + maximum) / 2
    return midpoint, midpoint


def _model_receipt(record: ModelRecord, model) -> dict[str, Any]:
    receipt = record.public_dict()
    receipt.update(
        {
            "cobra_model_id": model.id,
            "cobra_model_name": model.name,
            "objective_expression": str(model.objective.expression),
            "solver": _solver_name(model),
            "cobra_version": cobra.__version__,
        }
    )
    return receipt


def _runtime_receipt(model_or_community) -> dict[str, Any]:
    return {
        "cobra_version": cobra.__version__,
        "micom_version": _package_version("micom"),
        "solver": _solver_name(model_or_community),
    }


def _solver_name(model_or_community) -> str:
    solver = getattr(model_or_community, "solver", None)
    interface = getattr(solver, "interface", None)
    return str(getattr(interface, "__name__", interface or solver or "unknown"))


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not-installed"


def _require_optimal(status: Any, operation: str) -> None:
    if str(status) != "optimal":
        raise AnalysisExecutionError(
            f"{operation} returned solver status {status!r}; no flux claim is valid."
        )


def _validate_micom_inputs(
    model_names: list[str],
    abundances: list[float],
    medium: dict[str, float],
    fraction: float,
) -> tuple[list[ModelRecord], list[float]]:
    if len(model_names) < 2:
        raise AnalysisInputError("MICOM requires at least two community models.")
    if len(model_names) != len(abundances):
        raise AnalysisInputError("model_names and abundances must have equal lengths.")
    if not 0 < fraction <= 1:
        raise AnalysisInputError("MICOM fraction must be greater than 0 and at most 1.")
    normalized_abundances = [float(value) for value in abundances]
    if any(value <= 0 for value in normalized_abundances):
        raise AnalysisInputError("Every MICOM abundance must be positive.")
    if not math.isclose(sum(normalized_abundances), 1.0, abs_tol=1e-6):
        raise AnalysisInputError("MICOM abundances must sum to 1.0.")
    if not medium or any(float(value) < 0 for value in medium.values()):
        raise AnalysisInputError("MICOM medium must contain non-negative uptake bounds.")
    catalog = ModelCatalog.from_workspace()
    records = [catalog.resolve(name) for name in model_names]
    if len({record.model_id for record in records}) != len(records):
        raise AnalysisInputError("MICOM community model names must resolve uniquely.")
    return records, normalized_abundances


def _micom_member_records(solution) -> list[dict[str, Any]]:
    members = getattr(solution, "members", None)
    if members is None:
        return []
    if hasattr(members, "reset_index"):
        frame = members.copy()
        frame.index.name = "member"
        frame = frame.reset_index()
    else:
        frame = members
    records = frame.to_dict(orient="records")
    return [
        {str(key): _finite_or_none(value) for key, value in record.items()}
        for record in records
    ]


def _medium_summary(medium: dict[str, float]) -> dict[str, int]:
    positive_bound_count = sum(float(value) > 0 for value in medium.values())
    return {
        "exchange_count": len(medium),
        "positive_bound_count": positive_bound_count,
        "zero_bound_count": len(medium) - positive_bound_count,
    }


def _micom_flux_summary(solution) -> list[dict[str, Any]]:
    fluxes = getattr(solution, "fluxes", None)
    if fluxes is None or not hasattr(fluxes, "stack"):
        return []
    stacked = fluxes.stack().dropna()
    ordered = stacked.reindex(stacked.abs().sort_values(ascending=False).index)
    summary = []
    for index, value in ordered.head(MAX_REPORTED_FLUXES).items():
        summary.append({"index": str(index), "flux": float(value)})
    return summary


def _finite_or_none(value: Any) -> Any:
    if value is None or isinstance(value, str):
        return value
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return numeric if math.isfinite(numeric) else None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
