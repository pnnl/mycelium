"""Calculate two alternative plans' expected analyst effort from explicit inputs.

The pooled plan includes a probability-weighted reanalysis. Stratification has a
fixed forecast. Calculations use decimal inputs and convert to JSON numbers only
when emitting a result. Start with validate_inputs and measures.
"""

from decimal import Decimal
import math
import re

from opal.optimization.browser_command_validation import CommandError

MODEL = "pooled-reanalysis-v1"
OPTIONS = ("pool", "stratify")
NUMBERS = ("pool_hours", "stratify_hours", "rework_hours", "rework_probability", "rate_per_hour")
FIELDS = {*NUMBERS, "unit", "feasible", "currency"}


def number(value, *, probability=False):
    if type(value) not in (int, float):
        raise CommandError(422, "invalid_quantity")
    result = Decimal(str(value))
    if not result.is_finite() or result < 0 or (probability and result > 1):
        raise CommandError(422, "invalid_quantity")
    if not math.isfinite(float(result)):
        raise CommandError(422, "invalid_quantity")
    return result


def _json_number(value):
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise CommandError(422, "quantity_out_of_range")
    return result


def _option_map(value):
    return isinstance(value, dict) and set(value) == set(OPTIONS)


def validate_inputs(inputs):
    """Check declared units, feasibility, currencies and all supplied model quantities."""
    if not isinstance(inputs, dict) or set(inputs) != FIELDS or inputs["unit"] != "analyst_hours":
        raise CommandError(422, "invalid_planning_inputs")
    for key in NUMBERS:
        if inputs[key] is not None:
            number(inputs[key], probability=key == "rework_probability")
    feasible = inputs["feasible"]
    if not _option_map(feasible) or any(type(flag) is not bool for flag in feasible.values()):
        raise CommandError(422, "invalid_feasibility")
    currency = inputs["currency"]
    if isinstance(currency, dict) and not _option_map(currency):
        raise CommandError(422, "invalid_currency")
    codes = currency.values() if isinstance(currency, dict) else [currency]
    if any(code is not None and (not isinstance(code, str) or not re.fullmatch("[A-Z]{3}", code)) for code in codes):
        raise CommandError(422, "invalid_currency")
    measures(inputs, "pool")


def _forecast(inputs, option):
    base = inputs["pool_hours" if option == "pool" else "stratify_hours"]
    if base is None:
        return None
    hours = number(base)
    if option == "pool":
        probability, extra = inputs["rework_probability"], inputs["rework_hours"]
        if probability is None or extra is None:
            return None
        hours += number(probability) * number(extra)
    return hours


def measures(inputs, baseline):
    """Compare feasible plans under one set of assumptions and explain unavailable deltas."""
    alternative = "stratify" if baseline == "pool" else "pool"
    before, after = _forecast(inputs, baseline), _forecast(inputs, alternative)
    difference = None
    reason = None
    if not all(inputs["feasible"].values()):
        reason = "infeasible_alternative"
    elif before is None or after is None:
        reason = "missing_effort_input"
    else:
        difference = after - before
    currency = inputs["currency"]
    if isinstance(currency, dict):
        currency = currency["pool"] if currency["pool"] == currency["stratify"] else None
    cost = None
    if not reason and inputs["rate_per_hour"] is None:
        reason = "missing_labor_rate"
    if not reason and not currency:
        reason = "missing_or_incompatible_currency"
    if not reason:
        cost = difference * number(inputs["rate_per_hour"])
    extra = inputs["rework_hours"]
    threshold = None
    if extra and inputs["stratify_hours"] is not None and inputs["pool_hours"] is not None:
        ratio = (number(inputs["stratify_hours"]) - number(inputs["pool_hours"])) / number(extra)
        if 0 <= ratio <= 1:
            threshold = _json_number(ratio)
    return dict(baseline=baseline, alternative=alternative, baseline_expected_hours=_json_number(before),
                alternative_expected_hours=_json_number(after), delta_expected_hours=_json_number(difference),
                delta_expected_labor_cost=_json_number(cost), currency=currency, rate_per_hour=inputs["rate_per_hour"],
                rework_probability=inputs["rework_probability"], break_even_probability=threshold,
                unavailable_reason=reason)


def forecast_change(old, new, baseline):
    """Return the same plan's revision-to-revision change in expected analyst-hours."""
    before, after = _forecast(old, baseline), _forecast(new, baseline)
    delta = after - before if before is not None and after is not None else None
    return dict(option=baseline, old_expected_hours=_json_number(before), new_expected_hours=_json_number(after),
                delta_hours=_json_number(delta), old_rework_probability=old["rework_probability"],
                new_rework_probability=new["rework_probability"])


def actual_variance(inputs, option, observed):
    forecast = _forecast(inputs, option)
    if forecast is None:
        raise CommandError(409, "missing_selected_forecast")
    return dict(option=option, observed_hours=observed, own_forecast_hours=_json_number(forecast),
                variance_hours=_json_number(number(observed) - forecast))
