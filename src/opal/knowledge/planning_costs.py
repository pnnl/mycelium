"""Compare feasible alternatives for one owner's decision.

compare keeps native quantities, prices only incremental consequences and
uses each possible finish for a strict deadline. Callers supply authenticated
terms, current holds and mutually exclusive outcomes covering the horizon.
The comparison conveys no authority to carry out a recommendation.
"""

from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from graphlib import TopologicalSorter
import json
import math


def compare(decision: dict) -> dict:
    """Describe the choice under the supplied terms, raising ValueError on inconsistent data.
    Omit unused terms and use null for declared quantities, deadlines or prices still unknown.
    """
    terms = _terms(decision)
    options = _unique(decision.get("options"))
    if not options:
        raise ValueError("A comparison requires at least one option")
    results = [_option(option, terms) for option in options]
    preferred, reason = _choose(results, terms)
    report = dict(terms, options=results, preferred=preferred, reason=reason)
    return json.loads(json.dumps(report, default=_json_number, allow_nan=False))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return value


def _number(value, *, signed=False):
    """Use the finite decimal spelling exactly, even for products beyond decimal context precision.
    A Fraction, such as a computed sample mean, is already exact and is kept as given.
    """
    if value is None:
        return None
    if type(value) not in (int, float, Fraction) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError("Expected a finite number or null")
    if not signed and value < 0:
        raise ValueError("Expected a nonnegative quantity")
    if isinstance(value, Fraction):
        return value
    return Fraction(Decimal(str(value)))


def _json_number(value):
    if not isinstance(value, Fraction):
        raise ValueError("Expected JSON values")
    if value.denominator == 1:
        return value.numerator
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Quantity exceeds JSON number range") from exc
    if not result:
        raise ValueError("Quantity too small for a JSON number")
    return result


def _amounts(values):
    if not isinstance(values, dict):
        raise ValueError("Expected quantities by unit or resource")
    return {_text(key): _number(value) for key, value in values.items()}


def _terms(decision):
    if not isinstance(decision, dict):
        raise ValueError("Expected a decision")
    terms = {key: _text(decision.get(key)) for key in ("owner", "success", "horizon", "objective")}
    if datetime.fromisoformat(terms["horizon"]).utcoffset() is None:
        raise ValueError("The horizon requires a timezone")
    if terms["objective"] not in ("min_elapsed", "max_gain", "qualitative"):
        raise ValueError("Unknown comparison objective")
    if decision.get("risk") not in (None, "mean"):
        raise ValueError("Unknown risk preference")
    if "baseline" in decision:
        terms["baseline"] = _text(decision["baseline"])
    terms["risk"] = decision.get("risk")
    for key in ("rates", "available"):
        terms[key] = _amounts(decision.get(key, {}))
    for key in ("deadline_hours", "delay_rate"):
        if key in decision:
            terms[key] = _number(decision[key])
    return terms


def _same_decision(row, terms):
    for name in ("success", "owner", "objective", "horizon", "baseline"):
        if name in row and row[name] != terms.get(name):
            raise ValueError("Alternatives must answer the same decision")


def _unique(rows, key="id", *, registry=None):
    """Compare repeated claims as JSON so a Boolean cannot alias a numeric quantity."""
    if not isinstance(rows, list):
        raise ValueError("Expected a list of records")
    records = {}
    if registry is None:
        registry = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a record")
        identity = _text(row.get(key))
        if identity in registry:
            recorded = json.dumps(registry[identity], sort_keys=True, allow_nan=False)
            if recorded != json.dumps(row, sort_keys=True, allow_nan=False):
                raise ValueError("Conflicting records for the same identity")
        registry[identity] = row
        records[identity] = row
    return list(records.values())


def _elapsed(option, unknowns):
    intervals = _unique(option.get("intervals", []))
    if not intervals:
        return None
    durations = {}
    parents = {}
    for interval in intervals:
        key = interval["id"]
        durations[key] = _number(interval.get("hours"))
        if durations[key] is None:
            unknowns.add(f"duration of {key}")
        after = interval.get("after", [])
        if not isinstance(after, list):
            raise ValueError("Expected a list of prerequisites")
        parents[key] = {_text(parent) for parent in after}
    finishes = {}
    for key in TopologicalSorter(parents).static_order():
        if key not in durations:
            raise ValueError("Missing prerequisite interval")
        required = [finishes[parent] for parent in parents[key]]
        if durations[key] is None or None in required:
            finishes[key] = None
        else:
            finishes[key] = max(required, default=0) + durations[key]
    if None in finishes.values():
        return None
    return max(finishes.values())


def _holds(option, available, unknowns):
    reasons = option.get("blocked")
    if not isinstance(reasons, list):
        raise ValueError("Runtime holds are required for each option")
    blocked = [_text(reason) for reason in reasons]
    for name, required in _amounts(option.get("requires", {})).items():
        supply = available.get(name)
        if required is None or (required != 0 and supply is None):
            unknowns.add(f"resource balance for {name}")
            blocked.append(f"Unconfirmed capacity for {name}")
        elif required and supply < required:
            blocked.append(f"Insufficient capacity for {name}")
    return blocked


def _distribution(option, unknowns):
    outcomes = _unique(option.get("outcomes", []), key="event")
    if not outcomes:
        return [{"probability": 1}]
    total = 0
    missing = False
    for outcome in outcomes:
        probability = _number(outcome.get("probability"))
        if probability is None:
            unknowns.add(f"probability of {outcome['event']}")
            missing = True
        else:
            total += probability
    if total > 1 or (not missing and total != 1):
        raise ValueError("Outcome probabilities must sum to one")
    return outcomes


def _plus(left, right):
    return None if left is None or right is None else left + right


def _increments(record, registry, base):
    """A shared item has one meaning, but is counted only along paths where it occurs."""
    result = {}
    for field in ("quantities", "benefits"):
        items = _unique(record.get(field, []), registry=registry[field])
        counted = {item["id"] for item in base.get(field, [])}
        result[field] = [item for item in items if item["id"] not in counted]
    return result


def _native(quantities, unknowns):
    native = {}
    for line in quantities:
        unit = _text(line.get("unit"))
        amount = _number(line.get("amount"))
        if amount is None:
            unknowns.add(f"amount of {line['id']}")
        native[unit] = _plus(native.get(unit, 0), amount)
    return native


def _gain(benefits, native, terms, unknowns):
    gain = 0
    for line in benefits:
        points = _number(line.get("points"), signed=True)
        if points is None:
            unknowns.add(f"benefit of {line['id']}")
        gain = _plus(gain, points)
    for unit, amount in native.items():
        rate = terms["rates"].get(unit)
        if rate is None and amount != 0:
            unknowns.add(f"price per {unit}")
            gain = None
        elif amount is None:
            gain = None
        elif gain is not None and amount:
            gain -= amount * rate
    return gain


def _consequences(event, base, extra, elapsed, terms, unknowns):
    hours = _plus(elapsed, _number(event.get("extra_hours", 0)))
    if hours is None and (terms["objective"] == "min_elapsed" or "deadline_hours" in terms
                          or terms.get("delay_rate")):
        unknowns.add("elapsed time")
    native = _native(base["quantities"] + extra["quantities"], unknowns)
    gain = _gain(base["benefits"] + extra["benefits"], native, terms, unknowns)
    delay = None
    if "delay_rate" in terms:
        price = terms["delay_rate"]
        if price is None:
            unknowns.add("delay price")
        elif price == 0:
            delay = 0
        elif hours is not None:
            delay = hours * price
        gain = None if gain is None or delay is None else gain - delay
    return dict(extra, event=event.get("event"), probability=_number(event.get("probability")),
                hours=hours, native=native, delay_points=delay, gain=gain)


def _summary(outcomes, field):
    possible = [row for row in outcomes if row["probability"] != 0]
    values = [row[field] for row in possible]
    if None in values:
        return None, None
    bounds = [min(values), max(values)]
    if bounds[0] == bounds[1]:
        return bounds[0], bounds
    if any(row["probability"] is None for row in possible):
        return None, bounds
    return sum(row[field] * row["probability"] for row in possible), bounds


def _option(option, terms):
    _same_decision(option, terms)
    unknowns = set()
    blocked = _holds(option, terms["available"], unknowns)
    elapsed = _elapsed(option, unknowns)
    registry = {"quantities": {}, "benefits": {}}
    base = _increments(option, registry, {})
    outcomes = []
    for event in _distribution(option, unknowns):
        _same_decision(event, terms)
        extra = _increments(event, registry, base)
        gaps = unknowns if event.get("probability") != 0 else set()
        outcomes.append(_consequences(event, base, extra, elapsed, terms, gaps))
    if terms["objective"] != "max_gain" and "delay_rate" not in terms and not any(registry.values()):
        for outcome in outcomes:
            outcome["gain"] = None
    hours, time_range = _summary(outcomes, "hours")
    if "deadline_hours" in terms:
        deadline = terms["deadline_hours"]
        if deadline is None:
            unknowns.add("deadline")
        if deadline is None or time_range is None or time_range[1] > deadline:
            blocked.append("Cannot guarantee the deadline")
    gain, gain_range = _summary(outcomes, "gain")
    result = dict(base, id=option["id"], blocked=blocked, unknowns=sorted(unknowns), outcomes=outcomes,
                  expected_hours=hours, range_hours=time_range, expected_gain=gain, range_gain=gain_range)
    if "assumptions" in option:
        result["assumptions"] = _text(option["assumptions"])
    return result


def _choose(results, terms):
    eligible = [row for row in results if not row["blocked"]]
    if not eligible:
        return [], "All alternatives are blocked."
    if terms["objective"] == "qualitative":
        return [], "The owner requested a qualitative comparison."
    field = "hours" if terms["objective"] == "min_elapsed" else "gain"
    best = min if field == "hours" else max
    estimates = {row["id"]: row[f"expected_{field}"] for row in eligible}
    if terms["risk"] == "mean" and None not in estimates.values():
        target = best(estimates.values())
        return sorted(key for key, value in estimates.items() if value == target), "Best owner-approved mean."

    bounds = {row["id"]: row[f"range_{field}"] for row in eligible}
    if None in bounds.values():
        return [], "Estimates are incomplete."
    optimistic = {key: best(pair) for key, pair in bounds.items()}
    target = best(optimistic.values())
    leaders = sorted(key for key, value in optimistic.items() if value == target)
    if all(bounds[key] == [target, target] for key in leaders):
        return leaders, "Best certain outcome."
    if len(leaders) == 1 and len(eligible) > 1:
        worst = max if field == "hours" else min
        limit = worst(bounds[leaders[0]])
        other = best(value for key, value in optimistic.items() if key != leaders[0])
        ahead = limit < other if field == "hours" else limit > other
        if ahead:
            return leaders, "Better across the full range of possible outcomes."
    return [], "Overlapping outcomes need a forecast or a risk preference."
