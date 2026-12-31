"""Test contract: Mycelium compares eligible alternatives on the owner's terms.

How: vary one assumption at a time against independently fixed hours, costs,
outcome ranges and choices, including unresolved comparisons.
Out of scope: authenticating the owner, collecting estimates and executing work.
"""

import json

import pytest

from opal.knowledge.planning_costs import compare

pytestmark = pytest.mark.gate


def _decision(*options, objective="min_elapsed", **terms):
    return dict(
        owner="mira", success="A reviewer accepts the comparison.",
        horizon="2027-01-02T12:00:00+00:00", options=list(options),
        objective=objective, **terms,
    )


def _timed(key, hours, **inputs):
    return dict(id=key, blocked=[], intervals=[dict(id=key, hours=hours)], **inputs)


def _reply(window):
    return _timed("wait", window, outcomes=[
        dict(event="accepted reply", probability=0.6),
        dict(event="fallback needed", probability=0.4, extra_hours=4),
    ])


@pytest.mark.parametrize("window, hours, preferred", [
    (1, 2.6, ["wait"]), (2.4, 4, ["direct", "wait"]), (3, 4.6, ["direct"]),
])
def test_response_window_reverses_the_mean_preference(window, hours, preferred):
    """A 40% chance of four extra hours adds 1.6 to the wait.
    The alternatives change order at a window of 2.4 hours against four directly.
    """
    decision = _decision(_reply(window), _timed("direct", 4), risk="mean")

    result = compare(decision)

    assert [row["expected_hours"] for row in result["options"]] == [hours, 4]
    assert result["preferred"] == preferred


@pytest.mark.parametrize("probability, gain, preferred", [
    (0.75, 0.5, ["prepare"]), (0.5, 0, ["prepare", "wait"]),
    (0.25, -0.5, ["wait"]), (None, None, []),
])
def test_preparation_pays_only_on_timely_arrival(probability, gain, preferred):
    """One point now saves two on timely arrival, breaking even at 50%.
    An unknown arrival chance supports the same range without an expected gain.
    """
    late = None if probability is None else 1 - probability
    prep = dict(
        id="prepare", blocked=[], quantities=[dict(id="read", unit="review hour", amount=1)],
        outcomes=[
            dict(event="on time", probability=probability, benefits=[dict(id="saved", points=2)]),
            dict(event="late", probability=late),
        ],
    )
    decision = _decision(prep, dict(id="wait", blocked=[]), objective="max_gain",
                         risk="mean", rates={"review hour": 1})

    result = compare(decision)

    assert result["options"][0]["range_gain"] == [-1, 1]
    assert [row["expected_gain"] for row in result["options"]] == [gain, 0]
    assert result["preferred"] == preferred


@pytest.mark.parametrize("shorter", [1, 2])
def test_parallel_inputs_share_one_bill_and_one_credit(shorter):
    """After three parallel hours the review takes another half hour.
    Two references to the same $2 bill at three points per dollar and the same
    ten-point result leave four points even when the shorter input takes longer.
    """
    bill = dict(id="usage", unit="USD", amount=2, detail={"input_tokens": 300})
    credit = dict(id="report", points=10)
    left = dict(id="left", hours=shorter)
    option = dict(
        id="joint", blocked=[], quantities=[bill, bill], benefits=[credit, credit],
        intervals=[
            dict(id="review", hours=0.5, after=["left", "right", "left"]),
            left, left, dict(id="right", hours=3),
        ],
        outcomes=[dict(event="shared", probability=1, benefits=[credit], quantities=[bill])],
    )
    decision = _decision(option, objective="max_gain", rates={"USD": 3})
    before = json.dumps(decision)

    result = compare(decision)
    row = result["options"][0]

    assert row["expected_hours"] == 3.5
    assert row["expected_gain"] == 4
    assert row["outcomes"][0]["native"] == {"USD": 2}
    assert row["quantities"] == [bill] and row["benefits"] == [credit]
    assert row["outcomes"][0]["quantities"] == row["outcomes"][0]["benefits"] == []
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert json.dumps(decision) == before


def test_fallback_charges_only_its_own_increment():
    """A one-point attempt always costs one.
    One failure in four adds two points of rework and a point of delay on that path.
    """
    attempt = dict(id="attempt", unit="credit", amount=1)
    fallback = dict(id="retry", unit="credit", amount=2)
    option = _timed("try", 0, quantities=[attempt], outcomes=[
        dict(event="done", probability=0.75),
        dict(event="retry", probability=0.25, quantities=[attempt, fallback], extra_hours=2),
    ])
    decision = _decision(option, objective="max_gain", rates={"credit": 1}, delay_rate=0.5)

    row = compare(decision)["options"][0]

    assert row["range_gain"] == [-4, -1]
    assert row["expected_gain"] == -1.75
    assert row["expected_hours"] == 0.5


def test_incidental_benefits_cannot_change_the_elapsed_time_objective():
    """Only a timely reply earns five points, giving three on average.
    The four-hour direct choice still beats the 4.6-hour wait on the requested measure.
    """
    waiting = _reply(3)
    waiting["outcomes"][0]["benefits"] = [dict(id="early", points=5)]
    decision = _decision(waiting, _timed("direct", 4), risk="mean")

    result = compare(decision)

    assert result["options"][0]["expected_gain"] == 3
    assert result["preferred"] == ["direct"]


def test_risk_policy_does_not_relax_a_strict_deadline():
    """The 2.6-hour average includes one finish past the four-hour deadline.
    The faster mean needs an owner preference and the direct path meets the limit exactly.
    """
    decision = _decision(_reply(1), _timed("direct", 4))

    unresolved = compare(decision)
    mean = compare(dict(decision, risk="mean"))
    strict = compare(dict(decision, risk="mean", deadline_hours=4))
    dominant = compare(_decision(_reply(1), _timed("direct", 6)))

    assert unresolved["options"][0]["range_hours"] == [1, 5]
    assert unresolved["preferred"] == []
    assert mean["preferred"] == ["wait"]
    assert strict["options"][0]["blocked"] and strict["preferred"] == ["direct"]
    assert dominant["preferred"] == ["wait"]


def test_unknown_finish_matters_only_on_possible_paths():
    """An unknown fallback duration prevents guaranteeing the one-hour deadline.
    A fallback with explicitly zero probability cannot extend the one-hour path.
    """
    attempt = _timed("try", 1, outcomes=[
        dict(event="done"), dict(event="retry", extra_hours=None),
    ])
    decision = _decision(attempt, deadline_hours=1)

    uncertain = compare(decision)["options"][0]
    attempt["outcomes"][0]["probability"] = 1
    attempt["outcomes"][1]["probability"] = 0
    certain = compare(decision)["options"][0]

    assert uncertain["blocked"] and uncertain["expected_hours"] is None
    assert certain["range_hours"] == [1, 1] and certain["expected_hours"] == 1
    assert not certain["blocked"] and not certain["unknowns"]


def test_hard_holds_outweigh_benefits_and_unsupported_costs():
    """Only an immediate permitted choice fits zero hours and one available sample.
    Neither a large gain nor an absent approval, resource or timing forecast waives a hold.
    """
    prize = [dict(id="prize", points=10**30)]
    options = [
        dict(_timed("forbidden", 0), blocked=["permission missing"], benefits=prize),
        dict(_timed("withdrawn", 0), blocked=["approval revoked"], benefits=prize),
        _timed("scarce", 0, requires={"sample": 2}, benefits=prize),
        _timed("unknown", 0, requires={"staff": 1}, benefits=prize),
        _timed("late", 1, benefits=prize),
        _timed("unestimated", None, benefits=prize),
        _timed("ready", 0, requires={"sample": 1}),
    ]
    decision = _decision(*options, objective="max_gain", deadline_hours=0, available={"sample": 1})

    result = compare(decision)
    closed = compare(dict(decision, available={"sample": 0}))

    assert all(row["blocked"] for row in result["options"][:-1])
    assert result["preferred"] == ["ready"]
    assert closed["preferred"] == []


def test_costs_keep_decimal_precision_through_large_cancellations():
    """An equal bill and credit of ten to the thirtieth cancel exactly.
    The two small credits still tie the single three-tenths credit.
    """
    large = 10**30
    decision = _decision(
        dict(id="parts", blocked=[], quantities=[dict(id="bill", unit="credit", amount=large)],
             benefits=[dict(id="offset", points=large), dict(id="a", points=0.1), dict(id="b", points=0.2)]),
        dict(id="whole", blocked=[], benefits=[dict(id="c", points=0.3)]),
        objective="max_gain", rates={"credit": 1},
    )

    result = compare(decision)

    assert [row["expected_gain"] for row in result["options"]] == [0.3, 0.3]
    assert result["preferred"] == ["parts", "whole"]


def test_delay_price_changes_gain_without_becoming_a_deadline():
    """Six points delivered in three hours beat three delivered in one.
    At two points per elapsed hour the gains become zero and one, with both paths open.
    """
    decision = _decision(
        _timed("large", 3, benefits=[dict(id="complete", points=6)]),
        _timed("small", 1, benefits=[dict(id="partial", points=3)]),
        objective="max_gain",
    )

    unpriced = compare(decision)
    priced = compare(dict(decision, delay_rate=2))

    assert unpriced["preferred"] == ["large"]
    assert [row["expected_gain"] for row in priced["options"]] == [0, 1]
    assert not any(row["blocked"] for row in priced["options"])
    assert priced["preferred"] == ["small"]


def test_declared_but_unknown_limit_or_price_is_not_an_omission():
    """A declared deadline with no limit leaves feasibility unconfirmed.
    An unpriced hour of delay leaves the gain unknown without imposing a hold.
    """
    decision = _decision(_timed("work", 1), objective="max_gain")

    strict = compare(dict(decision, deadline_hours=None))
    soft = compare(dict(decision, delay_rate=None))

    assert strict["options"][0]["blocked"] and strict["preferred"] == []
    assert not soft["options"][0]["blocked"] and soft["preferred"] == []
    assert soft["options"][0]["expected_gain"] is None and soft["options"][0]["unknowns"]


@pytest.mark.parametrize("amount, rates", [(None, {"hour": 5}), (1, {})])
def test_missing_quantity_or_exchange_rate_leaves_the_choice_open(amount, rates):
    """An unestimated hour count or absent price prevents ranking against a free wait.
    The native observation and the owner's qualitative caveat survive either gap.
    """
    option = dict(
        id="ask", blocked=[], assumptions="A reviewer might respond earlier.",
        quantities=[dict(id="time", unit="hour", amount=amount)],
        benefits=[dict(id="reply", points=10)],
    )
    decision = _decision(option, dict(id="wait", blocked=[]), objective="max_gain", rates=rates)

    result = compare(decision)
    row = result["options"][0]

    assert row["outcomes"][0]["native"] == {"hour": amount}
    assert row["expected_gain"] is None and row["unknowns"]
    assert row["assumptions"] == option["assumptions"]
    assert result["preferred"] == []


def test_qualitative_alternatives_need_no_probability_or_numeric_score():
    """An unpriced conditional route remains visible beside a timed route.
    Missing estimates and an undeclared objective priority cannot imply a numeric winner.
    """
    route = dict(id="new review", blocked=[], assumptions="The expert may be available.",
                 outcomes=[dict(event="reply"), dict(event="silence")])
    decision = _decision(route, _timed("direct", 2), objective="qualitative")

    result = compare(decision)

    assert result["options"][0]["assumptions"] == route["assumptions"]
    assert result["options"][0]["expected_hours"] is None
    assert result["options"][0]["expected_gain"] is None
    assert result["preferred"] == [] and result["reason"]


@pytest.mark.parametrize("invalid", [
    dict(success="A different endpoint."),
    dict(intervals=[dict(id="store", hours=2, after=["missing"])]),
    dict(intervals=[dict(id="store", hours=2, after=["store"])]),
    dict(benefits=[dict(id="report", points=1), dict(id="report", points=2)]),
    dict(quantities=[dict(id="bill", unit="USD", amount=True)]),
    dict(intervals=[dict(id="start", hours=float("nan"))]),
    dict(outcomes=[dict(event="incomplete", probability=0.8)]),
    dict(outcomes=[dict(event="excess", probability=1.2), dict(event="negative", probability=-0.2)]),
    dict(outcomes=[
        dict(event="first", probability=0.5, benefits=[dict(id="same", points=2)]),
        dict(event="second", probability=0.5, benefits=[dict(id="same", points=3)]),
    ]),
    dict(outcomes=[dict(event="grant", probability=1, success="Different outcome.")]),
    dict(benefits=[dict(id="same", points=True), dict(id="same", points=1)]),
])
def test_invalid_comparison_inputs_are_rejected(invalid):
    """Changing the shared endpoint, breaking dependencies, reusing conflicting IDs,
    supplying non-numbers or giving an invalid distribution must fail before ranking.
    """
    decision = _decision(dict(_timed("candidate", 1), **invalid))

    with pytest.raises(ValueError):
        compare(decision)
