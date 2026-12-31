"""Verify exact changed-premise qualifications for authored records and queued work.

The tests use local store and browser writers, sealed record-open receipts, and
an independently specified sensor experiment. Model reasoning is evaluated separately.
"""

import json

import pytest

from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
from opal.knowledge.authoritative_changes import effective_version
from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.browser_investigation import BrowserInvestigation
from opal.knowledge.network_context import read_context_entries
from opal.knowledge.scientific_premises import PremiseState, Reason, premise_state
from tests.components.optimization.browser_basis.test_result_exposure import complete, fixture
from tests.components.optimization.browser_commands.test_authoritative_changes import record, replacement, review, workspace
from tests.components.optimization.browser_commands.test_browser_commands import decision


pytestmark = pytest.mark.gate


def test_exact_citation_and_opening_sets(tmp_path):
    """A numeric-method change follows the full citation diamond and real direct opens while preserving other support."""
    ctx, first, source = fixture(tmp_path)
    ctx.workspace_id = "station"
    write = ctx.store.write_entry
    left = write("hypothesis", "Left interpretation", "owner", [source])
    upper = write("finding", "Upper estimate", "owner", [left])
    lower = write("finding", "Lower estimate", "owner", [left])
    joined = write("finding", "Combined uncertainty", "owner", [upper, lower])
    task = write("background_task", "Compute range", "owner", [joined])
    independent = write("observation", "Independent reading", "owner")
    separate = write("finding", "Separate calculation", "owner", [independent])
    mixed = write("finding", "Mixed evidence", "owner", [source, independent])
    open_source = complete(first, source)
    second = BrowserInvestigation(ctx, "task2", first.scope, list(first.grants.values()), [], "workspace")
    open_intermediary = complete(second, left)
    ctx.store.update_entry_metadata(task, "investigation_status", "pending")
    write(
        "relationship",
        "Additional independent evidence",
        "owner",
        [independent, left],
        metadata=dict(predicate="supports", source_id=independent, target_id=left),
    )
    assert not premise_state(ctx.store).affected

    ctx.store.update_entry_metadata(source, "method", {"offset": 2})
    state = premise_state(ctx.store)
    expected = {left, upper, lower, joined, task, open_source, mixed}
    assert set(state.affected) == expected
    assert len(state.affected[joined]) == 1
    assert not set(state.affected) & {independent, separate, open_intermediary, source}
    assert ctx.store.get_entry(mixed).derived_from == [source, independent]
    assert read_context_entries(ctx.store, "owner", [joined])["entries"][0]["basis_changed"]

    ctx.store.update_entry_metadata(left, "statement", "Estimate revisited with offset 2")
    state = premise_state(ctx.store)
    assert not state.is_affected(left)
    assert state.is_affected(upper) and state.is_affected(open_intermediary)


@pytest.mark.parametrize("relation", ["refines", "challenges"])
@pytest.mark.parametrize("scope", ["private", "workspace"])
def test_authored_qualification_respects_viewer_and_corrector(tmp_path, relation, scope):
    """The correcting author's relationship qualifies the target and its descendant only for permitted viewers."""
    ctx = workspace(tmp_path)
    independent = ctx.store.write_entry("observation", "Second sensor", "author")
    target = ctx.store.write_entry("finding", "First interpretation", "author", [independent])
    child = ctx.store.write_entry("finding", "Combined record", "author", [target])
    cmd = dict(
        action="contribute",
        request_id="correction",
        target_id=target,
        record_token=record(ctx, target)["record_token"],
        text="Check the reference",
        reason="Verify calibration",
        scope=scope,
        relation=relation,
        evidence=[dict(id=independent, record_token=record(ctx, independent)["record_token"])],
    )
    assert apply_browser_command(ctx, "member", cmd)[0] == 200
    state = premise_state(ctx.store)
    assert set(state.affected) == {target, child}
    assert state.qualification(child, "member")["reasons"][0]["kind"] == relation
    assert bool(record(ctx, child, "author").get("basis_changed")) is (scope == "workspace")


def test_replacement_review_and_replay(tmp_path):
    """Retiring a system finding exempts the correcting record and leaves a later reviewed dependent scientifically qualified."""
    ctx = workspace(tmp_path)
    target = ctx.store.write_entry("finding", "Calibration is stable", "author")
    child = ctx.store.write_entry(
        "finding",
        "Estimated range",
        "system",
        [target],
        metadata=dict(system_generated=True, derived_from_user="author", pending_review=True),
    )
    cmd = replacement(ctx, target)
    assert apply_browser_command(ctx, "author", cmd)[0] == 200
    assert apply_browser_command(ctx, "reviewer", review(ctx, child))[0] == 200
    assert apply_browser_command(ctx, "author", cmd)[0] == 200
    ctx.store._index.path.unlink()
    reopened = workspace(tmp_path)
    assert set(premise_state(reopened.store).affected) == {target, child}
    assert record(reopened, child, "reviewer")["basis_changed"]
    assert reopened.store.current_finding_review(child)["actor"] == "reviewer"


def test_authored_decision_reversal(tmp_path):
    """An author's reversal qualifies only work performed under the earlier decision."""
    ctx = workspace(tmp_path)
    _, ack = apply_browser_command(ctx, "author", decision())
    old = ctx.store.write_entry("finding", "Earlier choice", "author", [ack["record_id"]])
    change = decision(
        "reverse",
        action="decision.revise",
        target_id=ack["record_id"],
        record_token=ack["record_token"],
        text="Use the second sensor.",
    )
    assert apply_browser_command(ctx, "author", change)[0] == 200
    ctx.store.write_entry("finding", "After reversal", "author", [ack["record_id"]])
    assert set(premise_state(ctx.store).affected) == {old}


def test_cycle_and_bounded_reasons():
    """A cyclic citation path terminates with one visit per node and retains the full private root cause."""
    state = PremiseState(None)
    a, b, c = ((key, "v1") for key in ("a", "b", "c"))
    state.current = dict(a=a, b=b, c=c)
    state.cited = {a: {b, c}, b: {a, c}, c: {a, b}}
    reason = Reason("revised", "sensor", "v0", 5)
    state.propagate(reason, [a], direct=set(), exclude=())
    assert dict(state.affected) == {"a": {reason}, "b": {reason}, "c": {reason}}


def test_same_effective_wording_after_revisit(tmp_path):
    """Restoring an earlier scientific statement creates a new visit without reviving that visit's qualifications."""
    ctx = workspace(tmp_path)
    s = ctx.store
    key = s.write_entry("hypothesis", "Sensor method", "author", metadata={"statement": "First offset"})
    early = s.write_entry("finding", "Earlier value", "author", [key])
    s.update_entry_metadata(key, "statement", "Second offset")
    middle = s.write_entry("finding", "Intermediate value", "author", [key])
    s.update_entry_metadata(key, "statement", "First offset")
    late = s.write_entry("finding", "Fresh value", "author", [key])
    state = premise_state(s)
    assert set(state.affected) == {early, middle} and not state.is_affected(late)


def test_running_investigator_rechecks_actual_qualified_sources(tmp_path):
    """A changed source replaces an investigator's next tool dispatch with a notice naming the affected record but not
    an unaffected one. The dispatch after that runs, and a later run is told to reconsider the same record."""
    from opal.agentic_analysis.premise_checkpoint import PremiseCheckpoint

    ctx = workspace(tmp_path)
    source = ctx.store.write_entry("hypothesis", "Initial temperature", "author")
    result = ctx.store.write_entry("finding", "Absolute temperature", "author", [source])
    separate = ctx.store.write_entry("finding", "Chamber pressure", "author")
    scope = TaskScope("Compare the readings", "author", "", [result, separate], "light", "explicit")
    checkpoint = PremiseCheckpoint(ctx.store, "author", "network")
    assert checkpoint.begin(scope, {}) == ""
    ran = []
    investigator = BackgroundInvestigator(
        tool_executors={"measure": lambda **_: ran.append("measure") or "{}"},
        tool_definitions=[dict(type="function", function=dict(name="measure"))],
        knowledge_store=ctx.store,
    )
    _, _, dispatch = investigator._investigation_input(scope, "author")
    dispatch("measure", {})

    ctx.store.update_entry_metadata(source, "statement", "Temperature after calibration")
    assert json.loads(checkpoint.refresh())["current_sources"] == [result] and checkpoint.refresh() == ""
    notice = json.loads(dispatch("measure", {}))
    assert notice.get("status") == "premise_changed" and ran == ["measure"]
    assert result in notice["current_sources"] and separate not in notice["current_sources"]
    dispatch("measure", {})
    assert ran == ["measure", "measure"]
    warning = PremiseCheckpoint(ctx.store, "author", "network").begin(scope, {})
    assert "Reconsider" in warning and result in warning and separate not in warning


def test_qualification_reason_budget_preserves_private_audit(tmp_path):
    """Repeated changes retain each exact source and superseded version in the audit, while the author's display returns
    four of them. Whatever a member is told, it never names the private source or its version."""
    ctx = workspace(tmp_path)
    sources = [ctx.store.write_entry("hypothesis", "0", "author", share_scope="private")]
    sources += [ctx.store.write_entry("hypothesis", str(n), "author") for n in range(1, 7)]
    versions = [effective_version(ctx.store.get_entry(source)) for source in sources]
    superseded = set(zip(sources, versions))
    out = ctx.store.write_entry("finding", "Instrument comparison", "author", sources, share_scope="private")
    for source in sources:
        ctx.store.update_entry_metadata(source, "statement", "A corrected value")
    state = premise_state(ctx.store)
    assert {(cause.source, cause.version) for cause in state.affected[out]} == superseded
    view = state.qualification(out, "author")
    shown = {(reason["source_id"], reason["version"]) for reason in view["reasons"]}
    assert view["basis_changed"] and len(view["reasons"]) == len(shown) == 4 and shown <= superseded
    member_view = json.dumps(state.qualification(out, "member"))
    assert sources[0] not in member_view and versions[0] not in member_view
