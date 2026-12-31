"""Test contract: recovery preserves scoped holds and the original authority of accepted answers.

How: interrupt the last permitted generation, change access and compare public worker and map readers.
Out of scope: inference quality, user outreach and network transport.
"""

from datetime import timedelta
from types import SimpleNamespace

import pytest

from opal.networking import pollinate, pollinate_publication
from opal.networking.planning_context import Claim, Deferred, supplement
from opal.networking.planning_wake import pending
from opal.networking.signal_stage import _Version, _withheld
from opal.optimization.browser_reader import BrowserReader
from tests.components.networking.pollination.test_planning_worker import _Workspace, _quiet
from tests.components.networking.pollination.test_pollinate_publication import _dispatch, _row, _restart


pytestmark = pytest.mark.gate


def test_last_attempt_publication_does_not_require_new_generation(tmp_path, monkeypatch):
    """Two failed generations and a crash after the third answer leave one recoverable batch and no fourth call."""
    ctx = _Workspace(tmp_path)
    key = ctx.queue("New evidence.")
    calls = []

    def answer(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) <= 2:
            raise ValueError("Invalid generation")
        return _quiet(key)

    monkeypatch.setattr(pollinate, "complete_structured", answer)
    assert [ctx.drain()["status"] for _ in range(2)] == ["failed", "failed"]
    with monkeypatch.context() as fault:
        def interrupt(*args, **kwargs):
            raise RuntimeError("Power loss before commit")
        fault.setattr(pollinate_publication, "_publish", interrupt)
        assert ctx.drain()["status"] == "failed"
    ctx.time += timedelta(minutes=1)
    ctx.store = _restart(ctx.store)

    recovered = ctx.drain()

    assert recovered["status"] == "completed" and recovered["result"]["llm_calls_used"] == 0
    assert len(calls) == 3 and len(pending(ctx.store, "germinate", ctx.time.isoformat())) == 1


def test_private_ancestor_cannot_change_intake_count_or_displace_ready_work(tmp_path):
    """A whole window of findings loses access to its common source. Only a later independent finding can enter."""
    ctx = _Workspace(tmp_path)
    source = ctx.store.write_entry("dataset", "Withdrawn", "kim")
    for index in range(pollinate.MAX_EVIDENCE_ITEMS):
        ctx.store.write_entry("finding", f"Sample {index}", "kim", derived_from=[source])
    ctx.store.update_entry_metadata(source, "revoked", True)
    ready = ctx.store.write_entry("finding", "Independent", "kim")

    result = pollinate.run_pollinate_impl(ctx.store, ctx.root, "probe")

    assert result["candidates"] == 1
    task = ctx.store.get_entry(result["task_entry_id"])
    assert pollinate._task_payload(task)["candidate_entry_ids"] == [ready]


def test_circuit_reset_releases_only_the_named_failure(tmp_path):
    """Two separate browser holds survive a circuit reset except for the exact task explicitly retried."""
    holds = {"item-a": {"task_entry_id": "a"}, "item-b": {"task_entry_id": "b"}}
    pollinate._update_pollinate_state(tmp_path, lambda state: state.update(
        browser_changes_needing_review=holds, circuit=dict(open=True, task_entry_id="a")))

    pollinate.clear_pollinate_circuit(tmp_path, allow_failed_candidate_retry=True)

    assert pollinate.pollinate_circuit_status(tmp_path)["browser_changes_needing_review"] == {"item-b": holds["item-b"]}
    pollinate.clear_pollinate_circuit(tmp_path, review_task_id="b")
    assert "browser_changes_needing_review" not in pollinate.pollinate_circuit_status(tmp_path)


def test_retrieval_preserves_conditions_source_and_limitations(tmp_path):
    """The continuation returns the stated scope and one shared parent, without fabricating independence."""
    ctx = _Workspace(tmp_path)
    parent = ctx.store.write_entry("dataset", "Survey", "lee")
    source = ctx.store.write_entry("finding", "Total", "pat", derived_from=[parent],
                                   metadata={"limits": "Site A only", "condition": "Before Friday"})
    claim = Claim(ctx, "signal", "batch", lambda: ctx.time, seconds=30, enabled=lambda: True)
    assert claim.acquire()
    claim.finish(deferred=Deferred("batch", "Missing context", source))
    assert claim.acquire()
    with claim.context():
        item = supplement()

    assert item["limits"] == "Site A only" and item["condition"] == "Before Friday"
    assert item["author"] == "pat" and item["derived_from"] == [parent]


def test_explicit_absence_of_supersession_differs_from_unknown():
    """A refinement known to replace nothing leaves an earlier recommendation alone. Unknown scope withholds it."""
    item = SimpleNamespace(source_entry_id="old", delivery_id="message")
    old = _Version("old", "support", True, "before")
    known = _Version("new", "refinement", True, "after", ())

    assert not _withheld(item, [old, known])
    assert _withheld(item, [old, _Version("new", "refinement", True, "after")])


@pytest.mark.parametrize("viewer", ["one", "two"])
def test_review_outside_the_excerpt_qualifies_the_browser_topic(tmp_path, viewer):
    """The shared map shows an inherited review warning fourteen hops back for both coauthors and clears on release."""
    ctx = _Workspace(tmp_path)
    ctx.project_config = SimpleNamespace(users={"two": {}, "one": {}}, project_objectives=[])
    key = root = ctx.store.write_entry("dataset", "Original", "one")
    for index in range(14):
        key = ctx.store.write_entry("finding", f"Record {index}", "two", derived_from=[key])
    _dispatch(ctx.store, [key], dict(inputs=[], changes=[_row(key)]))
    ctx.store.update_entry_metadata(root, "pending_review", True)
    ctx.store = _restart(ctx.store)

    held = BrowserReader(ctx, viewer).overview()["topics"]
    ctx.store.update_entry_metadata(root, "pending_review", False)
    released = BrowserReader(ctx, viewer).overview()["topics"]

    assert held[0]["pending_review"] is True and released[0]["pending_review"] is False



def test_attested_discovery_honors_worker_effort(monkeypatch):
    """A discovery request under an xhigh worker receives xhigh even on the attested completion path."""
    from opal.optimization import impact_live_calls

    captured = []

    def inspect(stage, prompt, *, schema, reasoning_effort):
        captured.append(reasoning_effort)
        raise RuntimeError("Transport boundary")

    monkeypatch.setattr(impact_live_calls, "_complete_pollinate_structured", inspect)
    with pollinate._pollinate_call_budget(1, effort="xhigh"):
        with pytest.raises(RuntimeError, match="Transport boundary"):
            impact_live_calls.ImpactCalls()("Compare", {}, "thread_batch_synthesis")

    assert captured == ["xhigh"]
