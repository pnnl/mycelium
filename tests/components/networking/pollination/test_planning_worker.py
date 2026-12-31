"""Test contract: the Mycelium worker fences publication and resumes only authorized context.

How: drive real stores with a controlled worker clock, interrupted claims and deterministic answers.
Out of scope: whether a live model requests the right records or selects the best thread.
"""

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from opal.background_worker import BackgroundWorker
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking import planning_runtime, pollinate
from opal.networking.inbox import InboxItem
from opal.networking.planning_context import Claim, Deferred, LostClaim, defer_if_requested, supplement
from opal.networking.signal_stage import current_items


pytestmark = pytest.mark.gate


class _Workspace:
    def __init__(self, path):
        self.root = path
        self.workspace_id = "records"
        self.time = datetime(2026, 2, 1, tzinfo=timezone.utc)
        self.store = KnowledgeStore(str(path / "knowledge_store.jsonl"))
        self.config = SimpleNamespace(raw={"planning": {"mode": "observe"}}, project_description="Records",
                                      project_objectives=[], germinate={"enabled": False},
                                      mycelium_model={"enabled": False}, pollinate={"enabled": True})

    def get(self, name):
        return self

    def reload_project_config(self, name):
        return self.config

    def worker(self):
        return BackgroundWorker(self, build_investigator=None, clock=lambda: self.time,
                                config={"stale_threshold_s": 30})

    def drain(self):
        return self.worker().run_pollination_once(self.workspace_id)

    def queue(self, text, **kwargs):
        key = self.store.write_entry("observation", text, "pat", **kwargs)
        pollinate.run_pollinate_impl(self.store, self.root, "test")
        return key


@pytest.fixture
def ctx(tmp_path):
    return _Workspace(tmp_path)


def _quiet(key):
    return dict(inputs=[dict(entry_id=key, reason="No change.")], changes=[])


@pytest.mark.parametrize("late", ["failure", "same_answer", "different_answer"])
def test_stale_worker_cannot_replace_a_newer_response(ctx, monkeypatch, late):
    """Pause synthesis for longer than the 30-second lease. Only the second worker may publish or finish: whether
    the first then fails, repeats that answer or returns a new thread, the finished task stays as it was and no
    thread appears."""
    key = ctx.queue("A new reading.")
    replacement = dict(new_thread_key="reading", objective_ids=[], synthesis="Late synthesis.",
                       update_summary="Late update.", material_evidence_ids=[key], change_type="new_connection")
    nested = []
    finished = []

    def answer(prompt, **kwargs):
        if not nested:
            nested.append("blocked")
            ctx.time += timedelta(seconds=31)
            nested.append(ctx.drain())
            finished.append(ctx.store.get_entry(nested[-1]["task_entry_id"]).to_dict())
            ctx.time += timedelta(seconds=1)
            if late == "failure":
                raise ValueError("Previous answer")
            if late == "different_answer":
                return dict(inputs=[], changes=[replacement])
        return _quiet(key)

    monkeypatch.setattr(pollinate, "complete_structured", answer)
    first = ctx.drain()
    task = ctx.store.get_entry(first["task_entry_id"])

    assert first["status"] == "claim_lost" and nested[-1]["status"] == "completed"
    assert finished == [task.to_dict()] and ctx.store.read_entries(entry_type="thread") == []
    assert task.metadata["planning_claim"] == 2 and task.metadata["pollination_status"] == "completed"
    assert not pollinate.pollinate_circuit_status(ctx.root)["open"]
    assert ctx.drain()["status"] == "no_pending_task"


def test_unavailable_lookup_keeps_the_batch_pending_and_allows_other_work(ctx, monkeypatch):
    """A private lookup discloses nothing. Other evidence proceeds before a fresh context budget allows retry."""
    secret = ctx.store.write_entry("finding", "Hidden source.", "pat", share_scope="private")
    first = ctx.queue("Comparison needed.")
    requests = []

    def answer(prompt, **kwargs):
        requests.append(prompt)
        if len(requests) == 1:
            return dict(defer=dict(target=first, reason="Need the reference", source=secret))
        return _quiet(first if first in prompt else second)

    monkeypatch.setattr(pollinate, "complete_structured", answer)
    waiting = ctx.drain()
    assert waiting["status"] == "deferred"
    assert ctx.drain()["status"] == "no_pending_task"
    second = ctx.queue("Other work.")
    independent = ctx.drain()
    ctx.config.raw["planning"]["context_epoch"] = 1
    resumed = ctx.drain()

    assert independent["status"] == resumed["status"] == "completed"
    assert waiting["task_entry_id"] == resumed["task_entry_id"] != independent["task_entry_id"]
    assert len(requests) == 3 and first not in requests[1]
    assert all("Hidden source." not in prompt and secret not in prompt for prompt in requests)


@pytest.mark.parametrize("stage", ["pollinate", "germinate", "signal"])
def test_context_is_bound_to_scope_and_attempt(ctx, stage):
    """For each model stage a deferred source is retrieved once in scope. Revocation fences the pending write."""
    source = ctx.store.write_entry("finding", "Reference text.", "pat")

    def claim():
        return Claim(ctx, stage, "target", lambda: ctx.time, seconds=30, enabled=lambda: True)

    initial = claim()
    assert initial.acquire()
    with pytest.raises(Deferred) as request:
        defer_if_requested(dict(defer=dict(target="task", reason="Check basis", source=source)))
    initial.finish(deferred=request.value)
    resumed = claim()
    assert resumed.acquire()
    with resumed.context():
        assert supplement()["text"] == "Reference text."
    assert not supplement()
    ctx.store.update_entry_metadata(source, "revoked", True)
    with pytest.raises(LostClaim):
        resumed.finish()


def test_attempts_are_bounded_across_worker_restarts(ctx, monkeypatch):
    """Five passes after a failing response use three attempts total, then hold until the budget epoch changes."""
    ctx.queue("Evidence")
    calls = []

    def fail(prompt, **kwargs):
        calls.append(prompt)
        raise ValueError("Unusable answer")

    monkeypatch.setattr(pollinate, "complete_structured", fail)
    results = [ctx.drain()["status"] for _ in range(5)]

    assert len(calls) == 3 and results == ["failed"] * 3 + ["no_pending_task"] * 2
    assert ctx.store.read_work_queue("pollination", ("planning_retry",))


def test_removing_configuration_after_activation_cannot_restart_legacy_routing(ctx):
    """An activated workspace with its switch removed preserves pending intake and never falls back to legacy."""
    assert ctx.drain()["status"] == "no_pending_task"
    ctx.config.raw.clear()
    ctx.queue("Pending input")
    before = ctx.store.store_path.read_bytes()

    assert ctx.drain()["status"] == "paused"
    assert ctx.store.store_path.read_bytes() == before


@pytest.mark.parametrize("revised", [False, True])
def test_inherited_holds_release_without_overriding_independent_review(ctx, monkeypatch, revised):
    """Only unchanged evidence releases an inherited hold. A separate review stays put in either case."""
    source = ctx.queue("Under review.", metadata={"pending_review": True})
    changes = [dict(new_thread_key=name, objective_ids=[], synthesis=name, update_summary=name,
                    material_evidence_ids=[source], change_type="new_connection") for name in ("left", "right")]
    monkeypatch.setattr(pollinate, "complete_structured", lambda *args, **kwargs: dict(inputs=[], changes=changes))
    assert ctx.drain()["status"] == "completed"
    automatic, manual = [item.entry_id for item in ctx.store.read_entries(entry_type="thread")]
    ctx.store.update_entry_metadata(manual, "review_reason", "Check separately")
    if revised:
        ctx.store.update_entry_metadata(source, "effective_text", "Revised observation")
    ctx.store.update_entry_metadata(source, "pending_review", False)

    planning_runtime.release_inherited_reviews(ctx.store)

    assert ctx.store.get_entry(automatic).metadata["pending_review"] is revised
    assert ctx.store.get_entry(manual).metadata["pending_review"] is True


def test_supersession_affects_only_the_identified_guidance(ctx):
    """A later correction of the first version must leave a second independent recommendation intact."""
    items = []
    for version in ("first", "other", "correction"):
        corrects = version == "correction"
        state = dict(thread_id="topic", version=version)
        meta = dict(thread_state=state, thread_id="topic", material_version=version,
                    change_type="refinement" if corrects else "support",
                    supersedes=["first"] if corrects else [])
        key = ctx.store.write_entry("thread", version, "system", metadata=meta)
        if not corrects:
            items.append(InboxItem.create(workspace_id="records", recipient_user_id="pat", thread_id="topic",
                         source_entry_id=key, material_version=version, message=version, reason="Relevant",
                         target_advanced="decision", evidence_entry_ids=(key,), utility=1))

    current = list(current_items(ctx.store, None, "pat", items))

    assert current == [items[1]]



def test_ready_work_does_not_inherit_a_neighbours_review_hold(ctx, monkeypatch):
    """A ready record completes now. A pending neighbour keeps its own backlog identity and review state.
    Each synthesis reads the wording of its own record and nothing of the other's."""
    pending = ctx.store.write_entry("observation", "Needs a review.", "pat", metadata={"pending_review": True})
    ready = ctx.queue("Independent change.")
    prompts = []

    def answer(prompt, **kwargs):
        prompts.append(prompt)
        return _quiet(ready if ready in prompt else pending)

    monkeypatch.setattr(pollinate, "complete_structured", answer)
    first = ctx.drain()
    backlog = pollinate.run_pollinate_impl(ctx.store, ctx.root, "backlog-continuation")
    second = ctx.drain()

    assert first["status"] == second["status"] == "completed"
    assert backlog["candidates"] == 1
    assert json.loads(ctx.store.get_entry(backlog["task_entry_id"]).content)["candidate_entry_ids"] == [pending]
    assert ready in prompts[0] and "Independent change." in prompts[0]
    assert pending not in prompts[0] and "Needs a review." not in prompts[0]
    assert pending in prompts[1] and "Needs a review." in prompts[1]
    assert ready not in prompts[1] and "Independent change." not in prompts[1]
    assert ctx.store.get_entry(pending).metadata["pending_review"]


def test_model_deferral_does_not_accept_partial_output():
    """An answer cannot defer a decision and simultaneously commit changes from that same envelope."""
    with pytest.raises(ValueError, match="deferral"):
        defer_if_requested(dict(changes=[], defer=dict(target="thread", reason="Check", source="missing")))


def test_model_revisits_a_released_version_once_and_preserves_other_consumers(ctx, monkeypatch):
    """A parent review release revisits one unchanged material version, now shown as reviewed, and leaves an
    unrelated thread alone. Neither quiet replays nor model receipts drain routing."""
    from opal.knowledge import mycelium_model_runtime
    from opal.networking.planning_wake import pending
    from tests.components.knowledge.context_graph_evolution.mycelium_model_support import ScriptedReconciler

    def publish_thread(handle, evidence):
        change = dict(new_thread_key=handle, objective_ids=[], synthesis="Reference needs review.",
                      update_summary="A result was reported.", material_evidence_ids=[evidence],
                      change_type="new_connection")
        monkeypatch.setattr(pollinate, "complete_structured", lambda *args, **kwargs: dict(inputs=[], changes=[change]))
        assert ctx.drain()["status"] == "completed"

    publish_thread("unrelated", ctx.queue("Independent result."))
    source = ctx.queue("Reference result.", metadata={"pending_review": True})
    publish_thread("reading", source)
    _, held = ctx.store.read_entries(entry_type="thread")
    ctx.config.mycelium_model.update(enabled=True, max_threads_per_run=3, max_prompt_bytes=200_000)
    model = ScriptedReconciler()

    def run():
        return mycelium_model_runtime.run_model_batch(ctx.store, ctx.root, ctx.config, "records", complete=model)

    assert run()["status"] == "applied"
    ctx.store.update_entry_metadata(source, "pending_review", False)
    planning_runtime.release_inherited_reviews(ctx.store)
    released = run()
    quiet = run()

    assert released["status"] == "applied" and quiet["status"] == "no_input"
    assert len(model.prompts) == 2
    revisit, _ = json.JSONDecoder().raw_decode(model.prompts[1].split("Context (JSON):\n")[1])
    assert [(change["entry_id"], change["material_version"]) for change in revisit["changed_threads"]] == [
        (held.entry_id, held.metadata["material_version"])]
    assert [(row["entry_id"], row["pending_review"]) for row in revisit["source_records"]] == [(source, False)]
    assert not pending(ctx.store, "model", ctx.time.isoformat())
    assert pending(ctx.store, "signal", ctx.time.isoformat())


def test_reconfigured_worker_cannot_publish_an_answer(ctx, monkeypatch):
    """Changing the workspace mode in place during synthesis fences the earlier worker before preparation."""
    key = ctx.queue("A reference.")

    def change_mode(prompt, **kwargs):
        ctx.config.raw["planning"]["mode"] = "paused"
        return _quiet(key)

    monkeypatch.setattr(pollinate, "complete_structured", change_mode)
    status = ctx.drain()

    assert status["status"] == "claim_lost"
    assert not list((ctx.root / "pollinate-preparations").glob("*.json"))
    assert not ctx.store._index.rows("operation LIKE 'organization:%'")


def test_detailed_deferral_is_preserved_as_one_bounded_request(ctx):
    """A reason longer than 4 KiB fits one 16 KiB supplemental record. Oversize combined fields fail intact."""
    reason = "Compare the two accounts with their exceptions. " * 100
    body = dict(target="account", reason=reason, source="Signed scope")
    claim = Claim(ctx, "germinate", "target", lambda: ctx.time, seconds=30, enabled=lambda: True)
    assert claim.acquire()
    with pytest.raises(Deferred) as request:
        defer_if_requested(dict(defer=body))
    claim.finish(deferred=request.value)
    assert claim._read()["waiting"] == body and not claim.acquire()
    with pytest.raises(ValueError, match="deferral"):
        defer_if_requested(dict(defer=dict(body, reason="界" * 6000)))
