"""Exercise the scientific operators in the workspace served by the demo browser.

The launcher passes its already-open workspace context. Demo-authored inputs
leave the historical research records intact. A private manifest records the
first attempt, including failures, and binds generated thread and journal IDs
to the addressed Signal item. Start with run_live_case.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from types import SimpleNamespace

from opal.background_worker import BackgroundWorker
from opal.core_utils import workspace_llm_scope
from opal.knowledge.browser_basis import atomic_write
from opal.knowledge.planning import digest
from opal.networking import planning_runtime, pollinate
from opal.networking.inbox import InboxStore
from opal.networking.planning_context import Claim
from opal.networking.planning_delivery import committed_intent, deliver
from opal.networking.planning_effects import authorized, request_id
from opal.networking.planning_journal import read_decision, reconsider
from opal.networking.pollinate_batch_runtime import dispatch_batch_task
from opal.networking.signal_stage import current_items
from opal.optimization.impact_live_calls import ImpactCalls, RELEASE_MODEL
from opal.optimization.science_demo_source import EVIDENCE_IDS
from opal.optimization.science_workspace import CONTRIBUTOR, OWNER, QUESTION


def _publish_inputs(ctx, objective, case):
    topic = "treatment-by-sampling-time"
    hypothesis = "I expect the published lipid comparison to report separate treatment estimates at each sampling time."
    observation = ("The retained lipid comparison pooled sampling times. It does not establish "
                   "a time-specific treatment effect. The decision to start with pooling still needs review.")
    finding_topic = topic
    ancestor = EVIDENCE_IDS["lipid_comparison"]
    if case == "agreement":
        hypothesis = "I expect the retained lipid comparison to pool the sampling times."
    if case == "unrelated":
        finding_topic = "proteomics-sample-count"
        observation = "The retained proteomics PCA describes 53 samples."
        ancestor = EVIDENCE_IDS["proteomics_pca"]
    operation = f"science-demo:operator-input:{case}"
    common = dict(origin="demo_manifest", objective_ref={"id": objective["id"], "revision": objective["revision"]})
    expectation, = ctx.store.publish(operation, [dict(output_id="expectation", entry_type="hypothesis",
        content="Demo planning expectation. " + hypothesis, share_scope="workspace",
        metadata=dict(common, discovery_topic=topic, title="Demo planning expectation"))], source_user=OWNER)
    finding, = ctx.store.publish(operation, [dict(output_id="finding", entry_type="observation",
        content="Demo release of an observation from the cited study record. " + observation,
        derived_from=[ancestor], share_scope="workspace",
        metadata=dict(common, discovery_topic=finding_topic, title="Study comparison reviewed in the demo"))],
        source_user=CONTRIBUTOR)
    if case == "superseded":
        correction = ctx.store.write_entry("interpretation", "The previous demo release is withdrawn for review.",
                    source_user=CONTRIBUTOR, derived_from=[ancestor], share_scope="workspace")
        ctx.store.flag_stale(finding, "Withdrawn demo release", correction)
    return expectation, finding


def _pollinate(ctx, worker, options, calls, manifest):
    config = ctx.project_config
    candidates = [manifest["expectation"]]
    if not ctx.store.get_entry(manifest["finding"]).stale:
        candidates.append(manifest["finding"])

    def enabled():
        return ctx.store.current_browser_config().raw == config.raw

    claim = Claim(ctx, "pollinate", digest(candidates), worker._now,
                  seconds=worker._stale_threshold, enabled=enabled)
    if not claim.acquire():
        raise ValueError("The demo requires a fresh Pollinate batch.")
    try:
        if claim.recovery_only:
            raise ValueError("The demo exhausted its Pollinate attempts.")
        effort = options.get("effort", {}).get("pollinate", "high")
        with claim.context(), pollinate._pollinate_call_budget(1, effort=effort):
            batch = dispatch_batch_task(
                store=ctx.store, workspace_root=ctx.root, workspace_id=ctx.workspace_id,
                project_description=config.project_description, objectives=list(config.project_objectives),
                candidate_ids=candidates, scan_cursor=None, complete=calls, planning_claim=claim.check)
    except Exception:
        claim.finish(failed=True)
        raise
    claim.finish()
    if not calls.attempts or calls.attempts[0]["result"] != "generated":
        raise ValueError("Pollinate did not generate a fresh response.")
    return batch["organization_entry_id"]


def deliver_review(ctx, journal, step):
    """Deliver only the selected review, checking its authority again at each write and at display."""
    config = ctx.project_config
    store = ctx.store
    workspace = ctx.workspace_id

    def check():
        if step["actor"] != OWNER or step["purpose"] != "review" or not authorized(ctx, config, journal, step):
            raise ValueError("The demo review is no longer authorized.")

    with store.locked():
        check()
        group = read_decision(store, workspace, OWNER, journal)
        payload = dict(step, journal_id=journal, sources=group["sources"], reason=group["reason"], occurrence="initial")
        key = request_id(workspace, step)
        _, delivery = deliver(ctx, config, request_id=key, payload=payload,
                              now=datetime.now(timezone.utc).isoformat(), check=check)
        inbox = InboxStore(ctx.root, ctx.sessions_dir)
        items = list(current_items(store, inbox, OWNER, inbox.prepared_items(OWNER),
                                   workspace_id=workspace, config=config))
        if len(items) != 1 or items[0].delivery_id != delivery or inbox.prepared_items(CONTRIBUTOR):
            raise ValueError("Signal did not route exactly one item to the intended recipient.")
        intent = committed_intent(store, workspace, items[0])
        if not intent or intent["payload"] != payload:
            raise ValueError("The owner delivery does not match the selected review.")
        return delivery


def _plan(ctx, worker, options, calls, manifest):
    result = reconsider(worker, ctx, ctx.project_config, options, result_id=manifest["pollinate"], complete=calls)
    manifest["outcome"] = result["status"]
    if result["status"] not in {"proposed", "waiting", "no_change", "mixed"} or [call["stage"] for call in calls.attempts] != [
        "thread_batch_synthesis", "germinate_decision"
    ]:
        raise ValueError(f"Germinate did not complete a fresh decision ({result['status']}).")
    manifest["journals"] = result["journals"]
    reviews = []
    for journal in result["journals"]:
        group = read_decision(ctx.store, ctx.workspace_id, OWNER, journal)
        if group:
            reviews.extend((journal, step) for step in group["steps"] if step.get("discovery_ref"))
    return reviews


def _generate(ctx, calls, case, manifest):
    from opal.optimization.impact_discovery import discovery_for
    from opal.knowledge.workspace_objectives import decision_objective
    from opal.optimization.impact_replay import demo_review_enabled

    config = ctx.project_config
    options = planning_runtime.settings(config, ctx.store)
    if (not config.germinate["enabled"] or not options or options["mode"] != "active"
            or not demo_review_enabled(ctx.store, ctx.workspace_id, config)):
        raise ValueError("Use a fresh demo workspace with owner review explicitly enabled.")
    decision = ctx.store.get_publication("science-demo:analysis-decision", "decision", source_user=OWNER)
    objective = decision_objective(ctx.store, ctx.workspace_id, OWNER, decision)
    if not objective:
        raise ValueError("The demo decision requires a published objective.")
    planning_runtime.activate(ctx, config)
    registry = SimpleNamespace(reload_project_config=lambda workspace: ctx.store.current_browser_config())
    worker = BackgroundWorker(registry, build_investigator=None)
    question, = ctx.store.publish("science-demo:analysis-question", [
        dict(output_id="question", entry_type="open_question", content=QUESTION, share_scope="workspace",
             metadata=dict(origin="demo_manifest", objectives=[objective["id"]]))], source_user=OWNER)
    expectation, finding = _publish_inputs(ctx, objective, case)
    manifest.update(decision=decision.entry_id, objective=objective["revision"], question=question,
                    expectation=expectation, finding=finding)
    manifest["pollinate"] = _pollinate(ctx, worker, options, calls, manifest)
    batch = ctx.store.get_entry(manifest["pollinate"])
    discoveries = []
    for key in batch.metadata["published_thread_ids"]:
        candidate = discovery_for(ctx.store, ctx.workspace_id, OWNER, key)
        if candidate:
            discoveries.append(candidate)
    if case != "mismatch" and discoveries:
        raise ValueError("A negative control was presented as a discovery.")
    reviews = _plan(ctx, worker, options, calls, manifest)
    if case != "mismatch":
        if reviews:
            raise ValueError("A negative control produced a discovery request.")
        return
    if len(discoveries) != 1:
        raise ValueError("Expected one discovery on the demonstrably mismatched sources.")
    candidate, = discoveries
    if (candidate["operator_mode"] != "live" or candidate["expectation"]["id"] != expectation
            or candidate["finding"]["id"] != finding
            or candidate["generation_sha256"] != calls.attempts[0]["output_sha256"]):
        raise ValueError("The live discovery did not cite the released pair.")
    matches = [(journal, step) for journal, step in reviews if step["actor"] == OWNER
               and step["thread_entry_id"] == candidate["revision"] and step.get("decision_id") == decision.entry_id
               and step.get("operator_mode") == "live" and step["generation_sha256"] == calls.attempts[1]["output_sha256"]]
    if len(matches) != 1:
        raise ValueError("Germinate did not propose an owner review of the linked decision.")
    journal, step = matches[0]
    manifest.update(discovery=candidate["id"], thread_version=candidate["revision"], journal=journal,
                    discovery_token=candidate["record_token"], delivery=deliver_review(ctx, journal, step))


def run_live_case(ctx, path, case="mismatch"):
    """Record one generation attempt in a fresh private ledger and fail the launch on a failed oracle."""
    path = Path(path)
    if case not in {"mismatch", "agreement", "unrelated", "superseded"}:
        raise ValueError("Unknown scientific operator case.")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    calls = ImpactCalls()
    start = time.monotonic()
    manifest = dict(case=case, model=RELEASE_MODEL, workspace=ctx.workspace_id,
                    started_at=datetime.now(timezone.utc).isoformat(), result="started", calls=calls.attempts)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream)
    try:
        with workspace_llm_scope(ctx.workspace_id, ctx.project_config):
            _generate(ctx, calls, case, manifest)
        if any(call["result"] != "generated" for call in calls.attempts):
            raise ValueError("An operator generation failed.")
        manifest["result"] = "passed"
    except Exception as exc:
        manifest.update(result="failed", failure=type(exc).__name__, detail=str(exc)[:400])
        raise
    finally:
        manifest["elapsed_seconds"] = round(time.monotonic() - start, 3)
        atomic_write(path, json.dumps(manifest, indent=2).encode())
    return manifest
