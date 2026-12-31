"""Route optional updates independently of mandatory work.

route claims at most one recipient group per tick. The private manifest fixes
the original audience and records each answer before any inbox effect.
optional_current authenticates an exact proposed item at admission and display.
"""

from copy import deepcopy
import json
from pathlib import Path

from opal.core_utils import llm_usage_context
from opal.distributed.federation_readers import recheck_provider_inputs, shared_cache_allowed, shared_work
from opal.knowledge.planning import PREFIX, canonical, current_sources, digest, planning_time
from opal.knowledge.planning_integrity import recorded_state
from opal.networking import planning_delivery, planning_signal_view as view, pollinate
from opal.networking.planning_context import Claim, Deferred, LostClaim, defer_if_requested
from opal.networking.planning_wake import acknowledge, pending


_PREFIX = PREFIX + "signal:"


def _operation(ctx, wake):
    return _PREFIX + digest([ctx.workspace_id, wake.key])


def _publish(ctx, store, claim, operation, output, body, *, audience=None):
    metadata = dict(origin="planning_signal", workspace_id=ctx.workspace_id, planning_version=1,
                    pollinate_eligible=False, **(audience or {}))
    row = dict(output_id=output, entry_type="relationship", metadata=metadata, content=canonical(body))
    claim.check()
    store.publish(operation, [row], source_user="system", share_scope="private")


def _receipt(ctx, operation, output):
    entry = ctx.store.get_publication(operation, output)
    if not entry:
        return None
    meta = entry.metadata
    if (entry.source_user != "system" or entry.stale or entry.share_scope != "private"
            or entry.entry_type != "relationship" or meta.get("origin") != "planning_signal"
            or meta.get("workspace_id") != ctx.workspace_id or meta.get("planning_version") != 1
            or meta.get("publication_operation") != operation or meta.get("publication_output") != output
            or not operation.startswith(_PREFIX) or not recorded_state(ctx.store, entry)):
        raise ValueError("Invalid private Signal receipt")
    return json.loads(entry.content)


def _identity(ctx, actor, purpose, versions):
    return digest(["signal", ctx.workspace_id, actor, purpose, versions])


def _request_id(ctx, payload, changes):
    versions = {key: changes[key] for key in payload["trigger_ids"]}
    return _identity(ctx, payload["actor"], payload["purpose"], versions)


def optional_current(ctx, config, request_id, payload):
    """Check exact answer, scope, preferences and incident policy under the caller's store lock."""
    try:
        actor = payload["actor"]
        subject = payload.get("subject")
        if not view.permitted(ctx, config, actor, payload["purpose"], subject):
            return False
        entry = ctx.store.get_entry(payload["signal_answer"])
        operation = entry.metadata["publication_operation"]
        output = entry.metadata["publication_output"]
        answer = _receipt(ctx, operation, output)
        if (not output.startswith("answer-") or not shared_cache_allowed(ctx.store, entry)
                or _request_id(ctx, payload, answer["changes"]) != request_id
                or answer["requests"].get(request_id) != payload
                or not current_sources(ctx.store, payload["sources"], "system", reviewed=True)):
            return False
        if not view.disclosure_current(ctx, config, answer, payload):
            return False
        if subject:
            blocker, = payload["trigger_ids"]
            return view.confirmed(ctx, config, blocker, subject)
        return all(view.shareable(ctx, key, [actor]) for key in set(payload["trigger_ids"] + payload["record_ids"]))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _references(values, allowed):
    if (not isinstance(values, list) or not values
            or any(not isinstance(key, str) or key not in allowed for key in values)):
        raise ValueError("Missing or unrecognized Signal reference")
    return sorted(set(values))


def _payload(row, purpose, snapshot, answer_id):
    subject = snapshot["subject"]
    escalation = purpose == "escalate"
    if bool(subject) != escalation or not isinstance(row, dict):
        raise ValueError("Invalid Signal purpose")
    message, trigger = ("decision", "blocker") if escalation else ("message", "changes")
    if set(row) != {"recipient", "sources", message, trigger} or row["recipient"] not in snapshot["people"]:
        raise ValueError("Expected a permitted recipient")
    if not isinstance(row[message], str) or not row[message].strip():
        raise ValueError("Missing message")
    changes = [row["blocker"]] if escalation else row["changes"]
    triggers = _references(changes, snapshot["changes"])
    records = _references(row["sources"], snapshot["records"])
    sources = {}
    for key in triggers + records:
        for premise in snapshot["dependencies"][key]:
            sources[premise] = snapshot["sources"][premise]
    payload = dict(actor=row["recipient"], purpose=purpose, step=row[message],
                   trigger_ids=triggers, record_ids=records, sources=sources, preferences=snapshot["preferences"],
                   signal_answer=answer_id, reason="Shared evidence changed.")
    if escalation:
        payload.update(subject=subject, reason="A confirmed capability blocker needs a decision.")
    return payload


def _prepare(ctx, answer, snapshot, answer_id):
    defer_if_requested(answer)
    if set(answer) != {"deliveries", "escalations"} or not all(isinstance(rows, list) for rows in answer.values()):
        raise ValueError("Invalid Signal envelope")
    requests = {}
    held = 0
    for field, purpose in (("deliveries", "update"), ("escalations", "escalate")):
        for row in answer[field]:
            try:
                payload = _payload(row, purpose, snapshot, answer_id)
            except ValueError:
                held += 1
                continue
            # One trigger set cannot buy a second message by varying text or citations.
            requests.setdefault(_request_id(ctx, payload, snapshot["changes"]), payload)
    return dict(people=snapshot["people"], requests=requests, held=held,
                changes=snapshot["changes"], profiles=snapshot["profiles"],
                sources=snapshot["sources"], preferences=snapshot["preferences"],
                prompt_digest=digest(snapshot["prompt"]))


def _ask(ctx, claim, options, operation, output, snapshot):
    if claim.recovery_only:
        raise ValueError("Signal attempts exhausted")
    effort = options.get("effort", {}).get("signal", "high")
    answer_id = ctx.store.publication_entry_id(operation, output)
    with llm_usage_context(component="signal", workspace_id=ctx.workspace_id, task_id=answer_id):
        with pollinate._pollinate_call_budget(1, effort=effort):
            recheck_provider_inputs()
            schema = view.response_schema(incident=bool(snapshot["subject"]))
            answer = pollinate.complete_operator(snapshot["prompt"], schema, "signal_decision")
    prepared = _prepare(ctx, answer, snapshot, answer_id)
    with ctx.store.locked():
        _publish(ctx, ctx.store, claim, operation, output, prepared, audience=snapshot["audience"])
    return prepared


def _answer(ctx, config, options, claim, operation, group, index):
    output = f"answer-{index}"
    with ctx.store.locked():
        claim.check()
        saved = _receipt(ctx, operation, output)
        if saved is not None:
            return saved
        # A release can revisit an unchanged thread. With several changes, a
        # new combination can still be useful even after individual notices.
        if len(group["changes"]) == 1:
            purpose = "escalate" if group["subject"] else "update"
            recipients = []
            for actor in group["people"]:
                key = _identity(ctx, actor, purpose, group["changes"])
                if not planning_delivery.sent(ctx.store, ctx.workspace_id, key):
                    recipients.append(actor)
            if not recipients:
                return dict(outcome="replayed", requests={}, held=0)
            group = dict(group, people=recipients)
        snapshot = view.snapshot(ctx, config, group)
        if not snapshot:
            return dict(outcome=group.get("outcome", "withheld"), requests={}, held=0)
        claim.check()
    return _ask(ctx, claim, options, operation, output, snapshot)


def _carry(ctx, config, worker, claim, answer):
    rows = 0
    effects = {}
    for key, payload in answer["requests"].items():
        with ctx.store.locked():
            claim.check()
            if planning_delivery.sent(ctx.store, ctx.workspace_id, key):
                status = "replayed"
            else:
                status, _ = planning_delivery.deliver(
                    ctx, config, request_id=key, payload=payload, now=worker._now_iso(), check=claim.check)
        effects[key] = status
        if status == "delivered":
            rows += 1
    outcome = answer.get("outcome", "routed" if effects else "silent")
    if answer["held"] or "held" in effects.values():
        outcome = "held"
    return rows, dict(outcome=outcome, effects=effects, invalid=answer["held"])


def _finish(ctx, claim, wake, operation, manifest, index, result):
    """Seal the last outcome and the consumer receipt together so interrupted retries cannot strand a wake."""
    with ctx.store.locked():
        claim.check()
        outcomes = [result if i == index else _receipt(ctx, operation, f"outcome-{i}")
                    for i in range(len(manifest["groups"]))]
        output = f"outcome-{index}"
        if None in outcomes:
            _publish(ctx, ctx.store, claim, operation, output, result)
            return "pending"
        states = {item["outcome"] for item in outcomes}
        outcome = next(iter(states)) if len(states) == 1 else "mixed"
        with ctx.store.atomic_publication() as staged:
            _publish(ctx, staged, claim, operation, output, result)
            claim.check()
            acknowledge(staged, "signal", wake, outcome=outcome)
            claim.check()
        return "held" if states.intersection({"held", "withheld", "review"}) else "completed"


def _enabled(worker, ctx, config):
    settings = deepcopy(config.raw)
    roster = deepcopy(config.users)

    def enabled():
        current = worker._current_project_config(ctx.workspace_id, ctx)
        return current.raw == settings and current.users == roster

    return enabled


def _select(worker, ctx, config, options):
    enabled = _enabled(worker, ctx, config)
    skipped = set()
    now = worker._now_iso()
    with ctx.store.locked(), planning_time(now):
        ctx.store.recover_pending_append()
        while page := pending(ctx.store, "signal", now, skip=skipped):
            for wake in page:
                skipped.add(wake.key)
                operation = _operation(ctx, wake)
                saved = _receipt(ctx, operation, "manifest")
                manifest = saved or view.groups(ctx, config, wake)
                if "unassigned" in manifest:
                    if not _receipt(ctx, operation, "unassigned"):
                        claim = Claim(ctx, "signal", [wake.key, "unassigned"], worker._now,
                                      seconds=worker._stale_threshold, enabled=enabled)
                        if claim.acquire():
                            _publish(ctx, ctx.store, claim, operation, "unassigned", manifest)
                            claim.finish()
                    continue
                for index, group in enumerate(manifest["groups"]):
                    if _receipt(ctx, operation, f"outcome-{index}"):
                        continue
                    claim = Claim(ctx, "signal", [wake.key, index], worker._now, enabled=enabled,
                                  seconds=worker._stale_threshold, epoch=options.get("context_epoch", 0))
                    prepared = _receipt(ctx, operation, f"answer-{index}")
                    if not claim.acquire(committed=prepared is not None):
                        continue
                    if saved is None:
                        _publish(ctx, ctx.store, claim, operation, "manifest", manifest)
                    return wake, claim, operation, manifest, index
    return "held" if skipped else "idle"


@shared_work
def route(worker, ctx, config, options):
    """Route one eligible group within the worker's workspace credential scope. Never launch work."""
    if (options.get("mode") != "active" or options.get("signal") is not True
            or config.raw.get("planning") != options
            or config.raw.get("project", {}).get("workspace_id", ctx.workspace_id) != ctx.workspace_id
            or Path(ctx.root).resolve() != ctx.store.store_path.parent.resolve()):
        return dict(status="held", inbox_rows=0)
    rows = 0
    claim = None
    try:
        selected = _select(worker, ctx, config, options)
        if isinstance(selected, str):
            return dict(status=selected, inbox_rows=0)
        wake, claim, operation, manifest, index = selected
        with claim.context():
            group = manifest["groups"][index]
            answer = _answer(ctx, config, options, claim, operation, group, index)
            rows, result = _carry(ctx, config, worker, claim, answer)
            status = _finish(ctx, claim, wake, operation, manifest, index, result)
        claim.finish()
        return dict(status=status, inbox_rows=rows)
    except LostClaim:
        return dict(status="claim_lost", inbox_rows=rows)
    except Exception as error:
        deferred = error if isinstance(error, Deferred) else None
        if claim:
            try:
                claim.finish(deferred=deferred, failed=True)
            except LostClaim:
                return dict(status="claim_lost", inbox_rows=rows)
        return dict(status="deferred" if deferred else "failed", inbox_rows=rows, error=type(error).__name__)
