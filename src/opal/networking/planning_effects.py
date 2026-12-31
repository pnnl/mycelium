"""Authorize exact Mycelium requests and carry them independently of model availability.

The server binds an authenticated actor to authorize_request and report_blocker.
The worker calls carry. Readers call authorized or notice_current against the
current workspace policy. A journal requests an effect and never grants it.
"""

from copy import deepcopy
from datetime import datetime
import json

from opal.capability_registry import background_capabilities
from opal.distributed.federation_readers import shared_work
from opal.knowledge.planning import (
    PREFIX, Plan, as_of, canonical, current_sources, digest, live_people, planning_time, source_pins,
)
from opal.knowledge.planning_integrity import recorded_state
from opal.networking.planning_context import Claim, LostClaim
from opal.networking.planning_journal import JOURNAL, read_decision


_GRANT = PREFIX + "grant:"
_BLOCKER = PREFIX + "blocker:"
_INVALID = (ValueError, TypeError, KeyError, AttributeError, PermissionError)


def _named(value, name):
    return isinstance(value, list) and name in value


def _member(ctx, config, name):
    project = config.raw.get("project", {})
    return (project.get("workspace_id", ctx.workspace_id) == ctx.workspace_id
            and name in live_people(ctx.store, config.users, workspace_id=ctx.workspace_id))


def _policy(config):
    options = config.raw.get("planning", {})
    if options.get("mode") != "active" or options.get("signal") is not True:
        raise PermissionError("Signal is paused")
    return options


def _capability(step):
    if step.get("imported_trial"):
        return "imported_trial"
    return step.get("capability", "investigate")


def request_id(workspace_id, step, occurrence="initial"):
    """Bind a purpose to its instruction and destination. Wording changes must conflict under this key."""
    capability = _capability(step) if step["purpose"] == "job" else None
    return digest([workspace_id, step["task_id"], step["revision"], step["purpose"], step["actor"],
                   step.get("beneficiary"), capability, step.get("subject"), occurrence])


def _authorizer(ctx, config, actor):
    if ctx.store._browser_config is not None:
        config = ctx.store.current_browser_config()
    people = config.raw["planning"].get("authorizers")
    if not _member(ctx, config, actor) or not _named(people, actor):
        raise PermissionError("A designated workspace authority is required")


def _rows(store, prefix):
    return store._index.rows("operation LIKE ?", (prefix + "%",))


def _grant_history(ctx, key):
    head = None
    value = None
    prefix = _GRANT + key + ":"
    # Each predecessor determines its successor's immutable ID. A mutable
    # operation label must never hide a withdrawal at the end of the chain.
    remaining = {row["id"] for row in _rows(ctx.store, prefix)}
    while True:
        operation = prefix + digest(head)
        entry = ctx.store.get_publication(operation, "permission")
        if entry is None:
            if remaining:
                raise ValueError("Incomplete permission history")
            return head, value
        if (entry.entry_id not in remaining or entry.entry_type != "relationship"
                or entry.metadata.get("publication_operation") != operation
                or entry.metadata.get("publication_output") != "permission"
                or entry.share_scope != "private" or entry.stale or entry.source_user != "system"
                or entry.metadata.get("workspace_id") != ctx.workspace_id
                or entry.metadata.get("origin") != "planning_permission"
                or not recorded_state(ctx.store, entry)):
            raise ValueError("Invalid permission record")
        value = json.loads(entry.content)
        if value["head"] != head or value["key"] != key:
            raise ValueError("Conflicting permissions")
        head = entry.entry_id
        remaining.remove(head)


def _future(value):
    when = datetime.fromisoformat(value)
    return when.tzinfo is not None and when > as_of()


def authorize_request(ctx, config, actor, journal_id, step, *, allow, head=None, occurrence="initial", expires=None):
    """Record one approval or withdrawal by an authenticated authority against the observed permission head."""
    if type(allow) is not bool or not isinstance(occurrence, str) or not occurrence.strip():
        raise ValueError("An exact permission and occurrence are required")
    if occurrence != "initial" and step["purpose"] == "job":
        raise ValueError("Another job requires another instruction")
    with ctx.store.locked():
        ctx.store.recover_pending_append()
        _authorizer(ctx, config, actor)
        if allow:
            group = read_decision(ctx.store, ctx.workspace_id, actor, journal_id)
            if not group or step not in group["steps"] or (expires is not None and not _future(expires)):
                raise ValueError("Unavailable request or approval period")
        key = request_id(ctx.workspace_id, step, occurrence)
        from opal.networking.planning_journal import current_step_task
        task = current_step_task(ctx.store, ctx.workspace_id, step) if allow else None
        release = task["head"] if task and task["wait"] else None
        value = dict(actor=actor, head=head, key=key, request=digest([journal_id, step]), allow=allow, release=release,
                     journal=journal_id, occurrence=occurrence, expires=expires)
        latest, previous = _grant_history(ctx, key)
        if previous == value:
            return latest
        if head != latest or (previous and previous["request"] != value["request"]):
            raise ValueError("Request or permission changed")
        operation = _GRANT + key + ":" + digest(head)
        output = dict(output_id="permission", entry_type="relationship", content=canonical(value),
                      metadata=dict(workspace_id=ctx.workspace_id, origin="planning_permission", pollinate_eligible=False))
        return ctx.store.publish(operation, [output], source_user="system", share_scope="private")[0]


def _approved(ctx, config, journal_id, step, occurrence):
    key = request_id(ctx.workspace_id, step, occurrence)
    _, value = _grant_history(ctx, key)
    if not value:
        return occurrence == "initial" and "authorizers" not in config.raw["planning"]
    _authorizer(ctx, config, value["actor"])
    return (value["allow"] is True and value["request"] == digest([journal_id, step])
            and (value["expires"] is None or _future(value["expires"])))


def _fresh(store, pins, viewer, exception=None):
    checked = dict(pins)
    if exception:
        item = store.get_entry(exception)
        if item.metadata.get("pending_review"):
            checked.pop(exception)
            parents = store._publication_references(item.derived_from, item.metadata)
            checked.update(source_pins(store, parents, viewer))
    if not current_sources(store, checked, viewer, reviewed=True):
        return False
    for key in pins:
        if store.get_entry(key).entry_type == "thread" and not store._index.rows(
                "id=? AND id IN (SELECT entry_id FROM thread_latest)", (key,)):
            return False
    return True


def _released(ctx, step, task):
    if not task["wait"]:
        return True
    try:
        when = datetime.fromisoformat(task["wait"]["wake"])
    except ValueError:
        # Only the authority who saw this precise wait may attest a named condition.
        _, grant = _grant_history(ctx, request_id(ctx.workspace_id, step))
        return bool(grant and grant.get("release") == task["head"])
    return when.tzinfo is not None and when <= as_of()


def _job(ctx, config, step, task, pins):
    from opal.knowledge.knowledge_index import _EVIDENCE_LINEAGE

    # Submission has no automatic approval path. Keep unassigned proposals
    # available for revision without spending the beneficiary's capacity.
    if not _member(ctx, config, task.get("reviewer")):
        return False
    methods = set()
    for key in set(task["sources"]).union(step["record_ids"]):
        rows = ctx.store._index.connection.execute(_EVIDENCE_LINEAGE + """
            SELECT DISTINCT e.id FROM lineage l JOIN entries e ON l.id=e.id
            WHERE e.user='remote_import'
        """, (key, None))
        for row in rows:
            if "method" in ctx.store.get_entry(row[0]).metadata:
                methods.add(row[0])
    if methods and step.get("imported_trial", {}).get("mirror") not in methods:
        return False
    beneficiary = step["beneficiary"]
    capability = _capability(step)
    if (task["missing"] or task["held"] or not _released(ctx, step, task)
            or task.get("capability") != step.get("capability")
            or not _named(_policy(config).get("agent_jobs", {}).get(beneficiary), capability)):
        return False
    if task.get("capability") and step["capability"] not in background_capabilities(
            getattr(config, "specialist_capability_packs", None)):
        return False
    if task["origin"] == "explicit":
        requester = task["requester"]
        return (_member(ctx, config, requester) and task["history"][0]["actor"] == requester
                and current_sources(ctx.store, pins, requester, reviewed=True))
    return task["origin"] == "inferred" and "requester" not in task


def _contact(ctx, config, step, task):
    purpose, actor, subject = step["purpose"], step["actor"], step.get("subject")
    options = _policy(config)
    if not _named(options.get("contacts", {}).get(actor), purpose):
        return False
    if purpose == "invite":
        return task["state"] == "possible" and subject == task["revision"]
    if purpose == "review":
        if subject not in step["record_ids"]:
            return False
        if step.get("decision_ref"):
            return subject == step["decision_ref"]["id"]
        if subject in task.get("submission", {}):
            return task["state"] == "submitted" and actor == task.get("reviewer")
        return _named(options.get("reviewers", {}).get(subject), actor)
    if purpose == "escalate" and _named(options.get("technical_contacts", {}).get(subject), actor):
        return any(confirmed_blocker(ctx.store, ctx.workspace_id, key, subject, config=config)
                   for key in step["record_ids"])
    return False


def authorized(ctx, config, journal_id, step, occurrence="initial", *, now=None, completed=False):
    """Recheck an unchanged mandatory request for its current destination. Never grant a substituted task."""
    with ctx.store.locked(), planning_time(now or as_of()):
        try:
            if ctx.store._browser_config is not None:
                config = ctx.store.current_browser_config()
            _policy(config)
            viewer = step.get("beneficiary") if step["purpose"] == "job" else step["actor"]
            if not _member(ctx, config, viewer):
                return False
            group = read_decision(ctx.store, ctx.workspace_id, viewer, journal_id, completed=completed)
            if not group or step not in group["steps"] or not _approved(ctx, config, journal_id, step, occurrence):
                return False
            view = Plan(ctx.store, ctx.workspace_id, config.users).view(viewer)
            task = view["tasks"][step["task_id"]]
            if not completed and "deadline" in task and not _future(task["deadline"]):
                return False
            for key in task["questions"]:
                question = view["questions"][key]
                if question["state"] != "open" or question["head"] not in task["sources"]:
                    return False
            pins = group["sources"]
            exception = step.get("subject") if step["purpose"] == "review" else None
            if not all(_fresh(ctx.store, pins, who, exception) for who in (viewer, "system")):
                return False
            if step["purpose"] == "job":
                return _job(ctx, config, step, task, pins)
            return _contact(ctx, config, step, task)
        except _INVALID:
            return False


def report_blocker(ctx, config, actor, request, *, responsibility, description, sources):
    """Record a confirmed operational failure on behalf of an authenticated workspace authority."""
    with ctx.store.locked():
        ctx.store.recover_pending_append()
        _authorizer(ctx, config, actor)
        if not all(isinstance(item, str) and item.strip() for item in (request, responsibility, description)):
            raise ValueError("A responsibility, incident and description are required")
        if not sources or not all(current_sources(ctx.store, sources, who, reviewed=True)
                                  for who in ("system", actor)):
            raise ValueError("An incident requires current shared evidence")
        operation = _BLOCKER + digest([ctx.workspace_id, actor, request])
        output = dict(output_id="incident", entry_type="decision", content=description,
                      derived_from=sorted(sources), metadata=dict(
                          origin="planning_blocker", workspace_id=ctx.workspace_id, responsibility=responsibility,
                          decision_state="estimate", pollinate_eligible=False, sources=sources))
        return ctx.store.publish(operation, [output], source_user=actor)[0]


def confirmed_blocker(store, workspace_id, key, responsibility, *, config=None):
    """Verify an immutable capability incident, its reporter and its shared supporting evidence."""
    with store.locked():
        try:
            if store._browser_config is not None:
                config = store.current_browser_config()
            if config.raw.get("project", {}).get("workspace_id", workspace_id) != workspace_id:
                return False
            entry = store.get_visible_entry(key, "system")
            meta = entry.metadata
            op = meta["publication_operation"]
            return (not entry.stale and entry.entry_type == "decision" and op.startswith(_BLOCKER)
                    and meta["origin"] == "planning_blocker" and meta["workspace_id"] == workspace_id
                    and meta["responsibility"] == responsibility and recorded_state(store, entry)
                    and entry.source_user in live_people(store, config.users, workspace_id=workspace_id)
                    and _named(config.raw["planning"].get("authorizers"), entry.source_user)
                    and key == store.publication_entry_id(op, "incident", source_user=entry.source_user)
                    and _fresh(store, meta["sources"], "system")
                    and current_sources(store, source_pins(store, [key]), "system", reviewed=True))
        except _INVALID:
            return False


def notice_id(workspace_id, report_id, recipient):
    """A single incident can require separate notices to several named recipients."""
    return digest([workspace_id, "notice", report_id, recipient])


def _notice(ctx, key, actor):
    entry = ctx.store.get_entry(key)
    return dict(actor=actor, purpose="notice", subject=entry.metadata["responsibility"], step=entry.content,
                reason="A confirmed capability blocker requires attention.",
                sources={**entry.metadata["sources"], **source_pins(ctx.store, [key])},
                record_ids=[key], trigger_ids=[key])


def notice_current(ctx, config, request_id, payload):
    """Require the exact recorded incident, current responsibility assignment and permission to read it."""
    with ctx.store.locked():
        try:
            options = _policy(config)
            key, = payload["record_ids"]
            actor, subject = payload["actor"], payload["subject"]
            return (_member(ctx, config, actor) and request_id == notice_id(ctx.workspace_id, key, actor)
                    and _named(options.get("contacts", {}).get(actor), "notice")
                    and _named(options.get("required_notices", {}).get(subject), actor)
                    and confirmed_blocker(ctx.store, ctx.workspace_id, key, subject, config=config)
                    and _notice(ctx, key, actor) == payload
                    and current_sources(ctx.store, payload["sources"], actor, reviewed=True))
        except _INVALID:
            return False


def _requests(ctx, options):
    store = ctx.store
    reminders = {}
    for row in _rows(store, _GRANT):
        permission = json.loads(store.get_entry(row["id"]).content)
        if permission["occurrence"] != "initial":
            reminders.setdefault(permission["request"], set()).add(permission["occurrence"])
    for row in _rows(store, JOURNAL):
        journal = row["id"]
        group = read_decision(store, ctx.workspace_id, "system", journal)
        if not group:
            continue
        for step in group["steps"]:
            occurrences = reminders.get(digest([journal, step]), ())
            for occurrence in ["initial", *sorted(occurrences)]:
                key = request_id(ctx.workspace_id, step, occurrence)
                payload = dict(step, journal_id=journal, sources=group["sources"],
                               reason=group["reason"], occurrence=occurrence)
                yield key, payload, step
    for row in _rows(store, _BLOCKER):
        try:
            key = row["id"]
            responsibility = store.get_entry(key).metadata["responsibility"]
            people = options.get("required_notices", {}).get(responsibility, [])
            if isinstance(people, list):
                for person in people:
                    yield notice_id(ctx.workspace_id, key, person), _notice(ctx, key, person), None
        except _INVALID:
            continue


def _permitted(ctx, config, key, payload, step):
    if not step:
        return notice_current(ctx, config, key, payload)
    if payload["occurrence"] != "initial":
        from opal.networking.planning_delivery import sent
        if not sent(ctx.store, ctx.workspace_id, request_id(ctx.workspace_id, step)):
            return False
    return authorized(ctx, config, payload["journal_id"], step, payload["occurrence"])


def _apply(worker, ctx, config, key, payload, step):
    from opal.networking import planning_jobs

    snapshot = deepcopy(config.raw)

    def enabled():
        return worker._current_project_config(ctx.workspace_id, ctx).raw == snapshot

    claim = Claim(ctx, "mandatory", key, worker._now, seconds=worker._stale_threshold, enabled=enabled)
    with ctx.store.locked():
        if not _permitted(ctx, config, key, payload, step):
            return "held"
        if not claim.acquire(committed=True):
            return "unchanged"

    def check():
        claim.check()
        if not _permitted(ctx, config, key, payload, step):
            raise LostClaim()

    # A deterministic request can always be reconciled from its journal. No
    # model retry budget is consumed by a pending capacity or permission check.
    if payload["purpose"] == "job":
        status, output = planning_jobs.admit(ctx, config, step, payload["journal_id"], key, worker._now_iso(), check)
    else:
        from opal.networking.planning_delivery import deliver
        status, output = deliver(ctx, config, request_id=key, payload=payload, now=worker._now_iso(), check=check)
    if output:
        claim.finish()
    else:
        # Release a policy or budget hold for a future tick without exhausting
        # the semantic call budget associated with other kinds of claims.
        claim.finish(retry=True)
    return status


@shared_work
def carry(worker, ctx, config, options):
    """Reconcile authorized requests independently, even after a model failure or a quiet tick."""
    result = {}
    with planning_time(worker._now):
        with ctx.store.locked():
            ctx.store.recover_pending_append()
            requests = list(_requests(ctx, options))
        for key, payload, step in requests:
            try:
                status = _apply(worker, ctx, config, key, payload, step)
            except LostClaim:
                status = "claim_lost"
            except Exception:
                status = "failed"
            result[status] = result.get(status, 0) + 1
    return result
