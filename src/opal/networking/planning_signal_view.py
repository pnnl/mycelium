"""Build one authorized view of a change for discretionary Signal communication.

groups freezes the permitted audiences. snapshot intersects a group with current
authority, then adds cited evidence and other visible thread heads within a byte
budget. Each recipient must be allowed to see the complete model input.
"""

from pathlib import Path

from opal.distributed.federation_readers import shared_basis, shared_cache_allowed
from opal.knowledge import planning_preferences
from opal.knowledge.planning import PREFIX, canonical, current_sources, digest, live_people, source_pins
from opal.knowledge.planning_integrity import intact
from opal.knowledge.planning_material import material_memberships
from opal.networking.germinate_planner import _latest, _objectives, _record, _roster
from opal.networking.inbox import InboxStore
from opal.networking.planning_context import CONTINUATION_SCHEMA, Deferred, supplement
from opal.networking.pollinate_batch import ELIGIBLE_ENTRY_TYPES
from opal.networking.pollinate_delivery import MAX_ROUTING_USERS
from opal.networking.pollinate_publication import _pins
from opal.networking.signal_stage import current_items
from opal.optimization.impact_discovery import discovery_for


_PROMPT = (
    "Who needs to know about this change now? Choose among the permitted recipients. "
    "State what changed and what, if anything, they need to do. Cite the evidence and "
    "preserve uncertainty. Request decisions on confirmed blockers only from responsible "
    "contacts. Each draft stands alone. Assume no other message was sent or action taken "
    "without evidence. Stay silent when a message adds nothing."
)
_MAX_BYTES = 64 * 1024
_EVIDENCE = ELIGIBLE_ENTRY_TYPES | {"dataset", "thread", "objective"}
_TEXT = {"type": "string"}
_IDS = {"type": "array", "items": _TEXT, "minItems": 1}


def _messages(**fields):
    fields.update(recipient=_TEXT, sources={**_IDS, "description": "Supporting IDs from records"})
    return dict(type="array", items=dict(type="object", properties=fields,
                                       required=list(fields), additionalProperties=False))


def response_schema(*, incident):
    """Offer only the route authorized for this group, preserving the existing two-list response."""
    empty = dict(type="array", maxItems=0)
    if incident:
        deliveries = empty
        escalations = _messages(blocker={**_TEXT, "description": "Confirmed blocker ID"},
                                decision={**_TEXT, "description": "Message requesting a decision"})
    else:
        deliveries = _messages(changes={**_IDS, "description": "Trigger IDs from changes"}, message=_TEXT)
        escalations = empty
    answer = dict(type="object", additionalProperties=False, required=["deliveries", "escalations"],
                  properties=dict(deliveries=deliveries, escalations=escalations))
    return dict(title="Mycelium Signal v5", type="object", oneOf=[answer, CONTINUATION_SCHEMA])


def _listed(mapping, key, value):
    values = mapping.get(key) if isinstance(mapping, dict) else None
    return isinstance(values, list) and value in values


def permitted(ctx, config, actor, purpose, subject=None):
    """Check a named grant independently of any preferences or generated text."""
    options = config.raw.get("planning", {})
    if (options.get("mode") != "active" or options.get("signal") is not True
            or not isinstance(actor, str) or actor in {"", ".", ".."} or Path(actor).name != actor
            or actor not in live_people(ctx.store, config.users)
            or not _listed(options.get("contacts"), actor, purpose)):
        return False
    if purpose == "update":
        return subject is None
    return (purpose == "escalate" and _listed(options.get("technical_contacts"), subject, actor)
            and not _listed(options.get("required_notices"), subject, actor))


def confirmed(ctx, config, key, subject):
    """Resolve an authenticated operational report separately from scientific evidence."""
    from opal.networking.planning_effects import confirmed_blocker

    return confirmed_blocker(ctx.store, ctx.workspace_id, key, subject, config=config)


def shareable(ctx, key, people):
    """Check the complete evidence chain before exposing a record to this group."""
    store = ctx.store
    try:
        pins = source_pins(store, [key])
    except (KeyError, ValueError):
        return False
    entry = store.get_entry(key)
    metadata = entry.metadata
    if (entry.entry_type not in _EVIDENCE or not intact(store, entry) or metadata.get("tag") == "note"
            or metadata.get("publication_operation", "").startswith(PREFIX)
            or metadata.get("decision_state") == "estimate"):
        return False
    if entry.entry_type == "thread":
        operation = "thread-version:" + str(metadata.get("material_version"))
        if (entry.source_user != "system" or metadata.get("origin") != "pollinate_batch"
                or store.publication_entry_id(operation, "thread") != key or not _latest(store, key)
                or not shared_cache_allowed(store, entry)):
            return False
    for person in ("system", *people):
        if not current_sources(store, pins, person, reviewed=True):
            return False
        if metadata.get("discovery") and not discovery_for(store, ctx.workspace_id, person, key):
            return False
    return True


def _shown(ctx, config, actor):
    """Intersect actual assistant receipts with current display authority. Never copy inbox prose."""
    inbox = InboxStore(ctx.root, getattr(ctx, "sessions_dir", None))
    seen = inbox.surfaced_delivery_ids(actor, include_browser=False)
    if not seen:
        return set()
    items = [item for item in inbox.prepared_items(actor) if item.delivery_id in seen]
    known = set()
    for item in current_items(ctx.store, inbox, actor, items, workspace_id=ctx.workspace_id, config=config):
        known.add(item.source_entry_id)
        known.update(item.evidence_entry_ids)
    return known


def _contacts(ctx, config, subject):
    purpose = "escalate" if subject else "update"
    return sorted(actor for actor in config.users if permitted(ctx, config, actor, purpose, subject))


def _incident(ctx, config, wake):
    key = wake.details.get("entry_id")
    if not key or key in wake.held:
        return None
    entry = ctx.store.get_entry(key)
    subject = entry.metadata.get("responsibility")
    if entry.metadata.get("origin") == "planning_blocker" and confirmed(ctx, config, key, subject):
        return subject
    return None


def _premises(store, key):
    """Follow citations and pinned decision editions. Exposure alone restricts access without
    turning every record shown to the model into scientific support for the recipient's message.
    """
    rows = store._index.connection.execute("""
        WITH RECURSIVE cited(id, token) AS (
            SELECT ?, NULL
            UNION SELECT r.parent, b.token FROM refs r JOIN cited c ON c.id=r.child
                LEFT JOIN decision_bindings b ON b.child=r.child AND b.decision=r.parent
            UNION SELECT d.parent, NULL FROM decision_bases d JOIN cited c ON c.id=d.child
                LEFT JOIN decision_editions v ON v.decision=c.id AND v.token=c.token
                WHERE c.token IS NOT '' AND (v.version IS NULL OR d.version<=v.version)
            LIMIT 5001
        )
        SELECT DISTINCT id FROM cited
    """, (key,))
    return [row[0] for row in rows]


def _edition(store, key):
    """Changing a premise matters even under the same thread head. Review alone preserves the key."""
    return digest(source_pins(store, _premises(store, key)))


def groups(ctx, config, wake):
    """Freeze original recipients by shared changes and receipt history. Keep missing ownership explicit."""
    subject = _incident(ctx, config, wake)
    contacts = _contacts(ctx, config, subject)
    if subject:
        changes = [wake.details["entry_id"]]
        options = config.raw["planning"]
        required = options.get("required_notices", {})
        if not contacts and not any(_listed(required, subject, actor) and _listed(options.get("contacts"), actor, "notice")
                                    for actor in live_people(ctx.store, config.users)):
            return {"unassigned": subject}
    else:
        changes = [key for key in wake.details.get("thread_entry_ids", ()) if shareable(ctx, key, ())]
    editions = {key: _edition(ctx.store, key) for key in changes}
    partitions = {}
    for actor in contacts:
        allowed = tuple(key for key in changes if current_sources(
            ctx.store, {key: wake.sources[key]}, actor, reviewed=True))
        if allowed:
            history = frozenset(_shown(ctx, config, actor))
            partitions.setdefault((allowed, history), []).append(actor)
    groups = []
    for (ids, _), people in partitions.items():
        for offset in range(0, len(people), MAX_ROUTING_USERS):
            group = dict(people=people[offset:offset + MAX_ROUTING_USERS], subject=subject,
                         changes={key: editions[key] for key in ids}, premise=wake.details.get("entry_id"))
            groups.append(group)
    if not groups:
        reason = "review" if wake.held else ("no_recipients" if changes else "no_change")
        groups.append(dict(people=[], changes={}, subject=subject, outcome=reason))
    return dict(groups=groups)


def preferences(ctx, config, people):
    """Return only current, explicitly shared contact notes for this audience."""
    notes = planning_preferences.shared(ctx.store, ctx.workspace_id, "contact", people=config.users)
    return [note for note in notes if note["person"] in people]


def _profiles(config, people):
    roster = _roster(config)
    return {person: roster.get(person, {}) for person in people}


def disclosure_current(ctx, config, answer, payload):
    """Recheck all disclosed material for access, and use exact pins for actual dependencies."""
    actor = payload["actor"]
    people = answer["people"]
    if (not set(people).issubset(live_people(ctx.store, config.users))
            or digest(_profiles(config, people)) != answer["profiles"]):
        return False
    notes = preferences(ctx, config, people)
    current = {note["id"]: note["version"] for note in notes}
    if any(current.get(key) != version for key, version in payload["preferences"].items()):
        return False
    # A newly added preference cannot have influenced an earlier message to someone else.
    if any(note["person"] == actor and note["id"] not in payload["preferences"] for note in notes):
        return False
    ambient = answer["sources"].keys() - payload["sources"].keys()
    if any(not intact(ctx.store, key) for key in ambient):
        return False
    for viewer in ("system", actor):
        visible = source_pins(ctx.store, ambient, viewer)
        if not current_sources(ctx.store, visible, viewer, reviewed=True):
            return False
    return True


def _prompt(data):
    schema = response_schema(incident=data["purpose"] == "escalate")
    return _PROMPT + "\n" + canonical(dict(response_format="json", response_schema=schema, data=data))


def _support(store, key):
    """Include prior material under the visible head's own pinned lineage, never a superseded synthesis."""
    entry = store.get_entry(key)
    yield from entry.derived_from
    if entry.entry_type == "thread" and entry.metadata.get("previous_version"):
        lineage = set(_premises(store, key))
        for ref, origin in material_memberships(store, entry.metadata["thread_id"]):
            if origin in lineage:
                yield ref


def _context(ctx, data):
    """Prefer a change's own support, including older links, then other current threads."""
    store = ctx.store
    for key in data["changes"]:
        yield from _support(store, key)
    if data["purpose"] != "update":
        return
    rows = store._index.connection.execute("SELECT entry_id FROM thread_latest ORDER BY position DESC")
    for row in rows:
        key = row[0]
        if key in data["changes"]:
            continue
        yield key
        if key in data["records"]:
            yield from _support(store, key)


def _view_record(store, key):
    entry = store.get_entry(key)
    record = _record(store, entry)
    if entry.entry_type == "thread":
        for field in ("thread_id", "synthesis", "open_question", "objective_ids", "change_type"):
            if entry.metadata.get(field):
                record[field] = entry.metadata[field]
    return record


def _add_context(ctx, data, people, history):
    """Keep complete qualifications. A missing or oversized record is never an eligible citation."""
    records = data["records"]
    seen = set(records)
    remaining = _MAX_BYTES - len(_prompt(data).encode())
    for key in _context(ctx, data):
        if key in seen or not shareable(ctx, key, people):
            continue
        seen.add(key)
        try:
            record = _view_record(ctx.store, key)
        except Deferred:
            continue
        cost = len(canonical({key: record}).encode())
        if key in history:
            cost += len(canonical([key]).encode())
        if cost <= remaining:
            records[key] = record
            if key in history:
                data["previously_shown"].append(key)
            remaining -= cost
        if remaining <= 0:
            break


def snapshot(ctx, config, group):
    """Select a bounded shared request or withhold a superseded group before generation."""
    subject = group["subject"]
    people = sorted(set(group["people"]).intersection(_contacts(ctx, config, subject)))
    if not people:
        return None
    changes = {}
    for key, version in group["changes"].items():
        if subject:
            if not confirmed(ctx, config, key, subject):
                continue
        elif not shareable(ctx, key, people):
            continue
        if _edition(ctx.store, key) == version:
            changes[key] = version
    if not changes:
        return None
    records = {key: _view_record(ctx.store, key) for key in changes}
    premise = group.get("premise")
    if premise and premise not in records and shareable(ctx, premise, people):
        records[premise] = _view_record(ctx.store, premise)
    if extra := supplement():
        if not shareable(ctx, extra["id"], people):
            raise Deferred("signal", "Context unavailable", extra["id"])
        records[extra["id"]] = _view_record(ctx.store, extra["id"])
    history = set.intersection(*(_shown(ctx, config, actor) for actor in people))
    notes = preferences(ctx, config, people)
    data = dict(recipients=_profiles(config, people),
                preferences=notes, objectives=_objectives(ctx.store, config),
                changes=changes, records=records, previously_shown=sorted(history.intersection(records)),
                evidence_scope="Partial shared context")
    if premise in records and premise not in changes:
        data["reconsidered_input"] = premise
    if subject:
        data.update(responsibility=subject, purpose="escalate")
    else:
        data["purpose"] = "update"
    _add_context(ctx, data, people, history)
    prompt = _prompt(data)
    if len(prompt.encode()) > _MAX_BYTES:
        raise Deferred("signal", "Signal context exceeds the byte budget", "Smaller input or more capacity")
    pins = _pins(ctx.store, records)
    for viewer in ["system", *people]:
        if not current_sources(ctx.store, pins, viewer, reviewed=True):
            raise Deferred("signal", "Context unavailable", "Updated evidence")
    return dict(prompt=prompt, records=list(records), changes=changes, people=people, subject=subject,
                profiles=digest(data["recipients"]), dependencies={key: _premises(ctx.store, key) for key in records},
                sources=pins, preferences={row["id"]: row["version"] for row in notes},
                audience=shared_basis(ctx.store))
