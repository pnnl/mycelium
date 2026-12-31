"""Recover each worker's next bounded page of committed planning inputs.

pending reads authoritative publications and local change histories in order.
acknowledge saves a private, per-consumer receipt after reconciliation. A release
has its own change identity, so it can wake a consumer that saw an earlier hold.
Neither the current index nor a display window is a processing frontier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from itertools import chain, islice
import json

from opal.distributed.federation_readers import shared_cache_allowed
from opal.knowledge.knowledge_append import has_pending_append
from opal.knowledge.planning import PREFIX, Plan, canonical, current_sources, digest, planning_time, source_pins
from opal.knowledge.planning_integrity import intact


_CONSUMERS = {"germinate", "signal", "model"}
_RESULTS = ("pollinate-prepared:", "pollinate-authored-v4:")


@dataclass(frozen=True)
class Wake:
    """Identify one trigger and its current shared inputs. Held inputs require review."""

    key: str
    kind: str
    sources: dict[str, str]
    held: tuple[str, ...]
    details: dict


def pending(store, consumer: str, now: str, *, limit=16, skip=()) -> list[Wake]:
    """Read a page without consumption. Skip previously visited keys for this drain only.
    Only Germinate reconciles timers.
    """
    if consumer not in _CONSUMERS or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Expected a planning consumer and a page limit of 1 to 100")
    with store.locked(), planning_time(now):
        # Reading a scientific premise during append recovery could finish the
        # interrupted write. Recovery belongs to the worker before this read.
        if has_pending_append(store.store_path):
            raise RuntimeError("Recover the interrupted publication before reading pending work")
        store._index.ensure()
        visited = frozenset(skip)
        timers = _timers(store, _instant(now), visited) if consumer == "germinate" else ()
        work = chain(timers, _changes(store, consumer, visited), _batches(store, consumer, visited))
        return list(islice(work, limit))


def acknowledge(store, consumer: str, wake: Wake, *, outcome: str) -> str:
    """Record a completed outcome. Deferred or failed work must remain unacknowledged."""
    if consumer not in _CONSUMERS or not isinstance(outcome, str) or not outcome.strip():
        raise ValueError("Expected a planning consumer and an outcome")
    operation = _operation(consumer, wake.key)
    content = canonical(dict(consumer=consumer, outcome=outcome, **asdict(wake)))
    with store.locked():
        store.recover_pending_append()
        previous = store.get_publication(operation, "receipt")
        if previous:
            if previous.content != content:
                raise ValueError("Changed planning receipt for the same trigger")
            return previous.entry_id
        result = wake.details.get("result_id")
        if ((result and not intact(store, result)) or any(not intact(store, key) for key in wake.sources)
                or not current_sources(store, wake.sources, "system") or _held(store, wake.sources) != wake.held):
            raise ValueError("Planning inputs changed before acknowledgement")
        output = dict(output_id="receipt", entry_type="relationship", content=content,
                      derived_from=list(wake.sources), metadata=dict(origin="planning_wake",
                      planning_version=1, pollinate_eligible=False))
        return store.publish(operation, [output], source_user="system", share_scope="private")[0]


def _operation(consumer, key):
    return f"{PREFIX}wake:{consumer}:{key}"


def acknowledge_expired_change(store, wake):
    """A decision about an expired estimate covers its still-pending creation at the same version."""
    if wake.kind != "due" or wake.details.get("reason") not in {
        "observation", "forecast", "feasibility", "availability"
    }:
        return
    for prior in _changes(store, "germinate", ()):
        if prior.sources == wake.sources and prior.held == wake.held:
            acknowledge(store, "germinate", prior, outcome="expired")
            break


def remaining_batch(store, wake):
    """Retire an old batch version only when a separate, visible change will reconsider its replacement.

    Use under the publication lock after rejecting proposals based on stale versions.
    Never credit the replacement version to a generation that did not see it.
    """
    if wake.kind != "batch" or current_sources(store, wake.sources, "system"):
        return wake
    present = source_pins(store, wake.sources)
    old = {k: v for k, v in wake.sources.items() if present[k] != v}
    changes = {w.details["entry_id"]: w.key for w in _changes(store, "germinate", ())}
    if not old.keys() <= changes.keys():
        raise ValueError("No independent wake for a revised input")
    retained = {k: v for k, v in wake.sources.items() if k not in old}
    details = dict(wake.details, superseded=old, reconsider=[changes[k] for k in old])
    return replace(wake, sources=retained, held=tuple(k for k in wake.held if k in retained), details=details)


def _consumed(store, consumer, key):
    operation = _operation(consumer, key)
    entry_id = store.publication_entry_id(operation, "receipt")
    return store._index.connection.execute(
        "SELECT 1 FROM entries WHERE id=? AND operation=? AND output='receipt' AND user='system'",
        (entry_id, operation)).fetchone() is not None


def _visible(store, ids):
    pins = {}
    for key in dict.fromkeys(ids):
        if not store._index.federation_permits(key, "") or not intact(store, key):
            continue
        try:
            pins.update(source_pins(store, [key]))
        except ValueError:
            continue
    return pins


def _held(store, pins):
    return tuple(sorted(key for key, version in pins.items()
                        if not current_sources(store, {key: version}, "system", reviewed=True)))


def _batches(store, consumer, visited):
    for row in _results(store):
        key = digest(["batch", row["id"]])
        if key in visited or _consumed(store, consumer, key):
            continue
        batch = _completion(store, row)
        if not batch:
            continue
        membership, processed, semantic, versions = batch
        visible = _visible(store, processed)
        if processed and not visible:
            continue
        sources = {k: visible[k] for k in semantic if k in visible}
        if semantic and not sources:
            continue
        new = list(sources)
        threads = _visible(store, _latest(store, versions))
        sources.update(threads)
        held = _held(store, sources)
        details = dict(result_id=row["id"], membership_id=membership, processed_entry_ids=list(visible),
                       new_entry_ids=new, thread_entry_ids=[k for k in threads if k not in held])
        yield Wake(key, "batch" if sources else "quiet", sources, held, details)


def _results(store):
    return store._index.connection.execute("""
        SELECT id, operation FROM entries WHERE type='relationship' AND output='result'
          AND user='system' AND active=1 AND scope!='private'
          AND (operation LIKE 'pollinate-prepared:%' OR operation LIKE 'pollinate-authored-v4:%')
        ORDER BY position
    """)


def _completion(store, row):
    """A legacy preparation precedes publication. Prove each output before handing it off."""
    operation = row["operation"]
    if not operation.startswith(_RESULTS) or row["id"] != store.publication_entry_id(operation, "result"):
        return None
    prepared = store.get_entry(row["id"])
    meta = prepared.metadata
    if (meta.get("origin") != "pollinate_prepared" or not shared_cache_allowed(store, prepared)
            or not _visible(store, [prepared.entry_id])):
        return None
    try:
        payload = json.loads(prepared.content)["result"]
        semantic = payload["processed_entry_ids"]
        decisions = payload["decisions"]
        if not _ids(semantic):
            return None
        decided = {d["entry_id"] for d in decisions}
        supplement = meta.get("supplement_id") if meta.get("planning_version") == 1 else None
        additional = decided.difference(semantic)
        if not set(semantic).issubset(decided) or (additional and (not supplement or additional != {supplement})):
            return None
        versions = []
        for update in payload["material_updates"]:
            thread = store.get_publication("thread-version:" + update["material_version"], "thread")
            if not _matches_thread(thread, update):
                return None
            if "planning_version" in meta and thread.metadata.get("pollinate_result_id") != prepared.entry_id:
                return None
            versions.append(thread.entry_id)
        if "planning_version" in meta:
            processed = meta["processed_entry_ids"]
            if (meta["planning_version"] != 1 or versions != meta["published_thread_ids"]
                    or not _ids(processed) or not set(semantic).issubset(processed)
                    or not isinstance(meta["source_versions"], dict)
                    or not (decided | set(processed)).issubset(meta["source_versions"])
                    or versions != payload["published_entry_ids"]):
                return None
            membership = _membership(store, processed, decisions)
            if membership is None or meta["membership_entry_id"] != membership:
                return None
        else:
            processed, membership = _legacy_membership(store, operation, semantic, decisions)
            if membership is None:
                return None
        return membership, processed, semantic, versions
    except (KeyError, ValueError, TypeError, AttributeError):
        # A damaged legacy preparation cannot block later complete publications.
        return None


def _ids(values):
    return isinstance(values, list) and all(isinstance(key, str) and key for key in values)


def _matches_thread(thread, update):
    return (thread is not None and thread.entry_type == "thread" and thread.source_user == "system"
            and thread.metadata.get("origin") == "pollinate_batch"
            and thread.metadata.get("thread_id") == update["thread_id"]
            and thread.metadata.get("material_version") == update["material_version"]
            and thread.metadata.get("synthesis") == update["synthesis"]
            and thread.metadata.get("previous_version") == update["previous_version"]
            and thread.content == update["update_summary"])


def _batch_hash(ids):
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def _legacy_membership(store, operation, semantic, decisions):
    """Old results sorted the semantic inputs. Recover omitted IDs and lock order from membership."""
    expected = operation.split(":", 1)[1]
    if _batch_hash(semantic) == expected:
        membership = _membership(store, semantic, decisions)
        if membership:
            return semantic, membership
    rows = store._index.connection.execute("""
        SELECT id FROM entries WHERE type='relationship' AND output='membership'
          AND user='system' AND operation LIKE 'organization:%'
    """)
    for row in rows:
        inputs = store.get_entry(row["id"]).metadata.get("processed_entry_ids")
        if _ids(inputs) and _batch_hash(inputs) == expected and set(semantic).issubset(inputs):
            membership = _membership(store, inputs, decisions)
            if membership:
                return inputs, membership
    return None, None


def _membership(store, processed, decisions):
    changes = []
    for decision in decisions:
        if decision["action"] in {"material_update", "attach_non_material"}:
            target = decision.get("resolved_thread_id") or decision["thread_id"]
            kind = "material" if decision["action"] == "material_update" else "observed"
            changes.append(dict(thread_id=target, entry_id=decision["entry_id"], kind=kind))
    identity = json.dumps([processed, changes], sort_keys=True)
    operation = "organization:" + hashlib.sha256(identity.encode()).hexdigest()
    membership = store.get_publication(operation, "membership")
    if (membership and membership.source_user == "system" and membership.entry_type == "relationship"
            and membership.metadata.get("origin") == "thread_membership"
            and membership.metadata.get("membership_changes") == changes
            and membership.metadata.get("processed_entry_ids") == processed
            and _visible(store, [membership.entry_id])):
        return membership.entry_id
    return None


def _latest(store, versions):
    for key in versions:
        if store._index.connection.execute("SELECT 1 FROM thread_latest WHERE entry_id=?", (key,)).fetchone():
            yield key


def _changes(store, consumer, visited):
    """Coalesce obsolete revisions to the latest substantive transition per record."""
    rows = store._index.connection.execute("""
        SELECT e.id, e.type, e.operation, e.output, e.user, MAX(c.sequence) AS sequence, c.event
        FROM local_changes c JOIN entries e ON c.entry_id=e.id
        WHERE e.active=1 AND e.scope!='private' AND (
            (e.type IN ('task','decision','objective') AND e.user!='system') OR
            (e.type='task' AND e.user='system' AND e.operation LIKE 'mycelium-plan:%' AND e.output='event') OR
            (e.type IN ('finding','observation','interpretation','recommendation','hypothesis',
                        'open_question','thread','dataset','experiment_proposal') AND
             json_extract(c.event,'$.previous_version') IS NOT NULL) OR
            (e.type='relationship' AND e.user!='system' AND json_extract(c.event,'$.relation.predicate') IS NOT NULL))
          AND json_extract(c.event,'$.action.kind') IS NOT 'planning.inherited_release'
          AND EXISTS (SELECT 1 FROM json_each(c.event,'$.effects')
                      WHERE value IN ('created','review','eligibility','scientific','attribution',
                                      'decision','qualification','support','lifecycle','staleness'))
        GROUP BY e.id ORDER BY sequence
    """)
    for row in rows:
        entry_id = row["id"]
        operation = row["operation"] or ""
        if row["type"] == "task" and row["user"] == "system":
            if consumer != "germinate":
                continue
            event = json.loads(store.get_entry(entry_id).content)
            if event.get("action") not in ("submit", "fail") and not event.get("interrupted"):
                continue
        if operation.startswith(PREFIX + "preference:"):
            if consumer != "germinate" or row["output"] != digest("availability"):
                continue
        if row["type"] == "decision" and operation.startswith(PREFIX):
            destination = "signal" if operation.startswith(PREFIX + "blocker:") else "germinate"
            if consumer != destination:
                continue
        key = digest(["change", entry_id, row["sequence"]])
        if key in visited or _consumed(store, consumer, key):
            continue
        pins = _visible(store, [entry_id])
        if not pins:
            continue
        threads = _affected_threads(store, entry_id)
        if row["type"] == "thread" and entry_id not in threads:
            continue
        pins.update(_visible(store, threads))
        held = _held(store, pins)
        effects = json.loads(row["event"])["effects"]
        details = dict(entry_id=entry_id, reason=effects[0],
                       thread_entry_ids=[k for k in threads if k in pins and k not in held])
        yield Wake(key, "change", pins, held, details)


def _affected_threads(store, entry_id):
    """Follow material parents beyond the displayed evidence, then prove publication."""
    rows = store._index.connection.execute("""
        WITH RECURSIVE affected(id) AS (
            SELECT ? UNION SELECT child FROM refs JOIN affected ON refs.parent=affected.id
            UNION SELECT child FROM browser_exposures JOIN affected ON browser_exposures.parent=affected.id
            UNION SELECT child FROM decision_bases JOIN affected ON decision_bases.parent=affected.id
        )
        SELECT entry_id FROM thread_latest JOIN affected ON entry_id=affected.id ORDER BY position
    """, (entry_id,))
    needed = {row[0] for row in rows}
    if not needed:
        return []
    selected = []
    for row in _results(store):
        completion = _completion(store, row)
        if completion:
            for key in completion[3]:
                if key in needed:
                    selected.append(key)
                    needed.remove(key)
        if not needed:
            break
    return selected


def _instant(value):
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return instant if instant.tzinfo else instant.replace(tzinfo=timezone.utc)


def _timers(store, now, visited):
    from opal.knowledge.planning_forecast import expirations
    from opal.knowledge.planning_history import expirations as supplier_expirations

    dates = chain(_task_dates(store), _journal_dates(store), expirations(store, now), supplier_expirations(store))
    for entry_id, reason, at in dates:
        if not isinstance(at, str):
            continue
        try:
            if _instant(at) > now:
                continue
        except ValueError:
            # A named condition is not a timer. Changes are handled separately.
            continue
        if reason == "availability":
            report = json.loads(store.get_entry(entry_id).content)
            if report["end"] and _instant(report["end"]) <= now:
                continue
        key = digest(["due", entry_id, reason, at])
        if key in visited or _consumed(store, "germinate", key):
            continue
        pins = _visible(store, [entry_id])
        if pins:
            details = dict(entry_id=entry_id, reason=reason, due_at=at)
            yield Wake(key, "due", pins, _held(store, pins), details)


def _task_dates(store):
    rows = store._index.connection.execute("""
        SELECT id FROM entries WHERE type='task' AND output='event'
            AND operation LIKE 'mycelium-plan:%' ORDER BY position
    """)
    for row in rows:
        entry = store.get_entry(row["id"])
        workspace = entry.metadata.get("workspace_id")
        operation = entry.metadata["publication_operation"]
        expected = store.publication_entry_id(operation, "event", source_user=entry.source_user)
        if (entry.entry_id != expected or not isinstance(workspace, str) or not workspace.strip()
                or entry.metadata.get("origin") != "mycelium_plan" or entry.metadata.get("plan_version") != 1):
            continue
        tasks = Plan(store, workspace, ()).view("system")["tasks"]
        for task in tasks.values():
            if task["state"] in {"completed", "cancelled", "ignored", "failed"}:
                continue
            if task["wait"]:
                event = next(e for e in reversed(task["history"]) if e["action"] == "wait")
                yield event["id"], "wait", task["wait"]["wake"]
            if task.get("deadline"):
                yield task["revision"], "deadline", task["deadline"]
        break


def _journal_dates(store):
    seen = set()
    plans = {}
    rows = store._index.connection.execute("""
        SELECT id FROM entries WHERE type='relationship' AND user='system'
          AND operation LIKE 'mycelium-plan:journal:%' AND active=1 AND scope!='private' ORDER BY position DESC
    """)
    for row in rows:
        entry = store.get_entry(row["id"])
        meta = entry.metadata
        if meta.get("origin") not in {"planning_decision", "planning_forecast"}:
            continue
        if meta.get("resolved") or meta.get("superseded_by"):
            continue
        expected = store.publication_entry_id(meta["publication_operation"], meta.get("publication_output"))
        if entry.entry_id != expected:
            continue
        if meta["origin"] == "planning_decision" and meta.get("publication_output") == "decision":
            from opal.networking.planning_journal import read_decision, wait_timers

            workspace = meta.get("workspace_id")
            if not isinstance(workspace, str) or not workspace:
                continue
            decision = read_decision(store, workspace, "system", entry.entry_id)
            if not decision:
                continue
            if workspace not in plans:
                plans[workspace] = Plan(store, workspace, ()).view("system")
            for timer in dict.fromkeys(wait_timers(decision, plans[workspace], seen)):
                yield entry.entry_id, meta["origin"], timer
            continue
        timers = meta.get("wait_until")
        for timer in timers if isinstance(timers, list) else [timers]:
            yield entry.entry_id, meta["origin"], timer
