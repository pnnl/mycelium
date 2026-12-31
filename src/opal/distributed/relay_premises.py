"""Keep exact remote premise notices privately and reconcile dependent held editions.

The pinned import manifest owns the declared dependency and collaboration. A
notice for an old address applies even when its body or replacement is absent.
The receiver calls record_notice on a verified header and reconcile_import after
selecting a page. Mirror review and scientific qualification have separate state.
"""

import json
import re
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write
from opal.networking.inbox import InboxItem, InboxStore
from opal.distributed.relay_protocol import ADDRESS, announcement, canonical, digest, require


def _address(event):
    return {k: event[k] for k in ADDRESS}


def _binding(network, address):
    return canonical([network, address])


def _notices(root):
    for path in sorted((root / "relay-premise-notices").glob("*.json")):
        yield json.loads(path.read_bytes())


def record_notice(ctx, event):
    """Persist a validated exact-address notice at its first local observation, before scan acknowledgment."""
    announcement(
        canonical(event),
        network=event["network"],
        site=event["site"],
        workspace=event["workspace"],
        sequence=event["seq"],
    )
    require(event["kind"] in ("withdrawn", "superseded", "qualified"), "notice_required")
    with ctx.store.locked():
        root = Path(ctx.root) / "relay-premise-notices"
        root.mkdir(mode=0o700, exist_ok=True)
        key = digest(canonical([event[k] for k in ("network", "site", "workspace", "seq")]))
        path = root / (key + ".json")
        if path.exists():
            require(json.loads(path.read_bytes())["event"] == event, "changed_notice")
        else:
            atomic_write(path, canonical(dict(event=event, frontier=ctx.store.change_frontier())))
        _prepare_notices(ctx)


def _imports(store):
    for path in (store.store_path.parent / "relay-imports").glob("*.json"):
        saved = json.loads(path.read_bytes())
        key = digest(_binding(saved["network"], saved["address"]))
        require(
            key == path.stem
            and saved["edition"]["deps"] == saved["deps"]
            and saved["edition"]["links"] == saved["links"]
            and digest(canonical(saved["edition"])) == saved["address"]["version"],
            "changed_import_basis",
        )
        mirror = store.get_publication("relay-import:" + key, "mirror", source_user="remote_import")
        if mirror is not None:
            yield saved, mirror


def confirmed_premise(store, network, address):
    """Resolve an exact outgoing edition only through its route-bound local confirmation and scientific version."""
    from opal.distributed.release_basis import configured_destinations

    if address["site"] != store.hub_id or store.hub_id == "local":
        return None
    try:
        policies = configured_destinations(store.current_browser_config())
    except (AttributeError, LookupError, ValueError):
        return None
    route = dict(network=network, site=address["site"], workspace=address["workspace"])
    for destination, policy in policies.items():
        feed = policy.get("git_feed") or {}
        if feed.get("enabled") is not True or any(feed.get(k) != v for k, v in route.items()):
            continue
        root = store.store_path.parent / "relay-publications" / digest(canonical([destination, route]))
        path = root / (digest(address["page"].encode()) + ".json")
        if not path.is_file() or path.resolve() != path.absolute():
            continue
        receipt = json.loads(path.read_bytes())
        version = receipt.get("local_version", "")
        if (
            receipt.get("network") == network
            and receipt.get("address") == address
            and receipt.get("version") == address["version"]
            and receipt.get("kind") in ("page", "qualified")
            and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", receipt.get("commit", ""))
            and type(receipt.get("seq")) is int
            and receipt["seq"] > 0
            and re.fullmatch(r"lv1:[0-9a-f]{64}", version)
        ):
            return address["page"], version
    return None


def remote_changes(state):
    from opal.knowledge.scientific_premises import Reason

    store = state.store
    held = {}
    consumers = {}
    downstream = {}
    refinements = []
    for saved, mirror in _imports(store):
        network = saved["network"]
        exact = _binding(network, saved["address"])
        held[exact] = state.current[mirror.entry_id]
        state.legacy_notices[mirror.entry_id] = set()
        for ref in saved["deps"]:
            dependency = _binding(network, ref)
            consumers.setdefault(dependency, set()).add(held[exact])
            downstream.setdefault(dependency, set()).add(exact)
        for link in saved["links"]:
            refinements.append((exact, _binding(network, link["target"]), link["relation"]))
    # Origin notices also match local editions, but a remote page sharing an
    # entry ID can never qualify a local row just by naming it. Only confirmed
    # publication receipts may bind the local version to a wire address.
    roots = []
    for receipt in _notices(store.store_path.parent):
        event = receipt["event"]
        if event.get("reason") == "review_updated":
            continue
        ref = _binding(event["network"], _address(event))
        if ref in held:
            state.legacy_notices[held[ref][0]].add(event.get("reason") if event["kind"] == "qualified" else event["kind"])
        roots.append((ref, receipt["frontier"], event["kind"], set()))
    for source, ref, kind in refinements:
        correcting = held[source]
        roots.append((ref, state.first[correcting], kind, {correcting}))
    for ref, frontier, kind, exclude in roots:
        starts = set()
        pending = [ref]
        visited = set()
        while pending:
            address = pending.pop()
            if address in visited:
                continue
            visited.add(address)
            starts.update(consumers.get(address, ()))
            pending.extend(downstream.get(address, ()))
        network, address = json.loads(ref)
        local = confirmed_premise(store, network, address)
        if local in state.editions:
            starts.add(state.editions[local])
        if ref in held:
            starts.add(held[ref])
        cause = Reason(kind, None, json.loads(ref)[1]["version"], frontier, remote=ref)
        # Immutable remote dependencies stay affected even on import after an
        # outage. Locally authored descendants still honor their last revisit.
        opened = state.opened.get(held.get(ref), set())
        state.propagate(cause, starts | opened, direct=starts, exclude=exclude)


def reconcile_import(ctx, mirror_id):
    """Apply saved review and retirement to an exact newly materialized mirror, then prepare eligible notices."""
    with ctx.store.locked():
        entry = ctx.store.get_entry(mirror_id)
        remote = entry.metadata["remote"]
        exact = _binding(remote["network"], _address(remote))
        relevant = [
            r["event"]
            for r in _notices(Path(ctx.root))
            if _binding(r["event"]["network"], _address(r["event"])) == exact
        ]
        review_events = [e for e in relevant if e["kind"] == "qualified"]
        if review_events:
            event = max(review_events, key=lambda e: e["seq"])
            if event["seq"] > remote.get("review_sequence", 0):
                remote = {**remote, "review": event["review"], "review_sequence": event["seq"]}
                ctx.store.update_entry_metadata_fields(
                    mirror_id, dict(remote=remote, pending_review=event["review"] == "pending")
                )
        retired = next((e for e in relevant if e["kind"] in ("superseded", "withdrawn")), None)
        if retired and not entry.stale:
            ctx.store.flag_stale(mirror_id, "Origin " + retired["kind"], mirror_id)
        _prepare_notices(ctx)


def _prepare_notices(ctx):
    from opal.knowledge.scientific_premises import premise_state

    state = premise_state(ctx.store)
    for key in state.affected:
        entry = ctx.store._stored_entry(key)
        recipients = entry.metadata.get("delivery", {})
        if (
            entry.stale
            or entry.source_user != "remote_import"
            or entry.entry_type != "finding"
            or recipients.get("kind") != "returned_result"
        ):
            continue
        for user in recipients["recipient_user_ids"]:
            if user not in ctx.project_config.users or not state.qualification(key, user):
                continue
            item = InboxItem.create(
                workspace_id=ctx.workspace_id,
                recipient_user_id=user,
                source_entry_id=key,
                thread_id="",
                material_version=entry.metadata["remote"]["version"],
                message="A premise of the returned result changed. Reconsider the result alongside its original limitations.",
                alternative_summary="",
                reason="returned_result_basis_changed",
                target_advanced="",
                evidence_entry_ids=(key,),
                utility=1.0,
                identity="returned-result-correction:" + key,
            )
            InboxStore(ctx.root, getattr(ctx, "sessions_dir", None)).enqueue(item)
