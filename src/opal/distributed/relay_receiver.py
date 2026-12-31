"""Poll a reviewed relay directory and apply relevant pinned pages to the local workspace.

One bounded window advances per tick. The local file bytes, existing mirrors and
confirmed local releases determine relevance. Each window processes exact change
notices before materializing new pages, then acknowledges committed effects.
Repeated bounded scans reconsider older mismatches as local evidence changes.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write
from opal.optimization.browser_queue import _allowed_file, _fingerprint, _open_input
from opal.distributed.relay_import import import_selected_page
from opal.distributed.relay_premises import record_notice, reconcile_import
from opal.distributed.relay_protocol import ADDRESS, announcement, canonical, digest, require
from opal.distributed.relay_release import confirmed_local_releases
from opal.distributed.transport_ipc import TransportClient, TransportError


def _file_hashes(ctx, config, names):
    require(isinstance(names, list) and len(names) <= 256, "input_limit")
    hashes = set()
    for name in names:
        try:
            relative, scope = _allowed_file(config, None, name)
            if scope == "workspace":
                with _open_input(ctx.data_dir, relative) as stream:
                    hashes.add(_fingerprint(stream))
        except (KeyError, OSError):
            continue
    return hashes


def _editions(ctx, network):
    directory = Path(ctx.root) / "relay-imports"
    editions = {}
    for path in directory.glob("*.json"):
        saved = json.loads(path.read_bytes())
        if saved["network"] != network:
            continue
        ref = saved["address"]
        key = digest(canonical([network, ref]))
        if path.stem == key:
            entry = ctx.store.get_publication("relay-import:" + key, "mirror", source_user="remote_import")
            if entry is not None:
                editions[canonical(ref)] = (ref, entry)
    return editions


def _header(network, member, row, commit):
    require(row["commit"] == commit, "wrong_scan_pin")
    raw = canonical(row["event"])
    require(digest(raw) == row["digest"], "header_mismatch")
    return announcement(raw, network=network, site=member["site"], workspace=member["workspace"],
                        sequence=row["seq"])


def _notice(ctx, event, held, root):
    ref = {key:event[key] for key in ADDRESS}
    saved = held.get(canonical(ref))
    if not saved:
        return "skipped"
    entry = ctx.store.get_entry(saved[1].entry_id)
    key = digest(canonical(ref))
    if event["kind"] in ("withdrawn", "superseded"):
        if event["kind"] == "superseded":
            atomic_write(root / (key + ".replacement"), canonical(dict(old=ref, new=event["replacement"])))
        if not entry.stale:
            ctx.store.flag_stale(entry.entry_id, "Origin " + event["kind"], entry.entry_id)
    elif event["kind"] == "qualified":
        remote = entry.metadata["remote"]
        updates = {}
        if event["seq"] > remote.get("review_sequence", 0):
            updates.update(remote={**remote, "review":event["review"], "review_sequence":event["seq"]},
                           pending_review=event["review"] == "pending")
        if event["reason"] == "basis_changed":
            updates["basis_changed"] = True
        if any(entry.metadata.get(k) != v for k,v in updates.items()):
            ctx.store.update_entry_metadata_fields(entry.entry_id, updates)
    return "applied"


def _selection(event, held, released, fingerprints, root):
    exact = {k:event[k] for k in ADDRESS}
    cited = [*event["deps"], *(item["target"] for item in event["links"])]
    addresses = [ref for ref, entry in held.values() if not entry.stale]
    relevant = [ref for ref in addresses if ref in cited or all(ref[k] == exact[k] for k in ("site","workspace","page"))]
    replacements = []
    for receipt in root.glob("*.replacement"):
        saved = json.loads(receipt.read_bytes())
        if saved["new"] == exact and canonical(saved["old"]) in held:
            relevant.append(saved["old"])
            replacements.append(exact)
            break
    return dict(file_hashes=sorted(fingerprints.intersection(event["file_hashes"])),
                held=relevant[:256], released=[ref for ref in released if ref in cited][:256], replacements=replacements)


def _scan_window(ctx, settings, route, root, member, client, progress):
    after = progress.get("after", 0)
    site = member["site"]
    page = client.request("scan", dict(site=site, after=after, limit=16))
    require(page["site"] == site and page["workspace"] == member["workspace"], "wrong_member")
    rows = [(row, _header(route["network"], member, row, page["commit"]))
            for row in page["events"] if "event" in row and row["status"] != "rejected"]
    released = confirmed_local_releases(ctx, settings["destination"], route)
    held = _editions(ctx, route["network"])
    updates = {}
    for row, event in rows:
        if event["kind"] != "page":
            record_notice(ctx, event)
            updates[row["seq"]] = _notice(ctx, event, held, root)
    config = ctx.store.current_browser_config()
    fingerprints = _file_hashes(ctx, config, settings.get("file_inputs", []))
    for row, event in rows:
        if event["kind"] != "page":
            continue
        selection = _selection(event, held, released, fingerprints, root)
        request = {key:row[key] for key in ("commit","seq","digest")}
        response = client.request("body", dict(**request, site=site, selection=selection))
        status = response["status"]
        if status == "selected":
            mirror_id = import_selected_page(ctx, route["network"], member, row, response, confirmed_releases=released)
            reconcile_import(ctx, mirror_id)
            held = _editions(ctx, route["network"])
            status = "applied"
        require(status in ("applied","skipped","pending","rejected"), "invalid_disposition")
        updates[row["seq"]] = status
    # Some pages first qualified for import in this very window.
    for row, event in rows:
        if event["kind"] != "page" and updates[row["seq"]] == "skipped":
            updates[row["seq"]] = _notice(ctx, event, held, root)
    # An earlier pin may already have been applied. A new mismatch cannot undo it.
    receipts = []
    for row in page["events"]:
        status = updates.get(row["seq"], "rejected")
        if row["status"] in ("applied", "rejected") and row["status"] != status:
            continue
        receipts.append(dict(commit=page["commit"], seq=row["seq"], digest=row["digest"], status=status))
    if receipts:
        client.request("scan", dict(site=site, after=after, limit=1, ack=receipts))
    # A clean final window alone cannot certify earlier windows of the same walk.
    clean = (progress.get("clean") is True if after else True)
    clean = clean and all(status != "pending" for status in updates.values())
    clean = clean and all("event" in row or row["status"] == "rejected" for row in page["events"])
    through = page["events"][-1]["seq"] if page["events"] else after
    next_state = dict(after=through if page["more"] else 0, clean=clean,
                      last_success=datetime.now(timezone.utc).isoformat())
    if clean and not page["more"]:
        next_state.update(complete_commit=page["commit"], through=through)
    elif clean and progress.get("complete_commit") == page["commit"]:
        next_state.update(complete_commit=progress["complete_commit"], through=progress["through"])
    return next_state


def origin_caught_up(ctx, settings, address):
    """Read the last observed directory and completed scan of the selected origin's feed."""
    route = {k: settings[k] for k in ("network", "site", "workspace")}
    root = Path(ctx.root) / "relay-receiver" / digest(canonical([settings["destination"], route]))
    try:
        state = json.loads((root / "feeds.json").read_bytes())
        binding = state["bindings"].get(address["site"] + "/" + address["workspace"])
        return state.get("current") is True and bool(state.get(binding, {}).get("complete_commit"))
    except (FileNotFoundError, KeyError):
        return False


def _at_current_heads(client, members, state, listing):
    for member in members:
        binding = digest(canonical(member))
        last = state.get(binding, {})
        if not last.get("complete_commit"):
            return False
        head = client.request("scan", dict(site=member["site"], after=last["through"], limit=1))
        if (head["site"] != member["site"] or head["workspace"] != member["workspace"]
                or head["commit"] != last["complete_commit"] or head["events"] or head["more"]):
            return False
    return client.request("directory", {}) == listing


def receive_workspace_pages(ctx, *, client=None):
    """Advance a bounded receive window; return whether all reviewed live feed tips are applied."""
    try:
        config = ctx.store.current_browser_config()
    except LookupError:
        # An unbound legacy store has no relay capability. A configured resolver that failed is unknown.
        return getattr(ctx.store, "_browser_config", object()) is None
    except (AttributeError, OSError, ValueError):
        return False
    raw = getattr(config, "raw", {})
    if isinstance(raw, dict) and raw.get("enterprise_federation", {}).get("enabled") is True:
        from opal.distributed.federation_subscriptions import tick
        tick(ctx)
        # Individual queue entries check only the feeds that supplied their declared inputs.
        return True
    from opal.distributed.federation_access import installed
    if getattr(ctx, 'root', None) and installed(ctx.root):
        # A paused migrated site retains its reader protections and cannot revert to the flat directory.
        return True
    settings = raw.get("relay_import", {}) if isinstance(raw, dict) else {}
    if not isinstance(settings, dict):
        return False
    if settings.get("enabled") is not True:
        return True
    try:
        route = {k:settings[k] for k in ("network","site","workspace")}
        require(route["site"] == ctx.store.hub_id != "local" and route["workspace"] == ctx.workspace_id,
                "wrong_receiver")
        root = Path(ctx.root) / "relay-receiver" / digest(canonical([settings["destination"],route]))
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        cursor = root / "feeds.json"
        with ctx.store.locked():
            state = json.loads(cursor.read_bytes()) if cursor.exists() else {}
            state["current"] = False
            atomic_write(cursor, canonical(state))
            client = client or TransportClient()
            listing = client.request("directory", {})
            local = [m for m in listing["members"] if m["site"] == route["site"]]
            require(len(local) == 1 and local[0]["workspace"] == ctx.workspace_id, "inactive_receiver")
            members = [m for m in listing["members"] if m["site"] != route["site"]]
            state["bindings"] = {m["site"] + "/" + m["workspace"]: digest(canonical(m)) for m in members}
            if members:
                index = state.get("next", 0) % len(members)
                member = members[index]
                binding = digest(canonical(member))
                state["next"] = (index + 1) % len(members)
                atomic_write(cursor, canonical(state))
                state[binding] = _scan_window(ctx, settings, route, root, member, client, state.get(binding, {}))
                atomic_write(cursor, canonical(state))
            state["current"] = _at_current_heads(client, members, state, listing)
            atomic_write(cursor, canonical(state))
            return state["current"]
    except (KeyError, TypeError, ValueError, OSError, TransportError):
        return False
