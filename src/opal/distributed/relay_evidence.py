"""Supply local synthesis with the measurement provenance of a verified shared edition.

Read the selected import receipt or the site's confirmed outgoing edition. Exact
input fingerprints identify reused bytes. Only acquisition labels reviewed at
the receiving site identify separately acquired inputs. Trace exact references
within a bounded window and report missing ancestry explicitly.
"""
import json
import re
from pathlib import Path

from opal.knowledge.authoritative_changes import effective_version
from opal.distributed.relay_protocol import ADDRESS, canonical, digest
from opal.distributed.release_basis import configured_destinations

MAX_ANCESTORS = 64


def _imported(store, network, ref):
    key = digest(canonical([network, ref]))
    entry = store.get_publication("relay-import:" + key, "mirror", source_user="remote_import")
    path = Path(store.store_path).parent / "relay-imports" / (key + ".json")
    if entry is None or not path.is_file() or path.absolute() != path.resolve():
        return None
    receipt = json.loads(path.read_bytes())
    page = receipt["edition"]
    if (receipt["address"] == ref and receipt["network"] == network
            and digest(canonical(page)) == ref["version"] == receipt["body_sha256"]):
        return entry, page


def _outgoing(store, settings, page_id, exact=None):
    """Retain historical scientific identity even after the origin has retired the old edition."""
    root = Path(store.store_path).parent
    route = {k: settings[k] for k in ("network", "site", "workspace")}
    if route["site"] != store.hub_id:
        return None
    destination = settings["destination"]
    policy = configured_destinations(store.current_browser_config()).get(destination, {})
    feed = policy.get("git_feed", {})
    if feed.get("enabled") is not True or any(feed.get(k) != v for k, v in route.items()):
        return None
    directory = root / "relay-publications" / digest(canonical([destination, route]))
    receipt = directory / (digest(page_id.encode()) + ".json")
    if not receipt.is_file() or receipt.absolute() != receipt.resolve():
        return None
    saved = json.loads(receipt.read_bytes())
    ref = saved["address"]
    if (not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", saved.get("commit", ""))
            or type(saved.get("seq")) is not int or saved["seq"] < 1
            or saved["kind"] not in ("page", "qualified", "withdrawn", "superseded")
            or (exact is None and saved["kind"] in ("withdrawn", "superseded"))
            or saved["network"] != route["network"]
            or ref != dict(site=route["site"], workspace=route["workspace"], page=page_id, version=saved["version"])
            or (exact is not None and exact != ref)):
        return None
    if exact is None and effective_version(store.get_entry(page_id)) != saved["local_version"]:
        return None
    key = digest(canonical([page_id, destination]))
    for path in (root / "origin-methods" / (key + ".eligible"), root / "trial-editions" / (key + ".json")):
        if not path.is_file() or path.absolute() != path.resolve():
            continue
        edition = json.loads(path.read_bytes())
        raw = edition["edition_utf8"].encode()
        if (edition["record"] == page_id and edition["destination"] == destination and edition["eligible"] is True
                and edition["record_version"] == saved["local_version"]
                and digest(raw) == ref["version"] == edition["edition_sha256"]):
            return ref, json.loads(raw), saved["review"]


def _references(page):
    return [*page["deps"], *(link["target"] for link in page["links"])]


def _complete(store, settings, page):
    pending = _references(page)
    visited = set()
    while pending:
        ref = pending.pop()
        binding = canonical(ref)
        if binding in visited:
            continue
        if len(visited) >= MAX_ANCESTORS:
            return False
        visited.add(binding)
        if ref["site"] == store.hub_id:
            resolved = _outgoing(store, settings, ref["page"], ref)
        else:
            resolved = _imported(store, settings["network"], ref)
        if not resolved:
            return False
        ancestor = resolved[1]
        if (ancestor["method"] or ancestor["result"]) and not ancestor["file_hashes"]:
            return False
        pending.extend(_references(ancestor))
    return True


def shared_measurement_basis(store, entry):
    """Return comparable input groups only for an actual local publication or admitted foreign edition."""
    if store is None or entry is None or entry.share_scope == "private" or entry.stale or entry.metadata.get("revoked"):
        return None
    if entry.metadata.get("federation_edition"):
        from opal.distributed.federation_science import measurement_basis
        return measurement_basis(store, entry)
    foreign = entry.source_user == "remote_import"
    if not foreign and not (entry.metadata.get("origin_method") or entry.metadata.get("replacement_intent")
                            or entry.metadata.get("imported_execution_sha256")):
        return None
    try:
        settings = store.current_browser_config().raw.get("relay_import", {})
        if settings.get("enabled") is not True or settings.get("site") != store.hub_id:
            return None
        if foreign:
            remote = entry.metadata["remote"]
            ref = {field: remote[field] for field in ADDRESS}
            if settings["network"] != remote["network"]:
                return None
            selected = _imported(store, settings["network"], ref)
            if not selected or selected[0].entry_id != entry.entry_id:
                return None
            page, review = selected[1], remote["review"]
        else:
            selected = _outgoing(store, settings, entry.entry_id)
            if not selected:
                return None
            ref, page, review = selected
        if page["method"] is None and page["result"] is None:
            return None
        grants = settings.get("reviewed_acquisitions", {})
        hashes = sorted(set(page["file_hashes"]))
        acquisitions = {grants[h] for h in hashes if isinstance(grants.get(h), str) and grants[h]}
        return dict(origin=ref["site"], author=page["author"], origin_review=review,
                    kind="returned_measurement" if page["result"] else "method",
                    input_groups=[digest(canonical(["input", h])) for h in hashes],
                    acquisition_groups=sorted(digest(canonical(["acquisition", group])) for group in acquisitions),
                    ancestry_complete=bool(hashes) and _complete(store, settings, page),
                    limitation=page["limitations"],
                    interpretation="Equal input groups reuse the same bytes. Distinct acquisition groups identify separate acquisitions. Unmapped input origins or unresolved ancestry limit claims of independence.")
    except (AttributeError, KeyError, LookupError, OSError, TypeError, ValueError):
        return dict(ancestry_complete=False, interpretation="Scientific ancestry could not be verified.")
