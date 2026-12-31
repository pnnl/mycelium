"""Materialize a page selected by the local relay as an attributable workspace mirror.

The exact address identifies one immutable mirror per collaboration. A private receipt
retains its pinned body, remote references and prepared local write across restarts.
Local findings cite the mirror's local identity. Remote links retain their origin.
Use import_selected_page with a reviewed member binding and confirmed local releases.
"""
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from opal.knowledge.authoritative_changes import finding_beneficiary, generated_finding
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.relay_protocol import ADDRESS, announcement, body, canonical, digest, require
from opal.session_updates import delivery_metadata, RETURNED_RESULT


def mirror_origin(entry):
    """Return bounded origin identity for a viewer who can already read this local entry."""
    meta = entry.metadata.get("remote") if entry.source_user == "remote_import" else None
    if not isinstance(meta, dict):
        return None
    fields = ("network", "site", "workspace", "page", "version", "author", "review")
    if any(not isinstance(meta.get(key), str) or not meta[key] for key in fields):
        return None
    return {key: meta[key] for key in fields}


def _returned_to(ctx, page, confirmed_releases):
    """Resolve people only through an exact, locally confirmed released page at this site."""
    if page["type"] != "finding" or not page["result"]:
        return []
    recipients = set()
    for dependency in page["deps"]:
        if dependency["site"] != ctx.store.hub_id or dependency["workspace"] != ctx.workspace_id:
            continue
        if dependency not in confirmed_releases:
            continue
        try:
            source = ctx.store.get_entry(dependency["page"])
        except KeyError:
            continue
        if source.source_hub != ctx.store.hub_id or source.source_user == "remote_import":
            continue
        owner = finding_beneficiary(source) if generated_finding(source) else source.source_user
        if owner and owner in ctx.project_config.users:
            recipients.add(owner)
    return sorted(recipients)


def _prepared_output(ctx, address, network, page, review, confirmed_releases, now):
    remote = dict(**address, network=network, author=page["author"], review=review,
                  limitations=page["limitations"], condition=page["condition"])
    if page["deps"] or page["links"]:
        remote.update(deps=page["deps"], links=page["links"])
    metadata = dict(remote=remote, pending_review=review == "pending")
    for field in ("method", "result", "decision"):
        if page[field] is not None:
            metadata[field] = page[field]
    if page["type"] in ("objective", "communication_strategy"):
        metadata[page["type"]] = page[page["type"]]
    recipients = _returned_to(ctx, page, confirmed_releases)
    if recipients:
        metadata["delivery"] = delivery_metadata(kind=RETURNED_RESULT, recipient_user_ids=recipients,
                                                 available_at=now)
    entry_type = "open_question" if page["type"] == "question" else page["type"]
    return dict(output_id="mirror", entry_type=entry_type, content=page["text"],
                derived_from=[], share_scope="workspace", metadata=metadata)


def import_selected_page(ctx, network, member, row, selected, *, confirmed_releases):
    """Apply one verified body response from the local transport before acknowledging its pinned scan item."""
    require(ctx.store.hub_id != "local" and ctx.store.hub_id != member["site"], "foreign_binding_required")
    require("remote_import" not in ctx.project_config.users, "reserved_origin_in_roster")
    require(selected["status"] == "selected" and selected["reasons"], "body_not_selected")
    require(all(row[key] == selected[key] for key in ("commit", "seq", "digest", "event")), "pin_mismatch")
    require(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", row["commit"]), "invalid_commit")
    header = canonical(row["event"])
    require(digest(header) == row["digest"], "header_mismatch")
    event = announcement(header, network=network, site=member["site"], workspace=member["workspace"],
                         sequence=row["seq"])
    raw = base64.b64decode(selected["body_b64"], validate=True)
    page = body(raw, event)
    address = {field: event[field] for field in ADDRESS}
    key = digest(canonical([network, address]))
    with ctx.store.locked():
        root = Path(ctx.root) / "relay-imports"
        root.mkdir(mode=0o700, exist_ok=True)
        path = root / (key + ".json")
        if path.exists():
            saved = json.loads(path.read_bytes())
            require(saved["address"] == address and saved["network"] == network and
                    saved["body_sha256"] == digest(raw), "mirror_identity_changed")
            output = saved["output"]
        else:
            now = datetime.now(timezone.utc).isoformat()
            output = _prepared_output(ctx, address, network, page, event["review"], confirmed_releases, now)
            saved = dict(address=address, network=network, commit=row["commit"], seq=row["seq"],
                         digest=row["digest"], body_sha256=digest(raw), deps=page["deps"], links=page["links"],
                         edition=page, reasons=selected["reasons"], output=output)
            atomic_write(path, canonical(saved))
        mirror, = ctx.store.publish("relay-import:" + key, [output], source_user="remote_import")
        return mirror


def _check_method_predecessor(ctx, network, address, links):
    if not links:
        return
    require(len(links) == 1 and links[0].get("relation") == "refines", "unverified_method_lineage")
    old = links[0]["target"]
    require(set(old) == ADDRESS and old["site"] == address["site"]
            and old["workspace"] == address["workspace"] and old != address, "wrong_method_predecessor")
    settings = ctx.store.current_browser_config().raw["relay_import"]
    route = {k:settings[k] for k in ("network", "site", "workspace")}
    require(settings.get("enabled") is True and route == dict(network=network, site=ctx.store.hub_id,
            workspace=ctx.workspace_id), "wrong_receiver")
    root = Path(ctx.root) / "relay-receiver" / digest(canonical([settings["destination"], route]))
    path = root / (digest(canonical(old)) + ".replacement")
    from opal.distributed.imported_trial_queue import _private_bytes
    require(path.resolve() == path.absolute() and
            json.loads(_private_bytes(path, 8192)) == {"old": old, "new": address}, "unconfirmed_supersession")
    key = digest(canonical([network, old]))
    prior = ctx.store.get_publication("relay-import:" + key, "mirror", source_user="remote_import")
    require(prior and prior.stale and mirror_origin(prior) and
            all(prior.metadata["remote"].get(k) == v for k, v in {**old, "network":network}.items()),
            "missing_superseded_import")


def pinned_method_edition(ctx, mirror, mirror_bytes, *, viewer=None):
    """Bind an executed local mirror row to its original selected immutable method edition."""
    origin = mirror_origin(mirror)
    require(origin and not mirror.stale and not mirror.metadata.get("pending_review")
            and not mirror.metadata.get("basis_changed") and not mirror.metadata.get("revoked")
            and canonical(mirror.to_dict()) == mirror_bytes, "changed_method_mirror")
    config = ctx.store.current_browser_config()
    if config.raw.get("enterprise_federation", {}).get("enabled") is True:
        from opal.distributed.federation_release_sources import pinned_enterprise_method
        return pinned_enterprise_method(ctx, mirror, viewer=viewer)
    address = {key: origin[key] for key in ADDRESS}
    key = digest(canonical([origin["network"], address]))
    expected_id = ctx.store.publication_entry_id("relay-import:" + key, "mirror", source_user="remote_import")
    path = Path(ctx.root) / "relay-imports" / (key + ".json")
    require(mirror.entry_id == expected_id and path.absolute() == path.resolve(), "missing_import_binding")
    from opal.distributed.imported_trial_queue import _private_bytes
    saved = json.loads(_private_bytes(path, 512 * 1024))
    edition = saved["edition"]
    raw = canonical(edition)
    require(saved["address"] == address and saved["network"] == origin["network"]
            and saved["body_sha256"] == address["version"] == digest(raw)
            and saved["output"]["entry_type"] == mirror.entry_type == "finding"
            and edition["text"] == mirror.content and edition["author"] == origin["author"]
            and edition["method"] and edition["method"] == mirror.metadata.get("method")
            and not edition["deps"], "unverified_method_origin")
    _check_method_predecessor(ctx, origin["network"], address, edition["links"])
    return origin["network"], address, raw
