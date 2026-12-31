"""Read current local and explicitly trusted peer decisions for an authorized viewer.

A peer decision becomes guidance only through a receiving workspace's configured
origin, author and audience. Keep its complete condition and exceptions together
and suppress inactive, qualified and inaccessible records. Use current_guidance
for individual or shared operator context and guidance_text for a prompt.
"""
import json
from pathlib import Path

from opal.knowledge.authoritative_changes import effective_version
from opal.distributed.relay_protocol import ADDRESS, canonical, digest


def _audience(values):
    if isinstance(values, str):
        return [values]
    if isinstance(values, list) and all(isinstance(x, str) for x in values):
        return values
    return []


def _eligible_audience(audiences, viewer, team, author, workspace):
    for audience in audiences:
        if audience in ("workspace", workspace):
            return True
        if not team and (audience == viewer or audience == "self" and viewer == author):
            return True
    return False


def _remote_guidance(store, record, viewer, team, settings):
    remote = record.metadata.get("remote", {})
    receiver = settings.get("relay_import", {})
    if not isinstance(receiver, dict) or receiver.get("enabled") is not True:
        return None
    network = receiver.get("network")
    if (not isinstance(remote, dict) or any(not remote.get(field) for field in ADDRESS)
            or not network or remote.get("network") != network or remote.get("site") == store.hub_id):
        return None
    grants = receiver.get("close_projects", {})
    grant = grants.get(remote.get("site")) if isinstance(grants, dict) else None
    if (not isinstance(grant, dict) or grant.get("workspace") != remote.get("workspace")
            or remote.get("author") not in _audience(grant.get("authors"))
            or remote.get("review") not in _audience(grant.get("accepted_reviews", ["approved"]))):
        return None
    ref = {k:remote[k] for k in ADDRESS}
    root = Path(store.store_path).parent
    key = digest(canonical([network, ref]))
    if store.publication_entry_id("relay-import:" + key, "mirror", source_user="remote_import") != record.entry_id:
        return None
    path = root / "relay-imports" / (key + ".json")
    if not path.is_file():
        return None
    saved = json.loads(path.read_bytes())
    page = saved.get("edition")
    if not page or digest(canonical(page)) != ref["version"] or page.get("type") != "decision":
        return None
    decision = page["decision"]
    if decision["state"] != "active" or page["author"] != remote["author"]:
        return None
    target = [a for a in decision["audience"] if a in _audience(grant.get("audiences"))]
    # A local grant defines which recipients a remote audience designates.
    allowed = grant.get("recipients", {})
    if not isinstance(allowed, dict):
        return None
    local = [user for a in target for user in _audience(allowed.get(a))]
    if not _eligible_audience(local, viewer, team, None, receiver["workspace"]):
        return None
    return dict(id=record.entry_id, version=ref["version"], text=page["text"], condition=page["condition"],
                limitations=page["limitations"], rationale=decision["rationale"], audience=decision["audience"],
                origin={**ref, "author":page["author"]}, review=remote["review"])


def current_guidance(store, viewer, *, team=False, snapshot=None):
    """Return complete current decisions visible to this person or safe for the common team prompt."""
    if store is None or not callable(getattr(store, "locked", None)):
        return []
    try:
        config = store.current_browser_config()
    except (AttributeError, LookupError, OSError, ValueError):
        config = None
    settings = getattr(config, "raw", {})
    if not isinstance(settings, dict):
        settings = {}
    result = []
    with store.locked():
        entries = ([entry for entry in snapshot if entry.entry_type == "decision"] if snapshot is not None
                   else store.read_entries(entry_type="decision", viewer=None if team else viewer))
        if not entries:
            return []
        from opal.knowledge.scientific_premises import premise_state
        premises = premise_state(store)
        for entry in entries:
            m = entry.metadata
            if entry.stale or premises.is_affected(entry.entry_id, "" if team else viewer or "") or m.get("revoked") or m.get("basis_changed") or m.get("qualified"):
                continue
            if (team and entry.share_scope == "private") or (not team and entry.share_scope == "private" and entry.source_user != viewer):
                continue
            permitted, private = store._index.lineage_access(entry.entry_id, viewer or "")
            if not permitted or team and private:
                continue
            if entry.source_user == "remote_import":
                current = _remote_guidance(store, entry, viewer, team, settings)
                if current:
                    result.append(current)
                continue
            if m.get("decision_state", "active") != "active" or m.get("resolved_by_session_id"):
                continue
            if m.get("pending_review") and (team or entry.source_user != viewer):
                continue
            audience = _audience(m.get("intended_people") or m.get("audience", "self" if entry.share_scope == "private" else "workspace"))
            if not _eligible_audience(audience, viewer, team, entry.source_user, store.store_path.parent.name):
                continue
            result.append(dict(id=entry.entry_id, version=effective_version(entry), text=m.get("effective_text") or entry.content,
                               condition=m.get("condition", ""), limitations=m.get("limitations", ""),
                               rationale=m.get("rationale", ""), audience=audience,
                               origin=dict(site=entry.source_hub,author=entry.source_user),
                               review="pending" if m.get("pending_review") else "local"))
    return result


def review_guidance(store, viewer):
    """Bind the exact scoped, read-only guidance used in the review prompt."""
    from opal.distributed.session_release_basis import snapshot_receipt
    with store.locked():
        rows = current_guidance(store, viewer)
        if rows:
            records = {row["id"]: store.get_entry(row["id"]) for row in rows}
            return dict(rows=rows, receipt=snapshot_receipt(store, viewer, records, canonical(rows)))
    return None


def guidance_text(rows):
    if not rows:
        return ""
    return ("\n\nCurrent scoped decisions. Apply a decision only to work within its condition, exceptions and audience.\n"
            + json.dumps(rows, ensure_ascii=False))


class GuidanceCheckpoint:
    """At each tool boundary let the operator reconsider any decision that changed since startup."""

    def __init__(self, store, viewer):
        self.store = store
        self.viewer = viewer
        self.rows = current_guidance(store, viewer)

    def execute(self, function, name, arguments):
        current = current_guidance(self.store, self.viewer)
        if current != self.rows:
            self.rows = current
            return json.dumps(dict(status="guidance_changed", current_guidance=current,
                                   message="Reassess the proposed action against the current scoped decisions."))
        return function(name, arguments, viewer=self.viewer)
