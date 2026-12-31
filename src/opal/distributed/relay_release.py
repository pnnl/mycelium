"""Publish exact eligible local editions through the site's configured Git relay.

The worker reads one destination's authoritative change frontier and checks the
record's private authoring evidence against the current policy before preparation
and again at push time. A receipt records only a confirmed commit. Each action
retains the same identity across interruption and retry.
"""
from contextlib import nullcontext
import base64
import json
from pathlib import Path

from opal.knowledge.authoritative_changes import effective_version, reviewer_authorized
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_publication import ReleaseInputUnavailable
from opal.distributed.relay_protocol import MAX_BODY, announcement, body, canonical, digest, parse, require
from opal.distributed.release_basis import configured_destinations, eligibility_for_finding, eligibility_for_statement
from opal.distributed.transport_ipc import TransportClient, TransportError


def _route(ctx, policy):
    route = policy.get("git_feed", {})
    if (not isinstance(route, dict) or route.get("enabled") is not True
            or route.get("site") != ctx.store.hub_id or route.get("site") == "local"
            or route.get("workspace") != ctx.workspace_id):
        return None
    if not isinstance(route.get("network"), str) or not route["network"]:
        return None
    return {key: route[key] for key in ("network", "site", "workspace")}


def _root(ctx, destination, route):
    binding = [destination, route]
    policy = configured_destinations(ctx.store.current_browser_config()).get(destination, {})
    if 'federation_feed' in policy:
        binding.append(policy['federation_feed'])
    path = Path(ctx.root) / "relay-publications" / digest(canonical(binding))
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(path.resolve() == path.absolute(), "unsafe_publication_state")
    return path


def _review_state(ctx, entry):
    review = "pending" if entry.metadata.get("pending_review") else "unreviewed"
    if not entry.metadata.get("pending_review"):
        clearance = ctx.store.current_finding_review(entry.entry_id)
        if clearance and reviewer_authorized(ctx.store.current_browser_config(), clearance["actor"]):
            review = "approved"
    return review


def _edition_items(ctx, destination, route, change, prior):
    policy = configured_destinations(ctx.store.current_browser_config()).get(destination, {})
    enterprise = "federation_feed" in policy
    if not enterprise and route != _route(ctx, policy):
        return []
    entry = ctx.store.get_entry(change["entry_id"])
    if entry.source_user == "remote_import" or entry.source_hub != ctx.store.hub_id:
        return []
    supported = ("finding", "decision", "thread", "open_question", "hypothesis", "objective", "communication_strategy")
    if entry.entry_type not in (supported if enterprise else ("finding", "decision")):
        return []
    event_base = dict(protocol=1, **route, page=entry.entry_id)
    reader = eligibility_for_statement if entry.entry_type == "decision" else eligibility_for_finding
    if enterprise:
        from opal.distributed.federation_publication import eligibility
        decision = eligibility(ctx, entry, destination)
    else:
        decision = reader(ctx, entry.source_user, entry.entry_id, destination)
    if entry.metadata.get("revoked") or entry.metadata.get("release_eligible") is False:
        from opal.distributed.release_basis import Eligibility
        decision = Eligibility(False, "revoked")
    if not enterprise and not decision.eligible and prior and entry.metadata.get("imported_execution_sha256"):
        from opal.distributed.trial_edition import retention_after_method_retirement
        if retention_after_method_retirement(ctx, entry, destination, prior):
            review = _review_state(ctx, entry)
            if not prior.get("basis_changed"):
                return [dict(event=dict(**event_base, version=prior["version"], kind="qualified", review=review, reason="basis_changed"))]
            if prior.get("review") != review:
                return [dict(event=dict(**event_base, version=prior["version"], kind="qualified", review=review, reason="review_updated"))]
            return []
    if not decision.eligible:
        if not prior:
            return []
        if enterprise and decision.reason in ('changed_release_decision', 'unconfirmed_method_predecessor'):
            from opal.distributed.federation_publication import awaiting_method_correction
            if awaiting_method_correction(ctx, entry, destination, prior):
                if prior.get('basis_changed'):
                    return []
                return [dict(event=dict(**event_base, version=prior['version'], kind='qualified',
                                        review='approved', reason='basis_changed'))]
        return [dict(event=dict(**event_base, version=prior["version"], kind="withdrawn", reason="revoked"))]
    saved = json.loads(decision.decision_path.read_bytes())
    raw = saved["edition_utf8"].encode()
    require(saved["record"] == entry.entry_id and saved["destination"] == destination
            and saved["eligible"] is True and saved["policy"] == digest(canonical(policy))
            and digest(raw) == saved["edition_sha256"] == decision.digest, "edition_changed")
    record = parse(raw, MAX_BODY)
    expected_type = "question" if enterprise and entry.entry_type in ("thread", "open_question") else entry.entry_type
    if record.get("type") != expected_type:
        return []
    version = decision.digest
    review = "approved" if enterprise else _review_state(ctx, entry)
    if prior and prior["version"] == version:
        from opal.knowledge.scientific_premises import premise_state
        if enterprise and 'federation_feature_report' in entry.metadata and not prior.get('basis_changed'):
            from opal.distributed.federation_feature_reports import corrected_feature_method
            if corrected_feature_method(ctx, entry):
                return [dict(event=dict(**event_base, version=version, kind='qualified', review=review, reason='basis_changed'))]
        if (prior.get("network") == route["network"] and prior.get("local_version") == effective_version(entry)
                and not prior.get("basis_changed") and premise_state(ctx.store).is_affected(entry.entry_id)):
            return [dict(event=dict(**event_base, version=version, kind="qualified", review=review, reason="basis_changed"))]
        if prior.get("review") == review:
            return []
        return [dict(event=dict(**event_base, version=version, kind="qualified", review=review, reason="review_updated"))]
    event = dict(**event_base, version=version, kind="page", review=review,
                 file_hashes=record["file_hashes"], links=record["links"], deps=record["deps"])
    body(raw, event)
    items = [dict(event=event, body_b64=base64.b64encode(raw).decode())]
    if prior:
        replacement = {key: event[key] for key in ("site", "workspace", "page", "version")}
        items.append(dict(event=dict(**event_base, version=prior["version"], kind="superseded", replacement=replacement)))
    return items


def _state_path(root, page):
    return root / (digest(page.encode()) + ".json")


def _current_items(ctx, destination, route, change, prior):
    entry = ctx.store.get_entry(change["entry_id"])
    intent = entry.metadata.get("replacement_intent")
    if isinstance(intent, dict):
        old_id = intent.get("target_id")
        if isinstance(old_id, str):
            old_path = _state_path(_root(ctx, destination, route), old_id)
            if old_path.exists():
                old = json.loads(old_path.read_bytes())
                if old["kind"] not in ("superseded", "withdrawn"):
                    # The old record's authoritative transition owns the pair.
                    return []
    items = _edition_items(ctx, destination, route, change, prior)
    new_id = entry.metadata.get("replaced_by")
    if not (prior and new_id and items and items[0]["event"]["kind"] == "withdrawn"):
        return items
    new = ctx.store.get_entry(new_id)
    if not ctx.store.exact_finding_replacement(entry, new):
        return items
    replacement = _edition_items(ctx, destination, route, {"entry_id":new_id}, None)
    if not replacement or replacement[0]["event"]["kind"] != "page":
        return items
    event = replacement[0]["event"]
    address = {key:event[key] for key in ("site", "workspace", "page", "version")}
    notice = dict(event=dict(protocol=1, **route, page=entry.entry_id, version=prior["version"],
                             kind="superseded", replacement=address))
    return [*replacement, notice]


def _verify_proposal(proposal, route, publication, items):
    require(proposal["publication_id"] == publication and all(proposal[key] == val for key, val in route.items()),
            "wrong_publication_binding")
    required = ("publication_id", "network", "site", "workspace", "commit", "parent", "events_b64", "body_sha256s")
    require(digest(canonical({key: proposal[key] for key in required})) == proposal["approval_sha256"],
            "unbound_proposal")
    require(len(items) == len(proposal["events_b64"]) == len(proposal["body_sha256s"]), "wrong_event_count")
    for position, item in enumerate(items):
        sequence = proposal["seq"] + position
        raw = base64.b64decode(proposal["events_b64"][position], validate=True)
        event = announcement(raw, sequence=sequence, **route)
        require(event == dict(**item["event"], seq=sequence), "event_changed")
        expected_hash = digest(base64.b64decode(item["body_b64"])) if "body_b64" in item else None
        require(expected_hash == proposal["body_sha256s"][position], "body_changed")


def _local_versions(ctx, items):
    return {item["event"]["page"]: effective_version(ctx.store.get_entry(item["event"]["page"]))
            for item in items if item["event"]["kind"] == "page"}


def _save_confirmation(ctx, path, items, reply, versions, binding=None):
    if binding:
        from opal.distributed.federation_publication import save_confirmed_source
        save_confirmed_source(ctx, binding, items, reply)
    seen = set()
    for offset, item in enumerate(items):
        event = item["event"]
        page = event["page"]
        if not binding and event["kind"] in ("superseded", "withdrawn", "qualified"):
            from opal.distributed.relay_premises import record_notice
            record_notice(ctx, dict(event, seq=reply["seq"] + offset))
        if page in seen:
            continue  # A same-page old-version notice follows its new active edition.
        seen.add(page)
        target = _state_path(path.parent, page)
        state = json.loads(target.read_bytes()) if target.exists() else {}
        state.update(version=event["version"], commit=reply["commit"], seq=reply["seq"] + offset, kind=event["kind"])
        state["network"] = event["network"]
        if event["kind"] == "page":
            state["local_version"] = versions.get(page)
            state["basis_changed"] = False
        if event.get("reason") == "basis_changed":
            state["basis_changed"] = True
        state["address"] = {key: event[key] for key in ("site", "workspace", "page", "version")}
        if "review" in event:
            state["review"] = event["review"]
        atomic_write(target, canonical(state))


def confirmed_local_releases(ctx, destination, route):
    """Read only active local page addresses with a confirmed remote publication receipt."""
    path = _root(ctx, destination, route)
    found = []
    for file in path.glob("*.json"):
        if file.name == "cursor.json":
            continue
        state = json.loads(file.read_bytes())
        ref = state.get("address", {})
        if (state.get("commit") and state["kind"] not in ("withdrawn", "superseded")
                and ref.get("site") == route["site"] and ref.get("workspace") == route["workspace"]
                and file.stem == digest(ref["page"].encode())):
            found.append(ref)
    return found


def _recover_proposal(ctx, pending_path, state_path, client):
    pending = json.loads(pending_path.read_bytes())
    reply = client.request("publish", dict(action="cancel", publication_id=pending["publication_id"]))
    require(reply.get("publication_id") == pending["publication_id"], "unknown_attempt")
    if reply.get("status") == "confirmed":
        require(reply.get("commit") == pending["commit"] and reply.get("seq") == pending["seq"], "unknown_attempt")
        _save_confirmation(ctx, state_path, pending["items"], reply, pending.get("local_versions", {}), pending.get("binding"))
    else:
        require(reply.get("status") == "held", "unconfirmed_cancellation")
    pending_path.unlink()


def _process_change(ctx, destination, route, root, change, client):
    key = change["entry_id"]
    if hasattr(client, 'bind_reviewers'):
        client.bind_reviewers([])
    state_path = root / (digest(key.encode()) + ".json")
    pending_path = state_path.with_suffix(".pending")
    if pending_path.exists():
        _recover_proposal(ctx, pending_path, state_path, client)
    previous = json.loads(state_path.read_bytes()) if state_path.exists() else None
    prior = previous if previous and previous["kind"] not in ("withdrawn", "superseded") else None
    items = _current_items(ctx, destination, route, change, prior)
    if not items:
        return
    # A renewed publication of a withdrawn edition is distinct from its first
    # appearance. Each retry still names the same most recent confirmed commit.
    versions = _local_versions(ctx, items)
    publication = "release-" + digest(canonical([destination, route, previous, items, versions]))
    if hasattr(client, 'bind_reviewers'):
        client.bind_reviewers(items)
    binding = client.confirmation_basis(items) if hasattr(client, "confirmation_basis") else None
    proposal = client.request("publish", dict(action="prepare", publication_id=publication, items=items))
    if proposal.get("status") == "confirmed":
        _save_confirmation(ctx, state_path, items, proposal, versions, binding)
        return
    require(proposal.get("status") == "prepared", "unconfirmed_preparation")
    _verify_proposal(proposal, route, publication, items)
    with client.approval_lock() if hasattr(client, 'approval_lock') else nullcontext():
        if _current_items(ctx, destination, route, change, prior) != items or _local_versions(ctx, items) != versions:
            if hasattr(client, 'bind_reviewers'):
                client.bind_reviewers([])
            client.request("publish", dict(action="cancel", publication_id=publication))
            return
        atomic_write(pending_path, canonical(dict(publication_id=publication, commit=proposal["commit"],
                                                  seq=proposal["seq"], previous=previous, items=items, local_versions=versions, binding=binding)))
        confirmed = client.request("publish", dict(action="push", publication_id=publication, ticket=proposal["ticket"],
                                                   approval_sha256=proposal["approval_sha256"]))
        require(confirmed.get("status") == "confirmed" and confirmed.get("publication_id") == publication
                and confirmed.get("commit") == proposal["commit"] and confirmed.get("seq") == proposal["seq"],
                "unconfirmed_push")
    _save_confirmation(ctx, state_path, items, confirmed, versions, binding)
    pending_path.unlink()


def publish_workspace_changes(ctx, *, client=None, limit=8):
    """Drain a bounded batch of eligible editions, retaining a pending position after transport failure."""
    try:
        config = ctx.store.current_browser_config()
    except (AttributeError, LookupError, OSError, ValueError):
        return
    destinations = configured_destinations(config)
    if any("federation_feed" in policy for policy in destinations.values()):
        from opal.distributed.federation_release_sources import materialize_directions
        from opal.distributed.federation_method_documents import materialize_methods
        from opal.distributed.federation_feature_reports import materialize_reports
        with ctx.store.locked():
            materialize_directions(ctx)
            materialize_methods(ctx)
            materialize_reports(ctx)
    for destination, policy in destinations.items():
        active_client = client
        if "federation_feed" in policy:
            from opal.distributed.federation_publication import RegistryPublisher
            try:
                active_client = RegistryPublisher(ctx, destination, policy)
                route = active_client.route
            except (OSError, TransportError, ValueError, TypeError, KeyError):
                continue
        else:
            route = _route(ctx, policy)
        if not route:
            continue
        with ctx.store.locked():
            from opal.distributed.origin_method import persist_origin_method
            specs = policy.get("origin_methods", [])
            if isinstance(specs, list) and len(specs) <= 32:
                for spec in specs:
                    if isinstance(spec, dict) and "replaces" not in spec:
                        try:
                            persist_origin_method(ctx, destination, spec)
                        except (KeyError, TypeError, ValueError, RuntimeError, OSError):
                            continue
            root = _root(ctx, destination, route)
            cursor_path = root / "cursor.json"
            cursor = json.loads(cursor_path.read_bytes()) if cursor_path.exists() else {}
            try:
                policy_hash = digest(canonical(policy))
            except (TypeError, ValueError):
                continue
            after = cursor["after"] if cursor.get("policy") == policy_hash else 0
            if after >= ctx.store.change_frontier():
                # File access, content and reviewer roles can change outside the store.
                after = 0
            # A changed premise journals its own source. Revisit already published dependents separately.
            from opal.knowledge.scientific_premises import premise_state
            remaining = limit
            for key in sorted(premise_state(ctx.store).affected):
                receipt = _state_path(root, key)
                if not receipt.is_file():
                    continue
                confirmed = json.loads(receipt.read_bytes())
                if confirmed.get("basis_changed") or confirmed["kind"] in ("withdrawn", "superseded"):
                    continue
                try:
                    _process_change(ctx, destination, route, root, {"entry_id": key}, active_client or TransportClient())
                except ReleaseInputUnavailable:
                    pass
                except (OSError, TransportError, ValueError, TypeError, KeyError):
                    break
                remaining -= 1
                if remaining == 0:
                    break
            for change in ctx.store.read_changes(after, limit=limit):
                try:
                    _process_change(ctx, destination, route, root, change, active_client or TransportClient())
                except ReleaseInputUnavailable:
                    # The bounded scan revisits this record. Other origins may have current evidence.
                    pass
                except (OSError, TransportError, ValueError, TypeError, KeyError):
                    break
                atomic_write(cursor_path, canonical(dict(after=change["sequence"], policy=policy_hash)))
