"""Identify local scientific versions and ordered transitions for release reconciliation.

Each changed JSONL row carries its own private change history. A disposable index
orders these receipts across rows. Semantic versions cover the effective scientific
statement, cited basis and attribution. Review, access and lifecycle have separate
effects, so a review alone cannot invalidate a scientific dependency.
Use effective_version on a local Entry and KnowledgeStore.read_changes to resume a scan.
"""

import hashlib
import json

# Only scientific fields belong in a version used for premise invalidation. An
# unrecognized metadata edit still produces a reconciliation event and state digest.
_SCIENCE = ("title", "summary_text", "tldr", "method", "result", "condition", "conditions",
            "rationale", "audience", "decision_state", "decision_status", "decision", "resolved", "resolution_kind",
            "limits", "limitations", "objective", "communication_strategy", "intended_people", "parameters", "procedure", "inputs", "dependencies", "citations",
            "predicate", "source_id", "target_id", "browser_report", "browser_calculations",
            "browser_files", "thread_state")
_ATTRIBUTION = ("system_generated", "producer", "requested_by", "requester", "derived_from_user")
_PROTECTED = "_local_changes"


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _metadata(record):
    value = record.get("metadata")
    return value if isinstance(value, dict) else {}


def disclosure_intact(record):
    """Check planning access dependencies against the last primary write, including after a restore.

    The dependency list is immutable. Its absence can itself indicate damage,
    so check its possible producers even when that field is missing.
    """
    metadata = _metadata(record)
    history = record.get(_PROTECTED, ())
    operation = str(metadata.get("publication_operation", ""))
    planning = ("planning_exposure_ids" in metadata
                or operation.startswith(("mycelium-plan:", "mycelium-model:question:v1:")))
    if not planning:
        if not history or record["entry_type"] not in {"task", "decision", "open_question", "relationship"}:
            return True
        if operation:
            return True
    state = {key: value for key, value in record.items() if key != _PROTECTED}
    return bool(history and history[-1].get("after_state") == _digest(state))


def _fields(metadata, keys):
    return {key: metadata[key] for key in keys if key in metadata}


def _statement(record):
    from opal.knowledge.knowledge_store import current_plan, revised_text

    metadata = _metadata(record)
    kind = record["entry_type"]
    wording = revised_text(kind, metadata) or metadata.get("effective_text") or record["content"]
    state = dict(type=kind, text=wording, plan=current_plan(kind, metadata),
                 content=record["content"], cited=record["derived_from"],
                 science=_fields(metadata, _SCIENCE))
    if kind == "decision" and "status" in metadata:
        state["status"] = metadata["status"]
    if metadata.get("resolved_by_session_id"):
        state["resolved"] = True
    history = metadata.get("browser_history")
    if history and isinstance(history, list) and isinstance(history[-1], dict):
        if history[-1].get("evidence"):
            state["revision_basis"] = history[-1]["evidence"]
    return state


def _version(record):
    origin = [record["source_hub"], record["entry_id"], record["source_user"],
              _fields(_metadata(record), _ATTRIBUTION)]
    return "lv1:" + _digest([origin, _statement(record)])


def effective_version(entry):
    """Identify the entry's effective local scientific statement independently of review."""
    return _version(entry.to_dict())


def _local_review(metadata):
    if metadata.get("pending_review"):
        return "pending"
    return "approved" if metadata.get("reviewed_by") else "unreviewed"


def latest_exact_review(events):
    """Read protected changes newest first, stopping where earlier clearance lost effect."""
    for event in events:
        action = event.get("action", {})
        if (action.get("kind") in {"finding.review", "review_entry"} and action.get("actor")
                and action.get("version") == event["effective_version"]):
            return action
        if set(event["effects"]) & {"scientific", "attribution", "review", "eligibility", "staleness"}:
            break
    return None


def _effects(before, after):
    old = _metadata(before)
    new = _metadata(after)
    effects = []
    if _statement(before) != _statement(after):
        effects.append("decision" if after["entry_type"] == "decision" else "scientific")
    if before["source_user"] != after["source_user"] or _fields(old, _ATTRIBUTION) != _fields(new, _ATTRIBUTION):
        effects.append("attribution")
    if before["stale"] != after["stale"]:
        effects.append("staleness")
    if before["share_scope"] != after["share_scope"] or any(
        old.get(key) != new.get(key) for key in ("revoked", "release_eligible", "release_eligibility")
    ):
        effects.append("eligibility")
    if _local_review(old) != _local_review(new) or old.get("reviewed_by") != new.get("reviewed_by"):
        effects.append("review")
    if any(old.get(key) != new.get(key) for key in ("qualified", "qualification", "basis_changed")):
        effects.append("qualification")
    status_keys = ("investigation_status", "pollination_status", "delivery_status", "germination_status",
                   "resolved_by_session_id", "resolution_kind")
    if any(old.get(key) != new.get(key) for key in status_keys):
        effects.append("lifecycle")
    return effects or ["metadata"]


def _relation(record, index):
    from opal.knowledge.knowledge_store import Entry

    metadata = _metadata(record)
    if record["entry_type"] != "relationship" or metadata.get("predicate") not in ("refines", "challenges", "supports"):
        return None
    relation = _fields(metadata, ("predicate", "source_id", "target_id", "target_token"))
    for end in ("target", "source"):
        key = relation.get(end + "_id")
        rows = index.rows("id=?", (key,)) if isinstance(key, str) else []
        if rows:
            endpoint = Entry.from_dict(index.read(rows)[0])
            relation[end + "_version"] = effective_version(endpoint)
    return relation


def _record_relation_change(event, before, after, history, index):
    if after["entry_type"] != "relationship":
        return
    if before and not set(event["effects"]) & {"scientific", "attribution", "staleness", "eligibility"}:
        return
    previous = next((item["relation"] for item in reversed(history) if "relation" in item), None)
    if before and previous is None:
        previous = _relation(before, index)
    current = _relation(after, index)
    if not current and not previous:
        return
    if current and previous:
        for end in ("target", "source"):
            if current.get(end + "_id") == previous.get(end + "_id"):
                current[end + "_version"] = previous.get(end + "_version")
    predicate = (current or previous)["predicate"]
    event["effects"].append("support" if predicate == "supports" else "qualification")
    event["relation"] = current
    if previous:
        event["previous_relation"] = previous


def _apply_version_change(before, after, previous_version, version, context):
    old = _metadata(before)
    metadata = _metadata(after)
    # Browser commands freeze a unique revision in their write plan. Direct
    # writers also need an edit token change when they alter scientific fields
    # absent from the original browser representation (for example a method).
    marker = old.get("local_scientific_revision")
    if marker is None:
        metadata.pop("local_scientific_revision", None)
    else:
        metadata["local_scientific_revision"] = marker
    if version == previous_version:
        return
    if (context or {}).get("kind") not in {"revise", "decision.revise", "decision.resolve"}:
        metadata["local_scientific_revision"] = version
    if after["entry_type"] == "finding" and old.get("reviewed_by"):
        metadata["pending_review"] = True
        for key in ("reviewed_by", "reviewed_at", "review_note"):
            metadata.pop(key, None)


def journal_record(after, prior, index, *, context=None):
    """Stamp one primary write while the caller owns the workspace writer lease."""
    from opal.knowledge.knowledge_store import Entry

    history = list(prior.get(_PROTECTED, ())) if prior else []
    before = Entry.from_dict(prior).to_dict() if prior else None
    previous_version = _version(before) if before else None
    version = _version(after)
    if before:
        _apply_version_change(before, after, previous_version, version, context)
    else:
        _metadata(after).pop("local_scientific_revision", None)
    if before == after and not context:
        return {**after, _PROTECTED: history} if history else after
    seq = index.connection.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM local_changes").fetchone()[0]
    new = _metadata(after)
    effects = _effects(before, after) if before else ["created"]
    event = dict(sequence=seq, entry_id=after["entry_id"], entry_type=after["entry_type"],
                 previous_version=previous_version, effective_version=version,
                 before_state=_digest(before) if before else None, after_state=_digest(after),
                 effects=effects, stale=after["stale"], revoked=bool(new.get("revoked")),
                 review=_local_review(new), share_scope=after["share_scope"])
    if "eligibility" in effects:
        event["eligibility"] = _fields(new, ("revoked", "release_eligible", "release_eligibility"))
    if "qualification" in effects:
        event["qualification"] = _fields(new, ("qualified", "qualification", "basis_changed"))
    if "attribution" in effects:
        event["previous_author"] = {"source_user": before["source_user"], **_fields(_metadata(before), _ATTRIBUTION)}
        event["author"] = {"source_user": after["source_user"], **_fields(new, _ATTRIBUTION)}
    if "decision" in effects:
        event["decision_state"] = new.get("decision_state", new.get("status"))
    if "lifecycle" in effects:
        event["status"] = _fields(new, ("investigation_status", "pollination_status", "delivery_status",
                                        "germination_status", "resolved_by_session_id", "resolution_kind"))
        event["finding_id"] = new.get("investigation_finding_id")
    if previous_version != version and after["entry_type"] != "relationship":
        from opal.knowledge.scientific_premises import pin_citations
        event["cited_versions"] = pin_citations(after, index)
    _record_relation_change(event, before, after, history, index)
    if context:
        event["action"] = context
        effects.append(context["kind"])
    history.append(event)
    if after["entry_type"] == "finding" and not new.get("pending_review"):
        event["review"] = "approved" if latest_exact_review(reversed(history)) else "unreviewed"
    return {**after, _PROTECTED: history}


def reviewer_authorized(config, viewer):
    """Return whether local configuration grants this member exact finding review authority."""
    users = getattr(config, "users", None)
    user = users.get(viewer) if isinstance(users, dict) else None
    return isinstance(user, dict) and user.get("can_review_findings") is True


def generated_finding(entry):
    m = entry.metadata
    return bool(m.get("system_generated") or m.get("producer") in ("agent", "investigator")
                or entry.source_user == "system")


def can_clear_finding(store, config, viewer, entry):
    """Allow an exact local review even after a member acknowledged a generated finding."""
    if (entry.entry_type != "finding" or entry.stale or entry.metadata.get("revoked")
            or entry.metadata.get("replaced_by") or entry.source_hub != store.hub_id
            or entry.source_user == "remote_import" or "remote" in entry.metadata or entry.metadata.get("federation_private_reply")
            or not reviewer_authorized(config, viewer)):
        return False
    if entry.metadata.get("pending_review"):
        return True
    if not generated_finding(entry) or not entry.metadata.get("reviewed_by"):
        return False
    clearance = store.current_finding_review(entry.entry_id)
    return clearance is None or not reviewer_authorized(config, clearance["actor"])


def finding_beneficiary(entry):
    """Return the named consumer of the result, retaining the existing producer conventions."""
    for key in ("derived_from_user", "requested_by", "requester"):
        name = entry.metadata.get(key)
        if isinstance(name, str) and name and name != "system":
            return name
    if entry.metadata.get("system_generated") and entry.source_user != "system":
        return entry.source_user
    return None


def replacement_authority(store, config, viewer, entry):
    """Return the actor's authority for this current, locally produced finding."""
    if (entry.entry_type != "finding" or entry.stale or entry.metadata.get("revoked")
            or entry.metadata.get("replaced_by") or entry.source_hub != store.hub_id
            or entry.source_user == "remote_import" or "remote" in entry.metadata or entry.metadata.get("federation_private_reply")):
        return None
    if not generated_finding(entry):
        return "author" if entry.source_user == viewer else None
    if finding_beneficiary(entry) == viewer:
        return "beneficiary"
    if not reviewer_authorized(config, viewer) or entry.metadata.get("pending_review"):
        return None
    clearance = store.current_finding_review(entry.entry_id)
    if clearance and clearance["actor"] == viewer and clearance["version"] == effective_version(entry):
        return "reviewer"
    return None
