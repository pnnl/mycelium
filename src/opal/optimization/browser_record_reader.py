"""Build a versioned browser representation of one authorized scientific record.

The reader keeps effective wording, attribution, supporting evidence and qualifications together.
Token inputs use complete authoritative values, independent of presentation limits.
Start with record_token, view_token and project_record.
"""

import hashlib
import json
import re

from opal.knowledge.authoritative_changes import can_clear_finding, effective_version, replacement_authority
from opal.knowledge.knowledge_store import current_plan, revised_text
from opal.networking.pollinate_batch import ELIGIBLE_ENTRY_TYPES

RECORD_TYPES = ELIGIBLE_ENTRY_TYPES | {"concept", "decision", "thread", "experiment_proposal", "objective", "communication_strategy"}
PREVIEW = 500
DECISION_FIELDS = ("audience", "condition", "conditions", "rationale", "decision_state", "status",
                   "decision", "decision_version", "limitations", "intended_people", "replaces_version", "decision_status", "effective_text", "resolved")


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def wording(entry):
    metadata = entry.metadata
    if entry.entry_type == "thread":
        return str(metadata.get("thread_state", {}).get("synthesis", ""))
    if entry.entry_type == "decision":
        return str(metadata.get("effective_text") or entry.content)
    return str(revised_text(entry.entry_type, metadata) or entry.content)


def record_token(workspace_id, entry, *, pending_review=None):
    """Identify the effective version of an entry at its source workspace."""
    m = entry.metadata
    return "r1:" + digest({
        "source_hub": entry.source_hub, "workspace_id": workspace_id, "id": entry.entry_id,
        "type": entry.entry_type, "author": entry.source_user, "content": entry.content,
        **({"scientific_revision": m["local_scientific_revision"]} if "local_scientific_revision" in m else {}),
        "scope": entry.share_scope, "stale": entry.stale, "text": wording(entry),
        "plan": current_plan(entry.entry_type, m), "revision": m.get("browser_revision"),
        "pending_review": bool(m.get("pending_review")) if pending_review is None else pending_review,
        "decision": {k: m[k] for k in DECISION_FIELDS if k in m} if entry.entry_type == "decision" else None,
    })


def view_token(token, qualifications):
    """Identify the displayed claim and effective versions of every qualifying source and link."""
    links = sorted((q["relationship_id"], q["relation_token"], q["relation"], q["id"], q["record_token"], q["needs_reassessment"])
                   for q in qualifications)
    return "v1:" + digest([token, links])


def agent_generated(entry):
    """Identify agent-authored records, including results stored under their human requester's ID."""
    return bool(entry.metadata.get("system_generated") or entry.metadata.get("producer") in {"agent", "investigator"}
                or entry.source_user in {"system", "agent"})


def project_record(snapshot, entry):
    m = entry.metadata
    text = wording(entry)
    generated = agent_generated(entry)
    pending = snapshot.pending_review(entry)
    token = record_token(snapshot.workspace_id, entry, pending_review=pending)
    qualifications = []
    evidence = []
    targets = [entry.entry_id]
    if entry.entry_type == "thread":
        targets.extend(snapshot.material(entry))
    edges = [edge for target in dict.fromkeys(targets) for edge in snapshot.incoming.get(target, ())]
    for edge in reversed(edges):
        source = snapshot.records.get(edge["source_id"])
        if not source or source.stale:
            continue
        source_token = record_token(snapshot.workspace_id, source, pending_review=snapshot.pending_review(source))
        if edge["predicate"] in {"challenges", "refines"}:
            relation = snapshot.all[edge["entry_id"]]
            relation_version = record_token(snapshot.workspace_id, relation)
            qualifications.append(dict(
                id=source.entry_id, source_id=source.entry_id, target_id=edge["target_id"], record_token=source_token,
                relationship_id=relation.entry_id, relationship_token=relation_version, relation_token=relation_version,
                relation=edge["predicate"], text=wording(source), rationale=edge["rationale"], target_token=edge["target_token"],
                needs_reassessment=edge["needs_reassessment"],
                pending_review=bool(relation.metadata.get("pending_review") or snapshot.pending_review(source))))
        elif edge["predicate"] == "supports" and edge["target_id"] == entry.entry_id:
            evidence.append(dict(id=source.entry_id, role="supports", label="Supporting record", record_token=source_token))
    authored = {ref["id"]: ref for ref in m.get("authored_sources", ())} if entry.entry_type == "thread" else {}
    for i in entry.derived_from:
        source = snapshot.records.get(i)
        if source:
            ref = authored.get(i)
            role = ref["relation"] if ref else "cited"
            label = f'{source.source_user} · {role}' if ref else "Cited record"
            evidence.append(dict(id=i, role=role, label=label,
                                 record_token=record_token(snapshot.workspace_id, source,
                                                           pending_review=snapshot.pending_review(source))))
    history = m.get("browser_history") or []
    if history:
        for ref in history[-1].get("evidence", []):
            source = snapshot.records.get(ref.get("id"))
            if source:
                current_version = record_token(snapshot.workspace_id, source, pending_review=snapshot.pending_review(source))
                evidence.append(dict(id=source.entry_id, role="revision_basis", label="Evidence for this revision",
                                     cited_token=ref.get("record_token"), record_token=current_version,
                                     needs_reassessment=current_version != ref.get("record_token")))
    permissions = [] if entry.stale else ["contribute", "investigate"]
    if entry.source_user == snapshot.viewer and not generated and not entry.stale:
        if entry.entry_type in {"hypothesis", "open_question"}:
            permissions.append("revise")
        if entry.entry_type == "decision" and m.get("decision_state") not in ("resolved", "reversed"):
            permissions.extend(["decision.revise", "decision.resolve", "decision.respond"])
    requester = m.get("requested_by") or m.get("requester")
    if generated and m.get("system_generated") and not requester and entry.source_user != "system":
        requester = entry.source_user
    state = m.get("thread_state", {})
    title = str(state.get("title") or m.get("title") or entry.entry_type.replace("_", " ").title())
    record = dict(id=entry.entry_id, workspace_id=snapshot.workspace_id, source_hub=entry.source_hub,
                  type=entry.entry_type, title=title, text=text, plan=current_plan(entry.entry_type, m),
                  revised=bool(revised_text(entry.entry_type, m)), scope=entry.share_scope, stale=entry.stale,
                  pending_review=pending, updated_at=m.get("browser_updated_at") or entry.timestamp, record_token=token,
                  view_token=view_token(token, qualifications), qualifications=qualifications, evidence=evidence,
                  permissions=permissions, artifacts=[],
                  authorship=dict(author_id=entry.source_user, producer="agent" if generated else "member",
                                  requested_by=requester if generated else None))
    record.update(snapshot.premises.qualification(entry.entry_id, snapshot.viewer))
    if entry.entry_type == "thread":
        for i in snapshot.material(entry):
            if i in snapshot.records:
                evidence.append(dict(id=i, role="material", label="Material member",
                                     record_token=record_token(snapshot.workspace_id, snapshot.records[i],
                                                               pending_review=snapshot.pending_review(snapshot.records[i]))))
    if entry.source_user == "remote_import":
        from opal.distributed.relay_import import mirror_origin
        origin = mirror_origin(entry)
        if origin:
            record["origin"] = origin
            record["authorship"] = dict(author_id=origin["author"], site=origin["site"],
                                        producer="remote", requested_by=None)
    if m.get('federation_edition'):
        record['edition'] = m['federation_edition']
        if isinstance(m.get('method'), dict):
            record['edition_kind'] = 'method'
        if entry.entry_type in ('objective', 'communication_strategy'):
            record[entry.entry_type] = m.get(entry.entry_type)
        if entry.entry_type == 'finding':
            from opal.distributed.federation_science import measurement_basis
            record['measurement_basis'] = measurement_basis(snapshot.ctx.store, entry, snapshot.viewer)
    if m.get('federation_private_reply'):
        record['authorship'] = dict(author_id=m['author'], producer='remote', site=m['method_edition'][1],
                                    requested_by=entry.source_user)
        record['method_edition'] = m['method_edition']
        record['edition_status'] = m.get('edition_status')
        record['limitation'] = m['limitation']
        if entry.derived_from:
            trigger, method = entry.derived_from[0], entry.derived_from[-1]
            if trigger in snapshot.records:
                record['claim_record_id'] = trigger
            if method in snapshot.records:
                record['method_record_id'] = method
    if entry.entry_type == "finding" and not entry.stale and m.get("browser_result"):
        from opal.knowledge.browser_artifacts import browser_artifact
        try:
            _, media_type, _ = browser_artifact(snapshot.ctx, snapshot.viewer, entry.entry_id, "notebook")
        except KeyError:
            pass
        else:
            record["artifacts"] = [dict(id="notebook", label="Investigation notebook", media_type=media_type)]
    if entry.entry_type == "decision":
        record["decision"] = {k: m[k] for k in DECISION_FIELDS if k in m}
        record["decision"]["state"] = m.get("decision_state")
        if history and history[-1].get("action") == "decision.respond":
            from opal.optimization.browser_feed import response_row
            record["latest_response"] = response_row(snapshot, entry, history[-1])
    if isinstance(m.get("browser_contribution"), dict):
        record["reason"] = m["browser_contribution"].get("reason")
    if entry.entry_type == "finding":
        record["effective_version"] = effective_version(entry)
        config = snapshot.ctx.project_config
        if replacement_authority(snapshot.ctx.store, config, snapshot.viewer, entry):
            permissions.append("finding.replace")
        if can_clear_finding(snapshot.ctx.store, config, snapshot.viewer, entry):
            permissions.append("finding.review")
        record["checked_inputs"] = checked_inputs(snapshot, entry)
    if getattr(snapshot, "science", False):
        from opal.optimization.science_demo_source import EVIDENCE_TITLES
        if entry.entry_id in EVIDENCE_TITLES:
            record["title"] = EVIDENCE_TITLES[entry.entry_id]
            record["permissions"] = ["contribute"] if entry.entry_type != "dataset" and not entry.stale else []
    return record


def bounded_claim(record, *, detail=False):
    """Withhold the entire proposition if its condition or qualification could be lost in a preview."""
    limit = 48000 if detail else PREVIEW
    texts = [record["text"], record["plan"], record["title"]]
    for q in record["qualifications"]:
        texts.extend([q["text"], q["rationale"]])
    if all(len(t or "") <= limit for t in texts) and len(json.dumps(record).encode()) <= 55000:
        return record
    return dict(id=record["id"], type=record["type"], title="Full record",
                text="", incomplete=True, detail_id=record["id"], permissions=[],
                pending_review=record["pending_review"], qualifications=[], evidence=[],
                **({"basis_changed": True} if record.get("basis_changed") else {}))


def checked_inputs(snapshot, entry):
    """Only a result publisher's successful file computations attest the input version."""
    m = entry.metadata
    operation = str(m.get("publication_operation", ""))
    if (not operation.startswith("browser-result:") or m.get("publication_output") != "finding"
            or entry.entry_id != snapshot.ctx.store.publication_entry_id(operation, "finding", source_user=entry.source_user)):
        return []
    versions = {(f.get("id"), f.get("sha256")) for f in m.get("browser_files", []) if f.get("computed") is True}
    if not versions and m.get("browser_result"):
        # This publication format retains executed hashes in the verified notebook.
        from opal.knowledge.browser_artifacts import browser_artifact
        try:
            body, _, _ = browser_artifact(snapshot.ctx, snapshot.viewer, entry.entry_id, "notebook")
            for cell in json.loads(body).get("cells", []):
                if cell.get("cell_type") != "code" or cell.get("metadata", {}).get("opal", {}).get("tool") != "table_summary":
                    continue
                for output in cell.get("outputs", []):
                    data = output.get("data", {}).get("application/json")
                    if isinstance(data, dict) and "value" in data and "error" not in data:
                        versions.add((data.get("input_id"), data.get("sha256")))
        except (KeyError, ValueError, TypeError, OSError):
            return []
    valid = [(i, h) for i,h in versions if isinstance(i, str) and isinstance(h, str)
             and re.fullmatch("[0-9a-f]{64}", h)]
    return [dict(id=i, sha256=h) for i,h in sorted(valid)]


def record_part(viewer, record, cursor):
    """Page the complete qualified record without representing an excerpt as the whole proposition."""
    # A quoted JSON string can expand to twelve bytes per Unicode character. This
    # page size keeps the serialized excerpt and its envelope comfortably below 64 KiB.
    chunk_size = 3800
    fields = [("text", record["text"]), ("plan", record["plan"])]
    for qualifier in record["qualifications"]:
        fields.append(("qualification/" + qualifier["relationship_id"], qualifier["text"]))
        fields.append(("rationale/" + qualifier["relationship_id"], qualifier["rationale"]))
    for name in ("title", "decision", "evidence", "artifacts", "checked_inputs", "reason", "reasons", "latest_response"):
        if record.get(name):
            value = record[name]
            fields.append((name, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)))
    token = digest([viewer, record])
    page = 0
    if cursor:
        head, sep, index = cursor.partition(".")
        if head != token or not sep or not index.isascii() or not index.isdigit() or len(index) > 10:
            raise KeyError("not_found")
        page = int(index)
    parts = [(name, value, offset) for name, value in fields for offset in range(0, len(value), chunk_size)]
    if page >= len(parts):
        raise KeyError("not_found")
    name, value, offset = parts[page]
    next_id = f"part~{token}~{page+1}~{record['id']}" if page+1 < len(parts) else None
    item = dict(id=record["id"], type=record["type"], title="Qualified record excerpt", text="",
                incomplete=True, section=name, excerpt=value[offset:offset+chunk_size], offset=offset,
                section_complete=offset+chunk_size >= len(value), next_detail_id=next_id,
                detail_id=next_id, permissions=[], pending_review=record["pending_review"],
                **({"basis_changed": True} if record.get("basis_changed") else {}))
    return dict(record=item, coverage=dict(omitted=True, next_cursor=f"{token}.{page+1}" if next_id else None))
