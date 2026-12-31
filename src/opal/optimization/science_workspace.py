"""Present a research workspace edition and the decisions visitors make while exploring it.

Original study records retain their scientific authorship. Visitors share their own
versioned notes on those records in an isolated store. The decision owner's Feed
searches current, cited evidence against the analysis question. Start with scenario_for.
"""

import re

from opal.optimization.browser_command_validation import CommandError, digest
from opal.optimization.browser_reader import _Snapshot
from opal.optimization.browser_record_reader import record_token, wording
from opal.knowledge.network_context import ContextBudget, discover
from opal.optimization.science_demo_source import EVIDENCE_IDS, EVIDENCE_TITLES


CONTRIBUTOR = "demo-jeff"
OWNER = "demo-lummy"
ROLES = (CONTRIBUTOR, OWNER)
STUDY = "Yarrowia multi-omics"
QUESTION = "Should we pool sampling times when comparing treatment conditions?"
ANALYSIS = "Use the pooled treatment comparison as the starting point for analysis."
TIME_TERMS = re.compile(r"\b(?:timepoints?|time[ -]points?|growth[ /-]phase|pooled across time|sampling times?)\b", re.I)
TREATMENT_TERMS = re.compile(r"\b(?:conditions?|treatments?|control|oscillation|nitrogen)\b", re.I)
ORDER = ("proteomics_pca", "lipidomics_pca", "question", "lipid_comparison", "cross_omics_correlation",
         "hypothesis", "protein_comparison", "redox_finding", "enrichment")


def enabled(ctx):
    return getattr(ctx.project_config, "raw", {}).get("science_demo") is True


def seed_study_decision(ctx):
    """Install the editable local planning exercise without attributing it to a researcher."""
    if not enabled(ctx) or not set(ROLES).issubset(ctx.project_config.users):
        raise ValueError("The science demo needs its isolated member identities.")
    decision_id, = ctx.store.publish("science-demo:analysis-decision", [dict(
        output_id="decision", entry_type="decision", content=ANALYSIS, share_scope="workspace",
        metadata=dict(title=QUESTION, audience="workspace", decision_version=1, decision_state="active",
                      condition="Compare proteomics and lipidomics across sampling times.",
                      rationale="Starting position for the demo analysis decision."))], source_user=OWNER)
    from opal.optimization.science_demo_catalog import STUDY_OBJECTIVE, WORKSPACES
    from opal.knowledge.workspace_objectives import current_objectives
    with ctx.store.locked():
        decision = ctx.store.get_entry(decision_id)
        additions = {}
        if ctx.workspace_id == WORKSPACES[0] and "objective_id" not in decision.metadata:
            if any(o["id"] == STUDY_OBJECTIVE["id"] for o in current_objectives(ctx.store, ctx.workspace_id, OWNER)):
                additions["objective_id"] = STUDY_OBJECTIVE["id"]
        if (decision.metadata.get("decision_version") == 1 and not decision.metadata.get("browser_history")
                and "selected_option" not in decision.metadata):
            additions["selected_option"] = "pool"
        if additions:
            ctx.store.update_entry_metadata_fields(decision_id, additions)
        for note in ctx.store.read_entries_by_metadata("science_note", True):
            _retire_previous(ctx.store, note)


def _retire_previous(store, note):
    previous = note.metadata.get("supersedes_note")
    if previous and not store.get_entry(previous).stale:
        store.flag_stale(previous, "The demo author corrected this evidence note", note.entry_id)


def _require_member(ctx, viewer):
    if not enabled(ctx) or viewer not in ROLES or viewer not in ctx.project_config.users:
        raise CommandError(404, "not_found")


def _current(snapshot, entry):
    return (entry is not None and not entry.stale and entry.share_scope == "workspace"
            and not entry.metadata.get("revoked") and entry.entry_id in snapshot.records)


def map_records(snapshot):
    """Place the study datasets, findings and active demo work on the workspace map."""
    curated = [EVIDENCE_IDS[key] for key in ("protein_dataset", "lipid_dataset", *ORDER)]
    local = [row.entry_id for row in reversed(list(snapshot.records.values()))
             if row.entry_type == "decision" or row.metadata.get("science_note")]
    return [key for key in (*local[:8], *curated) if _current(snapshot, snapshot.records.get(key))
            and snapshot.records[key].entry_type != "open_question"]


def _study_graph(snapshot):
    labels = {
        "protein_dataset": "Proteomics dataset", "lipid_dataset": "Lipidomics dataset",
        "proteomics_pca": "Proteomics PCA", "lipidomics_pca": "Lipidomics PCA",
        "protein_comparison": "Protein treatment contrast", "lipid_comparison": "Lipid treatment contrast",
        "enrichment": "Protein functional enrichment", "cross_omics_correlation": "Protein–lipid correlations",
        "question": "Ceramide and dissolved oxygen", "hypothesis": "Oxidative stress and lipid remodeling",
        "redox_finding": "Redox and phosphorylation",
    }
    titles = {EVIDENCE_IDS[key]: title for key, title in labels.items()}
    places = {entry_id: key for key, entry_id in EVIDENCE_IDS.items()}
    nodes = []
    edges = set()
    for entry in snapshot.records.values():
        if not _current(snapshot, entry):
            continue
        title = titles.get(entry.entry_id) or entry.metadata.get("title") or entry.entry_type.title()
        if entry.metadata.get("science_note"):
            title = "Note on " + titles.get(next(iter(entry.derived_from), ""), title)
        card = _card(snapshot, entry)
        nodes.append(dict(id=entry.entry_id, title=title, type=entry.entry_type, author=entry.source_user,
                          place=places.get(entry.entry_id), summary=card["summary"],
                          pending_review=card["pending_review"]))
        sources = list(entry.derived_from)
        for item in entry.metadata.get("browser_history", [])[-1:]:
            sources.extend(ref["id"] for ref in item.get("evidence", []))
        for source in sources:
            if _current(snapshot, snapshot.records.get(source)) and source != entry.entry_id:
                edges.add((source, entry.entry_id))
    return dict(nodes=nodes, edges=[dict(source=a, target=b) for a, b in sorted(edges)],
                focus=EVIDENCE_IDS["lipid_comparison"])


def _summary(entry):
    content = wording(entry).strip()
    if content.startswith("#"):
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        content = next((re.sub(r"^#{1,6}[^\n]*\n", "", p).strip()
                        for p in paragraphs[1:] if "\n" in p or not p.startswith("#")), content)
    content = " ".join(content.split())
    if len(content) <= 300:
        return content
    first_sentence = re.search(r"(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)[.!?](?:\s|$)", content[:300], re.I)
    if first_sentence:
        return content[:first_sentence.start()+1]
    return content[:297].rsplit(" ", 1)[0] + "…"


def _card(snapshot, entry):
    record = snapshot.item(entry.entry_id, detail=True)
    qualified = bool(record.get("qualifications") or record.get("basis_changed") or record.get("incomplete"))
    title = EVIDENCE_TITLES.get(entry.entry_id) or entry.metadata.get("title") or "Shared research note"
    return dict(id=entry.entry_id, title=title,
                summary="Open the record to read its qualifications." if qualified else _summary(entry),
                type=entry.entry_type, author=entry.source_user, timestamp=entry.timestamp,
                pending_review=record["pending_review"], record_token=record.get("record_token"))


def _pca_comparison(snapshot):
    panels = []
    for key, label, dimension in (
        ("proteomics_pca", "Proteomics", r"([\d,]+) proteins, ([\d,]+) samples"),
        ("lipidomics_pca", "Lipidomics", r"([\d,]+) lipid features\s*×\s*([\d,]+) samples"),
    ):
        entry = snapshot.records.get(EVIDENCE_IDS[key])
        if not _current(snapshot, entry):
            continue
        record = snapshot.item(entry.entry_id, detail=True)
        if any(record.get(key) for key in ("incomplete", "qualifications", "basis_changed", "pending_review")):
            continue
        size = re.search(dimension, entry.content, re.I)
        components = re.search(r"PC1\s*(?:explains|:)\s*([\d.]+)%[^\n]*?PC2\s*:?\s*([\d.]+)%"
                               r"[^\n]*?PC3\s*:?\s*([\d.]+)%", entry.content)
        if components and size:
            features, samples = (int(value.replace(",", "")) for value in size.groups())
            panels.append(dict(id=entry.entry_id, label=label, components=list(map(float, components.groups())),
                               features=features, samples=samples))
    return panels


def _original_connection(snapshot):
    question = snapshot.records.get(EVIDENCE_IDS["question"])
    finding = snapshot.records.get(EVIDENCE_IDS["lipid_comparison"])
    if not _current(snapshot, question) or not _current(snapshot, finding):
        return None
    if (question.entry_id not in finding.derived_from or finding.metadata.get("addresses_question") != question.entry_id
            or (question.source_user, finding.source_user) != ("jeff", "lummy")):
        return None
    return dict(label="Jeff’s question and Lummy’s finding",
                question=_card(snapshot, question), finding=_card(snapshot, finding))


def _review(ctx, snapshot, notes, decision):
    if snapshot.viewer != decision.source_user or not notes or decision.metadata.get("decision_state") != "active":
        return None
    query = "sampling time timepoints growth phase PCA pooled treatment conditions"
    search = discover(ctx.store, snapshot.viewer, query, budget=ContextBudget(entries=20, packet_bytes=64000))
    matches = set()
    for row in search["entries"]:
        entry = snapshot.records.get(row["entry_id"])
        if _current(snapshot, entry) and TIME_TERMS.search(entry.content) and TREATMENT_TERMS.search(entry.content):
            matches.add(entry.entry_id)
    reviewed = {ref["id"] for row in decision.metadata.get("browser_history", [])
                if row.get("action") == "decision.respond" for ref in row.get("evidence", [])}
    for note in notes:
        if note.source_user == snapshot.viewer or note.entry_id in reviewed:
            continue
        if not matches.intersection(note.derived_from):
            continue
        return dict(title=QUESTION, reason="The cited study record matches the workspace search for sampling time and treatment.",
                    operator_mode="workspace_search",
                    evidence=[dict(id=note.entry_id, record_token=record_token(ctx.workspace_id, note))])
    return None


def validate_study_response(ctx, viewer, decision, evidence):
    """Bind a response on the starter decision to the owner's current, unreviewed research note."""
    starter = ctx.store.get_publication("science-demo:analysis-decision", "decision", source_user=OWNER)
    if not starter or starter.entry_id != decision.entry_id:
        return
    review = scenario_for(ctx, viewer)["review"]
    if not review or evidence != review["evidence"]:
        raise CommandError(409, "current_research_note_required")


def scenario_for(ctx, viewer):
    """Read scientific cards, the local decision, and its currently relevant evidence from the store."""
    _require_member(ctx, viewer)
    with ctx.store.locked():
        snapshot = _Snapshot(ctx, viewer)
        originals = [snapshot.records.get(EVIDENCE_IDS[key]) for key in ORDER]
        notes = [entry for entry in snapshot.records.values() if entry.metadata.get("science_note")
                 and _current(snapshot, entry) and all(_current(snapshot, snapshot.records.get(source))
                                                      for source in entry.derived_from)]
        notes.sort(key=lambda entry: (entry.timestamp, entry.entry_id), reverse=True)
        decision = ctx.store.get_publication("science-demo:analysis-decision", "decision", source_user=OWNER)
        decision = snapshot.records.get(decision.entry_id) if decision else None
        return dict(enabled=True, kind="science", title=STUDY, viewer=viewer, roles=list(ROLES),
                    description="Explore how sampling time and treatment appear in the Y. lipolytica bioreactor study.",
                    records=[_card(snapshot, entry) for entry in originals if _current(snapshot, entry)],
                    connection=_original_connection(snapshot),
                    graph=_study_graph(snapshot),
                    pca=_pca_comparison(snapshot), shared=[_card(snapshot, entry) for entry in notes[:24]],
                    decision_id=decision.entry_id if decision else None,
                    review=_review(ctx, snapshot, notes, decision) if decision else None)


def _apply(ctx, viewer, body):
    _require_member(ctx, viewer)
    if set(body) != {"action", "request_id", "target_id", "record_token", "text"}:
        raise CommandError(422, "invalid_command")
    if any(not isinstance(value, str) or not value.strip() or len(value) > (3000 if key == "text" else 256)
           for key, value in body.items()) or body["action"] not in {"science.share", "science.correct"}:
        raise CommandError(422, "invalid_field")
    operation = "science-demo:note:" + digest([ctx.workspace_id, viewer, body["request_id"]])
    snapshot = _Snapshot(ctx, viewer)
    target = snapshot.records.get(body["target_id"])
    if not target or target.share_scope != "workspace":
        raise CommandError(404, "not_found")
    existing = ctx.store.get_publication(operation, "note", source_user=viewer)
    if existing:
        if existing.metadata.get("request_digest") != digest(body):
            raise CommandError(409, "request_id_reused")
        if existing.entry_id not in snapshot.records:
            raise CommandError(404, "not_found")
        _retire_previous(ctx.store, existing)
        return existing
    if not _current(snapshot, target) or record_token(ctx.workspace_id, target) != body["record_token"]:
        raise CommandError(409, "stale_version")
    correcting = body["action"] == "science.correct"
    if not correcting and viewer != CONTRIBUTOR:
        raise CommandError(403, "forbidden")
    if correcting:
        if target.source_user != viewer or not target.metadata.get("science_note"):
            raise CommandError(403, "forbidden")
        source = snapshot.records.get(target.derived_from[0])
        if not _current(snapshot, source):
            raise CommandError(409, "stale_evidence")
    else:
        if target.entry_id not in EVIDENCE_TITLES:
            raise CommandError(422, "study_source_required")
        source = target
    metadata = dict(science_note=True, title=EVIDENCE_TITLES[source.entry_id], request_digest=digest(body),
                    cited_version=record_token(ctx.workspace_id, source))
    if correcting:
        metadata["supersedes_note"] = target.entry_id
    output = dict(output_id="note", entry_type="interpretation", share_scope="workspace",
                  content=body["text"].strip(), derived_from=[source.entry_id], metadata=metadata)
    identifier, = ctx.store.publish(operation, [output], source_user=viewer)
    new = ctx.store.get_entry(identifier)
    _retire_previous(ctx.store, new)
    return new


def apply_action(ctx, viewer, body):
    """Publish or correct a version-checked demo annotation, preserving its original scientific citation."""
    try:
        with ctx.store.locked():
            ctx.store.recover_pending_append()
            entry = _apply(ctx, viewer, body)
            return 200, dict(request_id=body["request_id"], outcome="applied", record_id=entry.entry_id,
                             record_token=record_token(ctx.workspace_id, entry))
    except CommandError as exc:
        return exc.status, exc.body
