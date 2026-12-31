"""Package a replay of one verified live discovery and its addressed next step.

The recording carries only allowlisted scientific publications from the eligible
demo chain. The installer publishes them with replay provenance and runs Signal
against the local inbox. Presentation and decision events belong to that new
workspace. Start with capture_replay and install_replay.
"""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

from opal.knowledge.browser_basis import atomic_write
from opal.networking.inbox import InboxStore
from opal.networking.planning_delivery import committed_intent, current_config
from opal.networking.planning_journal import _save_manifest, read_decision
from opal.networking.planning_wake import Wake, acknowledge
from opal.networking.signal_stage import _step_row, current_items
from opal.optimization.impact_live_calls import RELEASE_MODEL, generation_digest
from opal.optimization.science_demo_source import EVIDENCE_IDS
from opal.optimization.science_demo_catalog import WORKSPACES
from opal.optimization.science_workspace import CONTRIBUTOR, OWNER

_SOURCE = {"origin", "discovery_topic", "objective_ref", "title"}
_THREAD = {"origin", "authored_sources", "decision_origin", "decision_gap", "pending_review", "validation_status",
           "thread_id", "previous_version", "material_version", "title", "synthesis", "open_question", "change_type",
           "objective_ids", "novelty", "scientific_importance", "actionability", "priority", "remaining_gap",
           "thread_state", "discovery", "objective_progress", "objective_progress_snapshot"}
_MEMBERSHIP = {"origin", "membership_changes", "processed_entry_ids", "pollinate_eligible"}
_PLAN = {"origin", "planning_exposure_ids", "pollinate_eligible", "workspace_id", "planning_version", "plan_version"}
_JOURNAL = _PLAN | {"basis", "request_id", "wait_until"}


def demo_review_enabled(store, workspace_id, config, *, archived=False):
    """Check current demo identity and explicit owner contact permission, including on a warm browser."""
    policy = current_config(store, config)
    try:
        options = policy.raw["planning"]
        contacts = options["contacts"][OWNER]
        # An old recording has no per-request grant to satisfy a later approval policy.
        if archived and "authorizers" in options:
            return False
        return (workspace_id == store.workspace_id == policy.raw["project"]["workspace_id"] == WORKSPACES[0]
                and policy.raw.get("science_demo") is True and set(policy.users) == {OWNER, CONTRIBUTOR}
                and options["mode"] == "active" and options.get("signal") is True
                and isinstance(contacts, list) and "review" in contacts)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def archived_review_current(store, workspace_id, config, item, discovery):
    """Recheck a version-one demo offer against its original journal and the owner's current decision."""
    from opal.knowledge.planning import current_sources, source_pins
    from opal.optimization.browser_record_reader import record_token
    from opal.optimization.impact_responses import _journal_step, review_step

    if WORKSPACES[0] not in (store.workspace_id, workspace_id, discovery.get("workspace_id")):
        return True
    workspace = workspace_id if workspace_id is not None else store.workspace_id
    if (not demo_review_enabled(store, workspace, config, archived=True) or item.recipient_user_id != OWNER
            or discovery["workspace_id"] != workspace or discovery["operator_mode"] != "replay"):
        return False
    decision = store.get_publication("science-demo:analysis-decision", "decision", source_user=OWNER)
    if (not decision or decision.stale or decision.metadata.get("decision_state") != "active"
            or decision.metadata.get("objective_id") != discovery["objective_ref"]["id"]):
        return False
    ctx = SimpleNamespace(store=store, workspace_id=workspace)
    ref = dict(id=item.source_entry_id, record_token=discovery["record_token"])
    journal = _journal_step(ctx, OWNER, decision, ref, discovery, item)
    if not journal:
        return False
    step = review_step(ctx, OWNER, journal, decision, ref, discovery)
    if not step or step["decision_ref"]["record_token"] != record_token(workspace, decision):
        return False
    try:
        pins = source_pins(store, [journal.entry_id, decision.entry_id, *step["record_ids"]], OWNER)
        if not current_sources(store, pins, OWNER, reviewed=True):
            return False
    except (KeyError, ValueError, PermissionError):
        return False
    expected = _step_row(store, step, journal_entry_id=journal.entry_id, workspace_id=workspace)
    return replace(expected, prepared_at=item.prepared_at) == item


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _record(ctx, entry_id, keys):
    entry = ctx.store.get_visible_entry(entry_id, OWNER)
    if (not entry or entry.stale or entry.share_scope != "workspace" or entry.metadata.get("revoked")
            or not ctx.store._index.context_lineage(entry_id, OWNER, "team", None)[0]):
        raise ValueError("A required replay publication is unavailable.")
    m = entry.metadata
    return dict(id=entry.entry_id, author=entry.source_user, operation=m["publication_operation"],
                output=dict(output_id=m["publication_output"], entry_type=entry.entry_type, content=entry.content,
                            share_scope="workspace", derived_from=list(entry.derived_from),
                            metadata={k: m[k] for k in sorted(keys.intersection(m))}))


def _matches_generation(published, attempt):
    if published == attempt["output_sha256"]:
        return True
    # Old publications escaped Unicode in their JSON proof. Reconstruct that
    # exact encoding only when the original generation verifies against its SDK receipt.
    if "generation" not in attempt or generation_digest(attempt["generation"]) != attempt["output_sha256"]:
        return False
    escaped = json.dumps(attempt["generation"], sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return published == hashlib.sha256(escaped).hexdigest()


def capture_replay(ctx, manifest, destination):
    """Record the initial fresh chain before the browser accepts visits, estimates, or responses."""
    with ctx.store.locked():
        recording = _capture(ctx, manifest)
    atomic_write(destination, _encode(recording))


def _capture(ctx, manifest):
    if manifest.get("result") != "passed" or manifest["case"] != "mismatch":
        raise ValueError("Only the verified positive operator case can supply a replay.")
    calls = manifest["calls"]
    stages = {a["stage"]: a for a in calls}
    if (len(calls) != 2 or set(stages) != {"thread_batch_synthesis", "germinate_decision"}
            or any(a["result"] != "generated" or len(a["requests"]) != 1
                   or a["requests"][0]["model"] != RELEASE_MODEL for a in calls)):
        raise ValueError("The replay needs two verified generations on the release model.")
    members = [r for r in ctx.store.read_entries_by_metadata("origin", "thread_membership")
               if set(r.metadata.get("processed_entry_ids", [])) == {manifest["expectation"], manifest["finding"]}]
    if len(members) != 1:
        raise ValueError("The replay requires exactly one corresponding membership publication.")
    rows = [_record(ctx, manifest["expectation"], _SOURCE), _record(ctx, manifest["finding"], _SOURCE),
            _record(ctx, manifest["thread_version"], _THREAD), _record(ctx, members[0].entry_id, _MEMBERSHIP),
            _record(ctx, manifest["journal"], _JOURNAL)]
    discovery = rows[2]["output"]["metadata"]["discovery"]
    journal = json.loads(rows[4]["output"]["content"])
    planned = rows[4]["output"]["metadata"]["origin"] == "planning_decision"
    owner_steps = [s for s in journal["steps"] if s["actor"] == OWNER
                   and (not planned or s.get("decision_id") == manifest["decision"])]
    if (discovery["operator_mode"] != "live" or not _matches_generation(discovery["generation_sha256"], stages["thread_batch_synthesis"])
            or len(owner_steps) != 1 or owner_steps[0].get("operator_mode") != "live"
            or not _matches_generation(owner_steps[0]["generation_sha256"], stages["germinate_decision"])):
        raise ValueError("The recorded scientific publications do not match the observed SDK generations.")
    recording = dict(version=1, workspace=ctx.workspace_id, model=RELEASE_MODEL, publications=rows,
                     live_generation_sha256={stage: attempt["output_sha256"] for stage, attempt in stages.items()})
    if planned:
        recording.update(version=2, support=_planning_support(ctx, manifest, journal, owner_steps[0]))
        # The package is permission to replay just the demonstrated owner review.
        journal["steps"] = owner_steps
    discovery["operator_mode"] = "replay"
    for step in journal["steps"]:
        if step.get("operator_mode") == "live":
            step["operator_mode"] = "replay"
    rows[4]["output"]["content"] = json.dumps(journal)
    return recording


def _planning_support(ctx, manifest, group, step):
    """Export the public task and its access dependencies. Leave private receipts and other work behind."""
    store = ctx.store
    journal = manifest["journal"]
    current = read_decision(store, ctx.workspace_id, OWNER, journal)
    inbox = InboxStore(ctx.root, ctx.sessions_dir)
    items = current_items(store, inbox, OWNER, inbox.prepared_items(OWNER),
                          workspace_id=ctx.workspace_id, config=ctx.project_config)
    item = next((row for row in items if row.delivery_id == manifest["delivery"] and row.planned), None)
    intent = committed_intent(store, ctx.workspace_id, item) if item else None
    expected = dict(step, journal_id=journal, reason=group["reason"], sources=group["sources"], occurrence="initial")
    if not current or step not in current["steps"] or not intent or intent["payload"] != expected:
        raise ValueError("The demonstrated review is no longer current and authorized.")
    exposure, = store.get_entry(journal).metadata["planning_exposure_ids"]
    disclosed = store.get_entry(exposure).metadata["planning_exposure_ids"]
    approved = set(EVIDENCE_IDS.values())
    approved.update(manifest[field] for field in ("question", "decision", "objective", "thread_version",
                                                   "expectation", "finding"))
    if not set(disclosed).issubset(approved):
        raise ValueError("Planning used context outside the portable demo edition.")
    support = [_record(ctx, manifest["question"], {"origin", "objectives"}), _record(ctx, exposure, _PLAN)]
    dependencies = set(group["sources"]) - approved
    # A wait may depend on a proposal from the same answer. Restore the
    # original publication order, independent of serialized key ordering.
    rows = store._index.rows("type='task' AND id IN (SELECT value FROM json_each(?))",
                             (json.dumps(sorted(dependencies)),))
    if len(rows) != len(dependencies):
        raise ValueError("The review depends on records outside the demo edition.")
    for row in rows:
        key = row["id"]
        entry = store.get_entry(key)
        if (entry.entry_type != "task" or entry.source_user != "system"
                or entry.metadata.get("planning_exposure_ids") != [exposure]):
            raise ValueError("The review depends on work outside the recorded proposal.")
        support.append(_record(ctx, key, _PLAN))
    return support


def _restore_publications(ctx, recording, marker):
    rows = recording["publications"]
    journal = rows[-1]
    planned = recording["version"] == 2
    if planned != (journal["output"]["metadata"]["origin"] == "planning_decision"):
        raise ValueError("The recording does not match its journal edition.")
    support = recording["support"] if planned else []
    with ctx.store.atomic_publication() as staged:
        for row in [*rows[:-1], *support, journal]:
            identity = staged.publication_entry_id(row["operation"], row["output"]["output_id"],
                                                   source_user=row["author"])
            if identity != row["id"]:
                raise ValueError("A replay publication identity changed.")
            staged.publish(row["operation"], [row["output"]], source_user=row["author"])
        if planned:
            group = json.loads(journal["output"]["content"])
            wake = Wake(marker, "replay", group["sources"], (), {})
            receipt = acknowledge(staged, "germinate", wake, outcome="replay")
            request = journal["output"]["metadata"]["request_id"]
            _save_manifest(staged, ctx.workspace_id, request, wake, receipt, [journal["id"]])
            if not read_decision(staged, ctx.workspace_id, OWNER, journal["id"]):
                raise ValueError("The recorded review is no longer available in this edition.")


def install_replay(ctx, path, sums):
    """Restore the packaged scientific publications once after verifying the installed archive checksum."""
    relative = "apps/mycelium-demo/science/operator-replay.json"
    checks = {name: digest for digest, name in (line.split("  ", 1) for line in sums.read_text().splitlines())}
    data = path.read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    if checks.get(relative) != fingerprint:
        raise ValueError("The packaged replay checksum does not match the installed edition.")
    recording = json.loads(data)
    if recording["workspace"] != ctx.workspace_id or recording["model"] != RELEASE_MODEL or recording["version"] not in (1, 2):
        raise ValueError("The replay belongs to another workspace or model edition.")
    marker = "science-demo:verified-replay:" + fingerprint
    with ctx.store.locked():
        if ctx.store.get_publication(marker, "installed"):
            return
        rows = recording["publications"]
        journal = rows[-1]
        steps = [s for s in json.loads(journal["output"]["content"])["steps"] if s["actor"] == OWNER]
        if (len(rows) != 5 or rows[2]["output"]["metadata"]["discovery"]["operator_mode"] != "replay"
                or len(steps) != 1 or steps[0]["operator_mode"] != "replay" or steps[0]["actor"] != OWNER):
            raise ValueError("Malformed verified scientific replay.")
        existing = ctx.store.get_publication(rows[2]["operation"], "thread")
        if existing and (existing.metadata.get("discovery") or {}).get("operator_mode") == "live":
            return
        if not demo_review_enabled(ctx.store, ctx.workspace_id, ctx.project_config, archived=recording["version"] == 1):
            return
        _restore_publications(ctx, recording, marker)
        if recording["version"] == 2:
            from opal.optimization.impact_live_demo import deliver_review
            deliver_review(ctx, journal["id"], steps[0])
        else:
            item = _step_row(ctx.store, steps[0], journal_entry_id=journal["id"], workspace_id=ctx.workspace_id)
            inbox = InboxStore(ctx.root, ctx.sessions_dir)
            if not next(current_items(ctx.store, inbox, OWNER, [item], workspace_id=ctx.workspace_id,
                                      config=ctx.project_config), None):
                return
            inbox.enqueue(item)
        ctx.store.publish(marker, [dict(output_id="installed", entry_type="relationship",
                          content="Installed the verified scientific replay.", metadata={"pollinate_eligible": False})],
                          source_user="system")
