"""Resolve a Germinate choice into a pinned local trial on a shared file.

A thread's imported method supplies bounded attributable evidence. Only a real
local import of a supported procedure and a permitted file with the advertised
bytes form a trial option. Signal checks the choice again before handing it to
the site admission budget. Use trial_choices, carry_planned_trial and
verify_planned_trial.
"""
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path

from opal.optimization.browser_queue import _allowed_file, _open_input
from opal.distributed.federation_readers import shared_work
from opal.distributed.paired_trial_operator import offset_for
from opal.distributed.relay_protocol import canonical, digest


def method_evidence(metadata, text):
    """Keep the exact procedure, parameters and restrictions together for the caller's whole-request budget."""
    try:
        remote = metadata["remote"]
        method = metadata["method"]
        if not all(method[k] for k in ("purpose", "inputs", "limits", "procedure")):
            return ""
        fields = ("purpose", "inputs", "procedure", "parameters", "limits")
        published = canonical({key: method[key] for key in fields}).decode()
        origin = (f"{remote['author']} @ {remote['site']}/{remote['workspace']}/"
                  f"{remote['page']}@{remote['version']} [{remote['review']}]")
        return "\n".join([origin, text, published, remote["condition"], remote["limitations"]])
    except (KeyError, TypeError, ValueError):
        return ""


def _settings(ctx, *, proposal):
    from opal.networking import planning_runtime

    config = ctx.store.current_browser_config()
    options = planning_runtime.settings(config, ctx.store) or {}
    if proposal:
        enabled = planning_runtime.germinate_enabled(config) and options.get("mode") in ("observe", "active")
    else:
        enabled = options.get("mode") == "active" and options.get("signal") is True
    if not enabled:
        raise ValueError("autonomous_trials_disabled")
    federation = config.raw.get("enterprise_federation", {})
    if federation.get("enabled") is True:
        settings = dict(network=federation["registry_id"], file_inputs=federation.get("trial_file_inputs"),
                        enterprise=True)
    else:
        settings = config.raw.get("relay_import", {})
        if (settings.get("enabled") is not True or settings.get("site") != ctx.store.hub_id
                or ctx.store.hub_id == "local" or settings.get("workspace") != ctx.workspace_id):
            raise ValueError("autonomous_trials_disabled")
    names = settings.get("file_inputs")
    if (not isinstance(names, list) or not 1 <= len(names) <= 256
            or not all(isinstance(name, str) and name for name in names)):
        raise ValueError("invalid_trial_input_policy")
    return config, settings


def _shared_grants(ctx, config, settings):
    grants = {}
    for name in settings["file_inputs"]:
        try:
            path, scope = _allowed_file(config, None, name)
            if scope != "workspace" or path.suffix.lower() != ".csv":
                continue
            with _open_input(ctx.data_dir, path) as stream:
                limit = 4 * 1024 * 1024
                if os.fstat(stream.fileno()).st_size > limit:
                    continue
                raw = stream.read(limit + 1)
            if len(raw) <= limit:
                grants[name] = dict(id=name, name="measurements.csv", sha256=digest(raw))
        except (KeyError, OSError):
            continue
    return grants


def _method(ctx, entry_id, settings, *, viewer=None):
    from opal.distributed.relay_import import pinned_method_edition
    entry = ctx.store.get_entry(entry_id)
    metadata = entry.metadata
    if (entry.share_scope != "workspace" or metadata.get("qualified") or
            metadata.get("remote", {}).get("review") not in ("approved", "unreviewed")):
        raise ValueError("method_is_not_current")
    if not method_evidence(metadata, entry.content):
        raise ValueError("incomplete_selection_evidence")
    from opal.knowledge.scientific_premises import premise_state
    if premise_state(ctx.store).is_affected(entry_id, viewer or ""):
        raise ValueError("method_premise_changed")
    mirror_bytes = canonical(entry.to_dict())
    network, address, raw = pinned_method_edition(ctx, entry, mirror_bytes, viewer=viewer)
    from opal.distributed.relay_receiver import origin_caught_up
    if not settings.get("enterprise") and not origin_caught_up(ctx, settings, address):
        raise ValueError("origin_feed_not_current")
    if network != settings["network"]:
        raise ValueError("method_is_outside_network")
    edition = json.loads(raw)
    if edition.get("result") is not None:
        raise ValueError("method_is_a_return")
    offset_for(edition["method"])
    return address, digest(mirror_bytes), edition["file_hashes"]


def trial_choices(ctx, method_ids):
    """Offer only current method editions with matching workspace files. A proposal never grants execution."""
    if not method_ids:
        return {}
    try:
        config, settings = _settings(ctx, proposal=True)
        grants = _shared_grants(ctx, config, settings)
    except (LookupError, AttributeError, TypeError, ValueError, OSError):
        return {}
    choices = {}
    for key in method_ids:
        try:
            address, mirror_hash, hashes = _method(ctx, key, settings)
            inputs = [grant for grant in grants.values() if grant["sha256"] in hashes]
        except (AttributeError, KeyError, OSError, TypeError, ValueError, RuntimeError):
            continue
        if inputs:
            choices[key] = dict(method_address=address, mirror_hash=mirror_hash, trial_inputs=inputs)
    return choices


def validate_trial(raw, choices, cited, question, guidance):
    """Bind one cited, offered method and one exact file to the open thread and shared guidance."""
    if not isinstance(raw, dict) or set(raw) != {"method", "input", "comparison"}:
        raise ValueError("An imported trial needs one explicitly selected method, input and comparison")
    key = raw["method"]
    if not isinstance(key, str) or key not in cited or key not in choices:
        raise ValueError("The selected trial method must be cited and offered")
    method = choices[key]
    grant = next((g for g in method["trial_inputs"] if g["id"] == raw["input"]), None)
    comparison = raw["comparison"]
    if not grant or not isinstance(comparison, str) or not comparison.strip():
        raise ValueError("Trial needs a shown matching file and an intended comparison")
    return dict(mirror=key, mirror_sha256=method["mirror_hash"], address=method["method_address"],
                dataset=grant, question=question, comparison=comparison.strip(),
                guidance=digest(canonical(list(guidance))))


def current_trial(ctx, choice, viewer, *, proposal=False):
    """Recheck the full shared decision context and exact operator and input grants before starting work."""
    from opal.distributed.current_guidance import current_guidance
    config, settings = _settings(ctx, proposal=proposal)
    address, mirror_hash, hashes = _method(ctx, choice["mirror"], settings, viewer=viewer)
    grant = choice["dataset"]
    if (viewer not in config.users or address != choice["address"] or mirror_hash != choice["mirror_sha256"]
            or grant["sha256"] not in hashes or grant["id"] not in settings.get("file_inputs", ())):
        raise ValueError("trial_grant_changed")
    _, scope = _allowed_file(config, viewer, grant["id"])
    if scope != "workspace":
        raise ValueError("trial_input_restricted")
    if choice["guidance"] != digest(canonical(current_guidance(ctx.store, None, team=True))):
        raise ValueError("decision_context_changed")


def _work_identity(ctx, choice):
    """Keep the existing site deduplication key independent of any planner or dispatch identity."""
    return digest(canonical([choice["address"], ctx.workspace_id, choice["dataset"]["id"],
                             choice["dataset"]["sha256"], " ".join(choice["question"].casefold().split())]))


def _check_open_thread(store, step):
    store._index.ensure()
    current = store._index.connection.execute(
        "SELECT entry_id FROM thread_latest WHERE thread_id=?", (step["thread_id"],)
    ).fetchone()
    if not current or current[0] != step["thread_entry_id"]:
        raise ValueError("thread_changed")
    thread = store.get_entry(current[0])
    state = thread.metadata["thread_state"]
    question = state.get("open_question") or state.get("remaining_gap", "")
    if (thread.stale or thread.share_scope == "private" or thread.metadata.get("revoked")
            or not question.strip() or question != step["imported_trial"]["question"]):
        raise ValueError("thread_changed")


class TrialConflict(ValueError):
    """A request identity was reused for a different instruction or selection."""


def _planned_step(ctx, journal, request, now, expected=None, *, completed=False):
    from opal.networking import planning_effects
    from opal.networking.planning_journal import current_step_task, read_decision

    group = read_decision(ctx.store, ctx.workspace_id, "system", journal, completed=completed)
    if not group:
        raise ValueError("unavailable_trial_journal")
    matches = [row for row in group["steps"] if row["purpose"] == "job" and row["actor"] == "agent"
               and planning_effects.request_id(ctx.workspace_id, row) == request]
    if len(matches) != 1 or not matches[0].get("imported_trial"):
        raise TrialConflict("ambiguous_trial_request")
    step = matches[0]
    if expected is not None and canonical(step) != canonical(expected):
        raise TrialConflict("trial_request_changed")
    config = ctx.store.current_browser_config()
    if not planning_effects.authorized(ctx, config, journal, step, now=now, completed=completed):
        raise PermissionError("trial_not_authorized")
    task = current_step_task(ctx.store, ctx.workspace_id, step, completed=completed)
    choice = step["imported_trial"]
    if (not task or choice["mirror"] not in step["record_ids"] or
            not set([*step["record_ids"], step["thread_entry_id"]]).issubset(group["sources"])):
        raise ValueError("trial_inputs_unavailable")
    _check_open_thread(ctx.store, step)
    current_trial(ctx, choice, step["beneficiary"])
    return step, task, group["reason"]


def _selection(ctx, step, journal, request):
    dataset = step["imported_trial"]["dataset"]
    path, scope = _allowed_file(ctx.store.current_browser_config(), step["beneficiary"], dataset["id"])
    if scope != "workspace":
        raise ValueError("trial_input_restricted")
    return dict(choice=step["imported_trial"], journal=journal, thread=step["thread_id"],
                request=request, path=str(path), step_sha256=digest(canonical(step)))


def _current_file(store, path, expected):
    """Reopen the exact workspace path on each read. Reuse a digest only for the same unchanged file."""
    from opal.distributed.linux_execution import MAX_INPUT_BYTES
    from opal.optimization.browser_queue import _fingerprint, _open_input

    if not store.workspace_id or not store.data_dir:
        return False
    with _open_input(store.data_dir, path) as stream:
        info = os.fstat(stream.fileno())
        if info.st_size > MAX_INPUT_BYTES:
            return False
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        cache = store._index.trial_files
        if cache.get(path) != (identity, expected):
            if _fingerprint(stream) != expected:
                return False
            cache[path] = (identity, expected)
        return True


def _selected_file(ctx, selection):
    return (ctx.workspace_id == ctx.store.workspace_id and ctx.data_dir == ctx.store.data_dir
            and _current_file(ctx.store, Path(selection["path"]), selection["choice"]["dataset"]["sha256"]))


def visible_trial_proposal(ctx, viewer, journal, request, step):
    """A withheld private job must not reappear as an open proposal in a topic's work list."""
    if viewer != step["beneficiary"]:
        return False
    try:
        if ctx.store.get_publication("imported-trial:mycelium-plan:" + request, "task"):
            return False
        _planned_step(ctx, journal, request, None, step)
        return _selected_file(ctx, _selection(ctx, step, journal, request))
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _scope(step, task, reason):
    from opal.agentic_analysis.background_investigator import TaskScope

    # The sealed journal carries the wider decision basis. Only the selected
    # method and its separate file grant may enter the confined invocation.
    return TaskScope(step["step"], step["beneficiary"], reason, [step["imported_trial"]["mirror"]],
                     "unknown", task["origin"], requested_by=task.get("requester"), imported_trial=True)


def _check_in_flight(ctx, step, identity):
    """Allow separate pinned trials on one question. Hold a job whose overlap cannot be ruled out."""
    from opal.distributed.imported_trial_queue import _admission
    from opal.networking.session_direction import in_flight_investigations

    thread = step["thread_id"]
    for job in in_flight_investigations(ctx.store, {thread}, viewer=None)[thread]:
        if job.for_user != step["beneficiary"]:
            continue
        other = ctx.store.get_entry(job.entry_id)
        if not other.metadata.get("germinate_trial"):
            raise ValueError("work_in_flight")
        previous = _admission(ctx, other)["selection"]
        if _work_identity(ctx, previous["choice"]) == identity:
            raise ValueError("work_in_flight")


@shared_work
def carry_planned_trial(ctx, step, journal_id, request_id, now, *, check=None):
    """Carry a sealed request under the site budget, taking the site lock before the store on admission.

    A changed instruction raises TrialConflict. A hold has no task ID. A replay verifies the original receipt.
    """
    from opal.distributed.imported_trial_queue import admit_imported_task
    from opal.distributed.trial_budget import admit_once

    instant = datetime.fromisoformat(now)
    if instant.utcoffset() is None:
        raise ValueError("trial_clock_requires_offset")
    operation = "mycelium-plan:" + request_id
    publication = "imported-trial:" + operation

    def publish():
        with ctx.store.locked():
            if check:
                check()
            saved, task, reason = _planned_step(ctx, journal_id, request_id, now, step)
            choice = saved["imported_trial"]
            _check_in_flight(ctx, saved, identity)
            return admit_imported_task(
                ctx, operation_id=operation, scope=_scope(saved, task, reason),
                mirror_id=choice["mirror"], mirror_sha256=choice["mirror_sha256"], datasets=[choice["dataset"]],
                code=Path(__file__).with_name("paired_trial_operator.py").read_text(),
                selection=_selection(ctx, saved, journal_id, request_id), check=check)

    try:
        with ctx.store.locked():
            if check:
                check()
            saved, _, _ = _planned_step(ctx, journal_id, request_id, now, step)
            identity = _work_identity(ctx, saved["imported_trial"])
        status = admit_once(ctx, identity, publication, lambda: instant, publish)
        if status not in ("admitted", "already_admitted"):
            return status, None
        with ctx.store.locked():
            task = ctx.store.get_publication(publication, "task")
            if task.metadata.get("planning_journal") != journal_id:
                raise TrialConflict("trial_journal_changed")
            verify_planned_trial(ctx, task, now=now)
            return status, task.entry_id
    except TrialConflict:
        raise
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return "held", None


@shared_work
def verify_planned_trial(ctx, task, *, now=None, materialize=True):
    """Check the exact current grants and site charge. Only execution and reproduction need the input bytes."""
    from opal.distributed.imported_trial_queue import _admission, _inputs
    from opal.distributed.trial_budget import verify_trial_charge

    with ctx.store.locked():
        current = ctx.store.get_entry(task.entry_id)
        if current.stale or current.metadata.get("revoked") or current.metadata.get("pending_review"):
            raise ValueError("trial_unavailable")
        grant = _admission(ctx, current)
        journal = current.metadata["planning_journal"]
        request = current.metadata["planning_request"]
        completed = current.metadata.get("investigation_status") == "completed"
        step, instruction, reason = _planned_step(ctx, journal, request, now, completed=completed)
        choice = step["imported_trial"]
        scope = _scope(step, instruction, reason)
        if (grant["operation"] != "imported-trial:mycelium-plan:" + request
                or grant["selection"] != _selection(ctx, step, journal, request)
                or grant["mirror"] != dict(id=choice["mirror"], sha256=choice["mirror_sha256"])
                or grant["datasets"] != [choice["dataset"]] or grant["content"]["scope"] != asdict(scope)
                or current.metadata.get("thread_id") != step["thread_id"]
                or current.metadata.get("derived_from_user") != step["beneficiary"]
                or current.derived_from != [journal] or current.metadata.get("trial_decision_journal")):
            raise TrialConflict("trial_receipt_changed")
        verify_trial_charge(ctx, _work_identity(ctx, choice), grant["operation"])
        if not materialize:
            if not _selected_file(ctx, grant["selection"]):
                raise ValueError("trial_input_changed")
            return
        return _inputs(ctx, scope, grant["mirror"], grant["datasets"])
