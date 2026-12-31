"""Submit explicit browser investigations and prepare their authorized worker inputs.

A requester-private task is both the command receipt and the worker queue entry.
The worker rechecks current membership and target identity and supplies grants
for hash-pinned inputs to the privacy-aware investigator entry point.
Start with enqueue_browser_investigation, browser_inputs and execute_browser_task.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import quote


class BrowserTaskBlocked(Exception):
    """A terminal issue code safe to show to the requester."""


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _error(status, code, current=None):
    return status, {"error": {"code": code, "message": code.replace("_", " "), "current": current}}


def _record(ctx, viewer, entry_id):
    from opal.optimization.browser_reader import BrowserReader
    return BrowserReader(ctx, viewer).record(entry_id)["record"]


def _member(config, viewer):
    if viewer not in config.users:
        raise KeyError("not_found")


def _allowed_file(config, viewer, dataset_id):
    dataset = config.datasets.get(dataset_id)
    if not isinstance(dataset, dict):
        raise KeyError("not_found")
    scope = dataset.get("share_scope", "workspace")
    if scope != "workspace" and not (scope == "private" and dataset.get("source_user") == viewer):
        raise KeyError("not_found")
    name = dataset.get("file")
    if not isinstance(name, str) or not name:
        raise KeyError("not_found")
    path = Path(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise KeyError("not_found")
    return path, scope


@contextmanager
def _open_input(root, relative):
    with ExitStack() as files:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        files.callback(os.close, directory)
        for component in relative.parts[:-1]:
            directory = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            files.callback(os.close, directory)
        fd = os.open(relative.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        stream = files.enter_context(os.fdopen(fd, "rb"))
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise FileNotFoundError()
        yield stream


def _fingerprint(stream):
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def browser_inputs(ctx, viewer, cursor=None):
    """List configured, readable datasets for this workspace member."""
    config = ctx.project_config
    _member(config, viewer)
    rows = []
    for key in sorted(config.datasets):
        try:
            path, _ = _allowed_file(config, viewer, key)
        except KeyError:
            continue
        rows.append((key, path))
    keys = [_digest([ctx.workspace_id, viewer, key]) for key, _ in rows]
    if cursor is not None and cursor not in keys:
        raise ValueError("invalid cursor")
    start = keys.index(cursor) + 1 if cursor is not None else 0
    inputs = []
    end = start
    while end < len(rows) and len(inputs) < 24:
        key, path = rows[end]
        end += 1
        try:
            with _open_input(ctx.data_dir, path) as stream:
                digest = _fingerprint(stream)
        except OSError:
            continue
        inputs.append({"id": key, "label": path.name, "sha256": digest})
    cursor = keys[end - 1] if end < len(rows) else None
    return {"inputs": inputs, "coverage": {"omitted": cursor is not None, "next_cursor": cursor}}


def _valid_request(payload):
    limits = {"request_id": 128, "target_id": 256, "record_token": 256, "question": 4096}
    if not isinstance(payload, dict) or set(payload) - {"output_scope", "evidence"} != {*limits, "action", "inputs"}:
        return False
    if payload.get("output_scope", "private") not in ("workspace", "private"):
        return False
    if payload["action"] != "investigate":
        return False
    for key, limit in limits.items():
        value = payload[key]
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            return False
    inputs = payload["inputs"]
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 12:
        return False
    seen = set()
    for item in inputs:
        if not isinstance(item, dict) or set(item) != {"id", "sha256"}:
            return False
        key, digest = item["id"], item["sha256"]
        if not isinstance(key, str) or not 1 <= len(key) <= 256 or key in seen:
            return False
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return False
        seen.add(key)
    return _valid_evidence(payload.get("evidence", []))


def _valid_evidence(evidence):
    if not isinstance(evidence, list) or len(evidence) > 32:
        return False
    seen = set()
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"id", "record_token"}:
            return False
        if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in item.values()):
            return False
        if item["id"] in seen:
            return False
        seen.add(item["id"])
    return True


def _changed_evidence(ctx, viewer, references):
    for reference in references:
        current = _record(ctx, viewer, reference["id"])
        if current.get("incomplete") or current.get("record_token") != reference["record_token"]:
            return current
    return None


def _inputs(ctx, config, viewer, manifest):
    verified = []
    for i, item in enumerate(manifest):
        try:
            name, scope = _allowed_file(config, viewer, item["id"])
        except KeyError:
            raise BrowserTaskBlocked("permission_changed") from None
        try:
            with _open_input(ctx.data_dir, name) as stream:
                digest = _fingerprint(stream)
        except OSError:
            raise BrowserTaskBlocked("input_missing") from None
        if digest != item["sha256"]:
            raise BrowserTaskBlocked("input_changed")
        verified.append({**item, "scope": scope, "relative_path": name.as_posix()})
    return verified


def _ack(ctx, request_id, task_id):
    url = f"/api/mycelium/v1/workspaces/{quote(ctx.workspace_id, safe='')}/tasks/{task_id}"
    return 202, dict(request_id=request_id, outcome="accepted", task_id=task_id, task_url=url)


def enqueue_browser_investigation(ctx, viewer, payload):
    """Atomically accept one explicit request or replay its original acknowledgement."""
    if viewer not in ctx.project_config.users:
        return _error(404, "not_found")
    if not _valid_request(payload):
        return _error(422, "invalid_request")
    store = ctx.store
    request_id = payload["request_id"]
    operation = "browser-investigation:" + _digest([ctx.workspace_id, viewer, request_id])
    digest = _digest(payload)
    with store.locked():
        previous = store.get_publication(operation, "task", source_user=viewer)
        if previous is not None:
            if store.get_visible_entry(previous.entry_id, viewer) is None:
                return _error(404, "not_found")
            if previous.metadata["request_digest"] != digest:
                return _error(409, "request_id_reused")
            return _ack(ctx, request_id, previous.entry_id)
        try:
            target = _record(ctx, viewer, payload["target_id"])
        except KeyError:
            return _error(404, "not_found")
        if target.get("incomplete") or "record_token" not in target:
            return _error(403, "forbidden")
        if payload["record_token"] != target["record_token"]:
            return _error(409, "stale_version", target)
        if "investigate" not in target["permissions"]:
            return _error(403, "forbidden")
        evidence = payload.get("evidence", [])
        try:
            changed = _changed_evidence(ctx, viewer, evidence)
            if changed is not None:
                return _error(409, "stale_version", changed)
        except KeyError:
            return _error(404, "not_found")
        basis = list(dict.fromkeys([target["id"], *(item["id"] for item in evidence)]))
        try:
            _inputs(ctx, ctx.project_config, viewer, payload["inputs"])
        except BrowserTaskBlocked as error:
            if str(error) == "input_changed":
                return _error(409, "input_changed")
            return _error(404, "not_found")
        scope = dict(description=payload["question"], consumer=viewer, requested_by=viewer,
                     required_data=basis, source="explicit", estimated_cost="light",
                     benefit="Answer the member's explicit research question.")
        metadata = dict(request_origin="browser", requested_by=viewer, request_id=request_id,
                        request_digest=digest, target_id=target["id"], target_token=payload["record_token"],
                        inputs=payload["inputs"], evidence=evidence, expected_scope=payload.get("output_scope", "private"),
                        investigation_status="pending")
        task = dict(output_id="task", entry_type="background_task", metadata=metadata,
                    content=json.dumps(dict(pending_investigation=True, scope=scope)),
                    derived_from=basis, share_scope="private")
        task_id, = store.publish(operation, [task], source_user=viewer)
    return _ack(ctx, request_id, task_id)


def execute_browser_task(ctx, entry, config, build_investigator):
    """Revalidate a claimed task and invoke only an investigator that contains its outputs."""
    from opal.agentic_analysis.background_investigator import TaskScope
    md = entry.metadata
    viewer = entry.source_user
    try:
        _member(config, viewer)
        target = _record(ctx, viewer, md["target_id"])
        if _changed_evidence(ctx, viewer, md.get("evidence", [])) is not None:
            raise BrowserTaskBlocked("target_changed")
    except KeyError:
        raise BrowserTaskBlocked("permission_changed") from None
    if target.get("incomplete") or "record_token" not in target:
        raise BrowserTaskBlocked("permission_changed")
    if target["record_token"] != md["target_token"]:
        raise BrowserTaskBlocked("target_changed")
    if "investigate" not in target["permissions"]:
        raise BrowserTaskBlocked("permission_changed")
    from opal.distributed.current_guidance import current_guidance
    guidance_ids = [row["id"] for row in current_guidance(ctx.store, viewer)]
    scope = TaskScope(**json.loads(entry.content)["scope"])
    inputs = _inputs(ctx, config, viewer, md["inputs"])
    investigate = getattr(build_investigator(ctx), "investigate_browser", None)
    if investigate is None:
        raise BrowserTaskBlocked("output_restricted")
    # The privacy-aware boundary alone opens the grants and publishes the result.
    # Only its documented, non-sensitive block codes may reach a browser task.
    try:
        result_id = investigate(ctx, entry.entry_id, scope, inputs=inputs, guidance_ids=guidance_ids,
                                output_scope=md.get("expected_scope", "private"))
    except RuntimeError as error:
        from opal.knowledge.browser_basis import BrowserOutputBlocked
        if not isinstance(error, BrowserOutputBlocked):
            raise
        code = str(error)
        if code not in {"input_missing", "input_changed", "permission_changed"}:
            code = "output_restricted"
        raise BrowserTaskBlocked(code) from None
    if not isinstance(result_id, str):
        raise BrowserTaskBlocked("output_restricted")
    return result_id


def completed_browser_publication(ctx, task, config):
    """Recover an already committed scoped publication only when its captured basis and notebook verify."""
    from copy import copy

    viewer = task.source_user
    if viewer not in config.users:
        return None
    # Artifact permissions must use the worker's freshly loaded configuration.
    current = copy(ctx)
    current.project_config = config
    store = current.store
    operation = "browser-result:" + task.entry_id
    finding = store.staged_browser_finding(task.entry_id, viewer)
    if finding is None or finding.stale or finding.entry_type != "finding" or not finding.content.strip():
        return None
    meta = finding.metadata
    if (meta.get("publication_operation") != operation or meta.get("publication_output") != "finding"
            or meta.get("requested_by") != viewer or meta.get("task_id") != task.entry_id
            or meta.get("pending_review") is not True or finding.source_user != viewer
            or meta.get("system_generated") is not True or meta.get("browser_result") is not True):
        return None
    if task.metadata.get("expected_scope", "private") == "private" and finding.share_scope != "private":
        return None
    if store.get_visible_entry(task.entry_id, viewer) is None or meta.get("revoked"):
        return None
    opened = meta.get("browser_exposure_ids", meta.get("browser_opened_ids", []))
    expected = {task.metadata["target_id"], *(item["id"] for item in task.metadata.get("evidence", []))}
    if not isinstance(opened, list) or not all(isinstance(key, str) for key in opened):
        return None
    if not expected.issubset(opened):
        return None
    for record_id in opened:
        _, private = store._index.lineage_access(record_id, viewer)
        if private and finding.share_scope != "private":
            return None
        if not store._index.context_lineage(record_id, viewer, "network", None)[0]:
            return None
    try:
        file_ids = meta.get("browser_input_ids")
        if file_ids is None:
            file_ids = [item["id"] for item in meta.get("browser_files", [])]
        if set(file_ids) != {item["id"] for item in task.metadata["inputs"]}:
            return None
        for file_id in file_ids:
            _, scope = _allowed_file(config, viewer, file_id)
            if scope == "private" and finding.share_scope != "private":
                return None
        from opal.knowledge.browser_artifacts import publication_notebook
        directory, basis, body = publication_notebook(current, finding, viewer)
        notebook = json.loads(body)
        if notebook['metadata']['opal']['task_id'] != task.entry_id or notebook['nbformat'] != 4:
            return None
        from opal.optimization.browser_calculation_report import check_saved_report
        if not check_saved_report(finding, notebook, basis['sources'], require_exact=True):
            return None
        if not _verified_recovery_basis(current, task, finding, directory, basis, notebook, config):
            return None
    except (BrowserTaskBlocked, ImportError, KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
        return None
    return finding.entry_id


def _verified_recovery_basis(ctx, task, finding, directory, basis, notebook, config):
    from opal.knowledge.browser_basis import canonical, sha256

    records = {source['id'] for source in basis['sources'] if source['kind'] == 'record'}
    if records != set(finding.metadata['browser_exposure_ids']) or not set(finding.derived_from) <= records:
        return False
    grants = {item['id']: item for item in _inputs(ctx, config, task.source_user, task.metadata['inputs'])}
    recorded_files = set()
    for source in basis['sources']:
        if source['scope'] == 'private' and finding.share_scope != 'private':
            return False
        if source['kind'] == 'record':
            current = ctx.store.get_visible_entry(source['id'], task.source_user)
            if current is None or current.stale or source['version'] != sha256(canonical(current.to_dict())):
                return False
        if source['kind'] == 'file':
            grant = grants[source['id']]
            if grant['relative_path'] != source['path'] or grant['sha256'] != source['version']:
                return False
            recorded_files.add(source['id'])
    if recorded_files != set(grants):
        return False
    return _verified_deliveries(directory, basis, notebook)


def _verified_deliveries(directory, basis, notebook):
    from opal.knowledge.browser_basis import receipt_bytes

    cells = iter(cell for cell in notebook['cells'] if cell['cell_type'] == 'code')
    channels = []
    for receipt, data in receipt_bytes(directory, basis):
        channel = receipt['channel']
        if channel == 'provider_request' and basis.get('release_capture', {}).get('schema') == 1:
            envelope = json.loads(data)
            if not isinstance(envelope, dict) or not envelope.get('messages') or not envelope.get('model'):
                return False
            continue
        channels.append(channel)
        if channel == 'tool_response':
            cell = next(cells, None)
            if not cell or receipt['request']['tool'] != cell['metadata']['opal']['tool']:
                return False
            if json.loads(data) != cell['outputs'][0]['data']['application/json']:
                return False
    if next(cells, None) is not None or 'tool_response' not in channels:
        return False
    prefix = channels[:channels.index('tool_response')]
    initial = ['system_prompt', 'injected']
    planning = ['calculation_plan_system', 'calculation_plan_request', 'calculation_plan_response']
    if prefix not in (initial, initial + planning):
        return False
    return all(channel == 'tool_response' for channel in channels[len(prefix):])
