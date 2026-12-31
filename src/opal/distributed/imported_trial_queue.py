"""Admit local imported-method execution and connect its broker receipt to one worker task.

The site planner pins a visible mirror, configured data versions and locally
generated program in an owner-only admission before exposing the task to the
queue. The worker reopens the inputs under current permissions and executes
at most one invocation. Start with admit_imported_task and execute_imported_task.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import stat
from uuid import UUID, NAMESPACE_URL, uuid5

from opal.agentic_analysis.background_investigator import TaskScope, investigation_reader
from opal.knowledge.browser_basis import atomic_write, canonical
from opal.networking.germinate_history import AGENT_TASK_OPERATION, historical_job
from opal.optimization.browser_queue import _allowed_file, _open_input
from opal.distributed.linux_execution import (
    BoundaryUnavailable,
    DeclaredInput,
    MAX_INPUT_BYTES,
    sha256,
    validate_inputs,
)


def _require(value, reason):
    if not value:
        raise BoundaryUnavailable(reason)


def _root(ctx):
    return Path(ctx.store.store_path).parent


def _private_directory(path):
    path.mkdir(mode=0o700, exist_ok=True)
    mode = path.lstat()
    _require(
        stat.S_ISDIR(mode.st_mode) and not mode.st_mode & 0o077 and mode.st_uid == os.geteuid(),
        'invalid_trial_directory',
    )
    return path


def _private_bytes(path, limit):
    with os.fdopen(os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY), 'rb') as stream:
        info = os.fstat(stream.fileno())
        _require(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.geteuid()
            and not info.st_mode & 0o077
            and info.st_size <= limit,
            'invalid_trial_artifact',
        )
        data = stream.read(limit + 1)
        _require(len(data) <= limit, 'trial_artifact_limit')
        return data


def notebook_code(notebook):
    """Return the exact Python source that a confined notebook invocation will execute."""
    _require(
        type(notebook) is dict
        and notebook.get('nbformat') == 4
        and isinstance(notebook.get('cells'), list),
        'invalid_notebook',
    )
    cells = []
    for cell in notebook['cells']:
        if cell.get('cell_type') == 'code':
            source = cell['source']
            cells.append(''.join(source) if isinstance(source, list) else source)
    return '\n'.join(cells)


def _inputs(ctx, scope, mirror, datasets):
    viewer = investigation_reader(scope)
    config = ctx.store.current_browser_config()
    _require(viewer in config.users and scope.consumer in config.users, 'membership_changed')
    record = ctx.store.get_visible_entry(mirror['id'], viewer)
    _require(
        record
        and record.source_user == 'remote_import'
        and record.share_scope == 'workspace'
        and isinstance(record.metadata.get('remote'), dict)
        and bool(record.metadata['remote'])
        and not record.stale
        and not record.metadata.get('pending_review')
        and record.entry_id in scope.required_data,
        'invalid_trial_mirror',
    )
    inputs = [DeclaredInput(mirror['id'], 'mirror.json', canonical(record.to_dict()), mirror['sha256'])]
    _require(isinstance(datasets, list) and 1 <= len(datasets) < 256, 'invalid_trial_inputs')
    remaining = MAX_INPUT_BYTES - len(inputs[0].data)
    for grant in datasets:
        _require(type(grant) is dict and set(grant) == {'id', 'name', 'sha256'}, 'invalid_dataset_grant')
        path, _ = _allowed_file(config, viewer, grant['id'])
        with _open_input(ctx.data_dir, path) as stream:
            _require(0 <= os.fstat(stream.fileno()).st_size <= remaining, 'trial_input_limit')
            raw = stream.read(remaining + 1)
        remaining -= len(raw)
        _require(remaining >= 0, 'trial_input_limit')
        inputs.append(DeclaredInput(grant['id'], grant['name'], raw, grant['sha256']))
    validate_inputs(inputs)
    return inputs


def admit_imported_task(
    ctx, *, operation_id, scope, mirror_id, mirror_sha256, datasets, code=None, notebook=None, selection=None,
    check=None,
):
    """Enqueue a trusted local planner's exact task; repeating an identical admission returns its existing ID."""
    _require(
        type(scope) is TaskScope
        and scope.imported_trial is True
        and scope.source in ('explicit', 'inferred'),
        'invalid_trial_scope',
    )
    _require(
        type(operation_id) is str and 0 < len(operation_id) <= 256 and (code is None) != (notebook is None),
        'invalid_admission',
    )
    _require(not operation_id.startswith(AGENT_TASK_OPERATION), "retired_trial_operation")
    if selection is not None or operation_id.startswith("mycelium-plan:"):
        _require(isinstance(selection, dict) and isinstance(selection.get("request"), str)
                 and operation_id == "mycelium-plan:" + selection["request"], "invalid_trial_selection")
    program = notebook_code(notebook) if notebook is not None else code
    _require(isinstance(program, str) and 0 < len(program.encode()) <= 128 * 1024, 'invalid_program')
    operation = 'imported-trial:' + operation_id
    task_id = ctx.store.publication_entry_id(operation, 'task')
    content = dict(pending_investigation=True, scope=asdict(scope))
    mirror = dict(id=mirror_id, sha256=mirror_sha256)
    envelope = dict(
        task_id=task_id,
        operation=operation,
        workspace=ctx.workspace_id,
        content=content,
        mirror=mirror,
        datasets=datasets,
        code=code,
        notebook=notebook,
        invocation=uuid5(NAMESPACE_URL, ctx.workspace_id + '/' + task_id).hex,
        code_sha256=sha256(program.encode()),
    )
    if selection is not None:
        envelope["selection"] = selection
    with ctx.store.locked():
        _inputs(ctx, scope, mirror, datasets)
        vault = _private_directory(_root(ctx) / 'imported-trial-admissions')
        manifest = vault / task_id
        previous = _private_bytes(manifest, 512 * 1024) if manifest.exists() else None
        if previous is None:
            from opal.distributed.release_basis import new_capture

            capture = new_capture(ctx.store.current_browser_config())
            envelope['release_policies'] = capture['policies'] if capture else {}
        else:
            original = json.loads(previous)
            if 'release_policies' in original:
                envelope['release_policies'] = original['release_policies']
        encoded = canonical(envelope)
        _require(len(encoded) <= 512 * 1024, 'admission_limit')
        if previous is not None:
            _require(previous == encoded, 'admission_changed')
        else:
            if check:
                check()
            atomic_write(manifest, encoded)
        task = dict(
            output_id='task',
            entry_type='background_task',
            content=canonical(content).decode(),
            metadata=dict(
                request_origin='imported_trial',
                investigation_status='pending',
                imported_admission_sha256=sha256(encoded),
                system_generated=True,
                derived_from_user=scope.consumer,
            ),
        )
        if selection is not None:
            from opal.distributed.federation_readers import shared_basis

            task["derived_from"] = [selection["journal"]]
            task["metadata"].update(germinate_trial=True, thread_id=selection["thread"],
                                    origin="planning_job", planning_request=selection["request"],
                                    planning_journal=selection["journal"], **shared_basis(ctx.store))
        if check:
            check()
        ctx.store.publish(operation, [task], source_user='system', share_scope='private')
    return task_id


def _admission(ctx, task):
    _require(str(UUID(task.entry_id)) == task.entry_id, 'invalid_task_identity')
    manifest = _private_directory(_root(ctx) / 'imported-trial-admissions') / task.entry_id
    raw = _private_bytes(manifest, 512 * 1024)
    _require(sha256(raw) == task.metadata.get('imported_admission_sha256'), 'admission_digest_changed')
    grant = json.loads(raw)
    program = grant['code'] if grant['notebook'] is None else notebook_code(grant['notebook'])
    _require(sha256(program.encode()) == grant['code_sha256'], 'program_changed')
    _require(
        grant['task_id'] == task.entry_id
        and grant['workspace'] == ctx.workspace_id
        and canonical(grant['content']).decode() == task.content
        and task.source_user == 'system'
        and task.share_scope == 'private'
        and task.metadata.get('request_origin') == 'imported_trial'
        and task.metadata.get('publication_operation') == grant['operation']
        and ctx.store.publication_entry_id(grant['operation'], 'task') == task.entry_id,
        'untrusted_trial_task',
    )
    selection = grant.get("selection", {})
    if ("request" in selection or grant["operation"].startswith("imported-trial:mycelium-plan:")
            or "planning_request" in task.metadata or "planning_journal" in task.metadata):
        _require(
            grant["operation"] == "imported-trial:mycelium-plan:" + selection["request"]
            and grant["invocation"] == uuid5(NAMESPACE_URL, ctx.workspace_id + "/" + task.entry_id).hex
            and grant["notebook"] is None
            and task.metadata.get("planning_request") == selection["request"]
            and task.metadata.get("planning_journal") == selection["journal"]
            and task.metadata.get("germinate_trial") is True
            and task.entry_type == "background_task"
            and task.metadata.get("publication_output") == "task",
            "untrusted_planned_trial",
        )
    return grant


def _pointer(ctx, grant):
    base = _private_directory(_root(ctx) / 'confined-trials')
    folder = base / grant['invocation']
    _require(folder.is_dir(), 'missing_trial_receipt')
    _private_directory(folder)
    raw = _private_bytes(folder / 'receipt.json', 512 * 1024)
    receipt = json.loads(raw)
    _require(
        receipt.get('task_id') == grant['task_id']
        and receipt.get('invocation') == grant['invocation']
        and receipt.get('capture_status') in ('unknown', 'complete'),
        'invalid_trial_receipt',
    )
    expected = [
        dict(identity=i['id'], name=i['name'], sha256=i['sha256'])
        for i in [dict(**grant['mirror'], name='mirror.json'), *grant['datasets']]
    ]
    outputs = receipt.get('outputs', {})
    if outputs or receipt['capture_status'] == 'complete':
        _require(
            receipt['code_sha256'] == grant['code_sha256']
            and receipt['inputs'] == expected
            and set(outputs) == {'result', 'stdout', 'stderr'},
            'unbound_trial_receipt',
        )
        for name, output in outputs.items():
            data = _private_bytes(folder / name, 4 * 1024 * 1024)
            _require(
                output['sha256'] == sha256(data) and output['bytes'] == len(data), 'unbound_trial_output'
            )
    pointer = dict(
        task_id=grant['task_id'],
        invocation=grant['invocation'],
        receipt_sha256=sha256(raw),
        capture_status=receipt['capture_status'],
        outputs=outputs,
    )
    return receipt, pointer


def _verified_execution(ctx, task, grant):
    receipt, pointer = _pointer(ctx, grant)
    _require(pointer == task.metadata.get('imported_execution'), 'receipt_pin_changed')
    scope = TaskScope(**grant['content']['scope'])
    inputs = []
    if "request" in grant.get("selection", {}):
        from opal.distributed.trial_selection import verify_planned_trial

        inputs = verify_planned_trial(ctx, task)
    elif receipt['capture_status'] == 'complete':
        inputs = _inputs(ctx, scope, grant['mirror'], grant['datasets'])
    return {**receipt, 'admission_policies': grant.get('release_policies', {})}, scope, inputs


def resolve_imported_task_receipt(ctx, task_id):
    """Resolve a task's current private admission and verify its pinned receipt and every retained output."""
    with ctx.store.locked():
        task = ctx.store.get_entry(task_id)
        receipt, _, _ = _verified_execution(ctx, task, _admission(ctx, task))
        return receipt


def completed_trial_material(ctx, task_id):
    """Reopen the complete pinned execution's original grants, current exact inputs and retained result."""
    with ctx.store.locked():
        task = ctx.store.get_entry(task_id)
        _require(task.metadata.get('investigation_status') == 'completed' and not task.stale,
                 'unconfirmed_trial')
        grant = _admission(ctx, task)
        receipt, scope, inputs = _verified_execution(ctx, task, grant)
        _require(receipt['capture_status'] == 'complete' and receipt.get('exit_code') == 0
                 and receipt.get('observer_complete') is True and receipt.get('remote_input_unknown') is False
                 and receipt.get('outbound') == [], 'incomplete_capture')
        folder = _root(ctx) / 'confined-trials' / grant['invocation']
        raw = _private_bytes(folder / 'result', 4096)
        _require(receipt['outputs']['result'] == {'sha256': sha256(raw), 'bytes': len(raw)},
                 'unbound_trial_output')
        return scope, grant, receipt, inputs, raw


def _planned_inputs(ctx, task, expected, now):
    from opal.distributed.trial_selection import verify_planned_trial

    with ctx.store.locked():
        current = ctx.store.get_entry(task.entry_id)
        _require(all(current.metadata.get(key) in allowed for key, allowed in expected.items()),
                 "trial_claim_changed")
        _require(current.metadata["imported_admission_sha256"] == task.metadata["imported_admission_sha256"],
                 "trial_admission_changed")
        return verify_planned_trial(ctx, current, now=now())


def execute_imported_task(ctx, task, build_investigator, now, *, check=None):
    """Run a claimed admitted task once, keeping a local result with a conservative release-capture disposition."""
    claimed = task.metadata
    task = ctx.store.get_entry(task.entry_id)
    expected = {'investigation_status': ('executing',), 'started_at': (task.metadata.get('started_at'),)}
    if task.stale or task.metadata.get('investigation_status') != 'executing' or historical_job(task.metadata):
        return False
    result = dict(investigation_status='blocked', issue_code='imported_admission_unconfirmed')
    planned = False
    try:
        grant = _admission(ctx, task)
        planned = "request" in grant.get("selection", {})
        if planned:
            if (not claimed.get("planning_claim") or not claimed.get("started_at")
                    or any(claimed.get(key) != task.metadata.get(key) for key in ("planning_claim", "started_at"))):
                return False
            expected["planning_claim"] = (claimed["planning_claim"],)
        scope = TaskScope(**grant['content']['scope'])
        from opal.knowledge.scientific_premises import premise_state
        if premise_state(ctx.store).is_affected(grant['mirror']['id'], scope.consumer):
            ctx.store.compare_and_update_entry_metadata(task.entry_id, expected, dict(
                investigation_status='blocked', issue_code='target_changed', completed_at=now()))
            return False
        folder = _private_directory(_root(ctx) / 'confined-trials') / grant['invocation']
        try:
            if planned:
                inputs = _planned_inputs(ctx, task, expected, now)
            else:
                inputs = _inputs(ctx, scope, grant['mirror'], grant['datasets'])
        except (KeyError, OSError, ValueError, RuntimeError):
            if planned:
                result.update(issue_code="trial_authorization_changed")
                raise
            if not folder.exists():
                folder.mkdir(mode=0o700)
                atomic_write(
                    folder / 'receipt.json',
                    canonical(
                        dict(
                            task_id=task.entry_id,
                            invocation=grant['invocation'],
                            capture_status='unknown',
                            reason='current_grant_unconfirmed',
                        )
                    ),
                )
            receipt, pointer = _pointer(ctx, grant)
            result.update(imported_execution=pointer)
            raise BoundaryUnavailable('current_grant_unconfirmed')
        if not folder.exists():
            investigator = build_investigator(ctx)
            if planned:
                with ctx.store.locked():
                    inputs = _planned_inputs(ctx, task, expected, now)
                    if check:
                        check()
            try:
                if grant['notebook'] is None:
                    investigator.run_imported_python(
                        task.entry_id, grant['code'], inputs, invocation=grant['invocation']
                    )
                else:
                    investigator.run_imported_notebook(
                        task.entry_id, grant['notebook'], inputs, invocation=grant['invocation']
                    )
            except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                # The broker client durably recorded unknown before launch. Resolve
                # that original receipt; replay cannot repeat a possible network effect.
                pass
        receipt, pointer = _pointer(ctx, grant)
        complete = receipt.get('exit_code') == 0 and bool(pointer['outputs'])
        result = dict(
            investigation_status='completed' if complete else 'blocked', imported_execution=pointer
        )
        if not complete:
            result['issue_code'] = 'imported_execution_unconfirmed'
    except (AttributeError, KeyError, TypeError, OSError, ValueError, RuntimeError):
        pass
    marker = None
    with ctx.store.locked():
        if planned and result.get('investigation_status') == 'completed':
            try:
                _planned_inputs(ctx, task, expected, now)
                if check:
                    check()
            except (AttributeError, KeyError, TypeError, OSError, ValueError, RuntimeError):
                result.update(investigation_status='blocked', issue_code='trial_authorization_changed')
        if result.get('investigation_status') == 'completed' and premise_state(ctx.store).is_affected(grant['mirror']['id'], scope.consumer):
            result.update(investigation_status='blocked', issue_code='target_changed')
        if ctx.store.get_entry(task.entry_id).stale:
            return False
        if (result.get('investigation_status') == 'completed'
                and result['imported_execution']['capture_status'] == 'complete'):
            vault = _private_directory(_root(ctx) / 'imported-trial-admissions')
            marker = vault / (task.entry_id + '.finding-pending')
            atomic_write(marker, canonical({'task':task.entry_id}))
        updated = ctx.store.compare_and_update_entry_metadata(
            task.entry_id, expected, dict(**result, completed_at=now())
        )
    completed = updated and result['investigation_status'] == 'completed'
    if completed and marker:
        _finish_trial_finding(ctx, marker)
    return completed


def _finish_trial_finding(ctx, marker):
    """Return whether recovery attempted a live task. Leave historical markers untouched."""
    from opal.distributed.trial_finding import persist_completed_trial_finding
    with ctx.store.locked():
        try:
            task_id = json.loads(_private_bytes(marker, 1024))['task']
            _require(marker.name == task_id + '.finding-pending', 'unknown_pending_finding')
            task = ctx.store.get_entry(task_id)
            if historical_job(task.metadata):
                return False
            if task.metadata.get('investigation_status') == 'executing' and not task.stale:
                return True
            persist_completed_trial_finding(ctx, task_id)
        except OSError:
            return True
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            # Other output formats and inconclusive observations stay with their local task.
            pass
        marker.unlink(missing_ok=True)
        return True


def recover_trial_findings(ctx):
    """Finish a bounded local finding write interrupted after its task's terminal transition."""
    root = getattr(ctx, 'root', None)
    if root is None:
        return
    directory = Path(root) / 'imported-trial-admissions'
    if directory.is_dir() and directory.resolve() == directory.absolute():
        for marker in directory.glob('*.finding-pending'):
            if _finish_trial_finding(ctx, marker):
                break
