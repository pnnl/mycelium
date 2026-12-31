"""Determine whether an exact local edition can go to a named destination.

The bounded investigator records scientific sources before delivery and the actual
provider requests inside its existing private publication ledger. Destination rules
come from the current workspace configuration. The eligibility reader checks both
the original permissions and current record access before writing a private decision.
Use eligibility_for_finding after the owning worker has completed its publication.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write, canonical, sha256


_REQUEST_OBSERVER = ContextVar('release_request_observer', default=None)
_CAPTURE_LIMIT = 256


@contextmanager
def observe_requests(observer):
    token = _REQUEST_OBSERVER.set(observer)
    try:
        yield
    finally:
        _REQUEST_OBSERVER.reset(token)


def observe_provider_request(request):
    observer = _REQUEST_OBSERVER.get()
    if observer is not None:
        observer(request)


def configured_destinations(config):
    raw = getattr(config, 'raw', {})
    destinations = raw.get('release_destinations', {})
    if not isinstance(destinations, dict):
        return {}
    return {key: value for key, value in destinations.items() if isinstance(key, str) and isinstance(value, dict)}


def new_capture(config):
    policies = configured_destinations(config)
    if not policies:
        return None
    return {'schema': 1, 'complete': False, 'private': False, 'unknown': False, 'overflow': False,
            'items': [], 'policies': {key: sha256(canonical(value)) for key, value in policies.items()}}


def record_exposure(state, kind, identity, version, scope):
    """Set sticky restrictions even after the distinct identity/version budget is exhausted."""
    if scope == 'private':
        state['private'] = True
    if (scope not in ('workspace', 'private') or not isinstance(identity, str) or not identity
            or not isinstance(version, str) or len(version) != 64 or any(c not in '0123456789abcdef' for c in version)):
        state['unknown'] = True
        return
    key = [kind, identity, version]
    if key in state['items']:
        return
    if len(state['items']) >= _CAPTURE_LIMIT:
        state['overflow'] = True
        return
    state['items'].append(key)


@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    reason: str
    digest: str | None = None
    decision_path: Path | None = None


def _check_delivery_sequence(directory, state, model):
    from opal.knowledge.browser_basis import receipt_bytes
    prompts = {}
    results = []
    planning = False
    investigator = False
    consumed = 0
    single = {'system_prompt', 'injected', 'calculation_plan_system', 'calculation_plan_request',
              'calculation_plan_response'}
    for receipt, data in receipt_bytes(directory, state):
        channel = receipt['channel']
        value = data.decode()
        if channel in single:
            if channel in prompts:
                return 'ambiguous_capture'
            prompts[channel] = value
        elif channel == 'tool_response':
            if not investigator or receipt['request'].get('tool') not in ('table_summary', 'read_entries', 'store_write'):
                return 'unknown_source'
            results.append(value)
        elif channel == 'provider_request':
            request = json.loads(value)
            if not model or request.get('model') != model:
                return 'unknown_provider'
            if 'calculation_plan_response' not in prompts:
                planning = (request['messages'] == [dict(role='user', content=prompts['calculation_plan_request'])]
                            and request['system'] == prompts['calculation_plan_system'])
                if not planning:
                    return 'unbound_provider_input'
                continue
            messages = request['messages']
            if (not planning or not messages or messages[0] != dict(role='user', content=prompts['injected'])
                    or request['system'] != prompts['system_prompt']):
                return 'unbound_provider_input'
            seen = []
            for message in messages[1:]:
                if message['role'] == 'assistant':
                    continue
                if message['role'] != 'user' or not isinstance(message['content'], list):
                    return 'unbound_provider_input'
                for part in message['content']:
                    if part['type'] != 'tool_result' or set(part) != {'type','tool_use_id','content'}:
                        return 'unbound_provider_input'
                    seen.append(part['content'])
            if seen != results:
                return 'unbound_provider_input'
            consumed = len(results)
            investigator = True
        else:
            return 'unknown_source'
    if not investigator or not results or consumed != len(results) or set(prompts) != single:
        return 'missing_capture'
    return None


def _check_capture(state, directory, destination, policy):
    capture = state.get('release_capture', {})
    if capture.get('schema') != 1 or capture.get('complete') is not True:
        return 'missing_capture'
    for restriction in ('private', 'overflow', 'unknown'):
        if capture.get(restriction) is not False:
            return restriction
    if capture['policies'].get(destination) != sha256(canonical(policy)):
        return 'policy_changed'
    reason = _check_delivery_sequence(directory, state, policy.get('model'))
    if reason:
        return reason
    observed = {tuple(item) for item in capture['items']}
    expected = {(source['kind'], source['id'], source['version']) for source in state['sources']}
    if observed != expected or not observed or len(observed) > _CAPTURE_LIMIT:
        return 'missing_capture'
    approved = {tuple(item) for item in policy['inputs']}
    for item in observed:
        # The validated calculation plan is a product of this very operation.
        if item[0] == 'request_plan' and item[1] == state['task_id']:
            continue
        if item not in approved:
            return 'input_not_approved'
    return None


def record_permission(ctx, viewer, identity, version, policy, destination, *, paired_method=False):
    """Recheck an exact record and require a named onward grant for an imported edition."""
    current = ctx.store.get_visible_entry(identity, viewer)
    if current is None and 'federation_feed' in (policy or {}):
        from opal.distributed.federation_dispatch import task_ready
        candidate = ctx.store.get_entry(identity)
        if candidate.source_user == 'remote_import' and not task_ready(ctx, candidate, viewer=viewer):
            return 'inherited_basis_unknown'
        current = ctx.store.get_visible_entry(identity, viewer)
    allowed, _ = ctx.store._index.context_lineage(identity, viewer, 'network', None)
    visible, private = ctx.store._index.lineage_access(identity, viewer)
    if (not visible or private or not allowed or current is None or current.stale or current.share_scope != 'workspace'
            or sha256(canonical(current.to_dict())) != version):
        return 'input_changed'
    from opal.knowledge.knowledge_store import DEFAULT_HUB_ID
    if current.source_hub not in (DEFAULT_HUB_ID, ctx.store.hub_id):
        return 'inherited_basis_unknown'
    remote = current.metadata.get('remote')
    if remote or current.source_user == 'remote_import':
        from opal.distributed.federation_access import installed, migrated_edition
        enterprise_edition = current.metadata.get('federation_edition')
        if installed(ctx.root):
            enterprise_edition = enterprise_edition or migrated_edition(ctx.root, identity)
            # An activated workspace cannot assign origin authority to an unmapped historic mirror.
            if not enterprise_edition:
                return 'inherited_basis_unknown'
        if enterprise_edition and 'federation_feed' not in (policy or {}):
            return 'enterprise_onward_destination_required'
        if current.metadata.get('result'):
            return 'trial_derivative_clearance_required'
        if paired_method:
            from opal.distributed.relay_import import pinned_method_edition
            pinned_method_edition(ctx, current, canonical(current.to_dict()), viewer=viewer)
        for grant in (policy or {}).get('onward_grants', []):
            if (isinstance(remote, dict) and current.source_user == 'remote_import' and not current.derived_from
                    and not remote.get('deps') and (not remote.get('links') or paired_method)
                    and grant.get('destination') == destination and isinstance(grant.get('approval_id'), str)
                    and grant['approval_id'].strip()
                    and grant.get('record') == identity and grant.get('version') == version
                    and isinstance(remote.get('network'), str) and remote['network']
                    and grant.get('origin_network') == remote['network']):
                if policy and 'federation_feed' in policy:
                    from opal.distributed.federation_publication import onward_authorized
                    from opal.distributed.federation_dispatch import task_ready
                    if not onward_authorized(ctx, enterprise_edition, destination, grant) or not task_ready(ctx, current, viewer=viewer):
                        continue
                return None
        return 'inherited_basis_unknown'
    if current.derived_from or current.metadata.get('system_generated') or current.source_user == 'system':
        return 'inherited_basis_unknown'
    return None


def _check_inputs(ctx, record, viewer, state, config, policy=None, destination=None):
    from opal.knowledge.browser_basis import dataset_scope
    from opal.optimization.browser_queue import _allowed_file, _open_input, _fingerprint
    for source in state['sources']:
        if source['kind'] == 'record':
            reason = record_permission(ctx, viewer, source['id'], source['version'], policy, destination)
            if reason:
                return reason
        elif source['kind'] == 'file':
            if dataset_scope(ctx, viewer, source['id'], config) != 'workspace':
                return 'input_changed'
            path, _ = _allowed_file(config, viewer, source['id'])
            with _open_input(ctx.data_dir, path) as stream:
                if _fingerprint(stream) != source['version']:
                    return 'input_changed'
        elif source['kind'] == 'configuration':
            dataset = config.datasets[source['id']]
            if sha256(canonical(dataset)) != source['version']:
                return 'input_changed'
        elif source['kind'] not in ('instructions', 'question', 'request_plan'):
            return 'unknown_source'
    return None


def _approved_edition(finding, policy):
    """Project a reviewed numerical field from the exact executed and notebook-bound calculation."""
    edition = policy['edition']
    report = finding.metadata['browser_report']
    ids = report['calculation_ids']
    selected = [row for row in finding.metadata['browser_calculations'] if row['calculation_id'] in ids]
    if len(ids) != 1 or len(selected) != 1:
        raise ValueError('incompatible result')
    measure = selected[0]
    for key in ('input_id', 'sha256', 'column', 'statistic', 'filters', 'sheet', 'units'):
        if measure.get(key) != edition['measurement'][key]:
            raise ValueError('measurement is outside edition')
    if measure.get('comparison_filters') is not None:
        raise ValueError('unexpected contrast')
    value = measure['value']
    if type(value) is not int or measure['exact_values']['value'] != str(value):
        raise ValueError('inexact result')
    body = canonical({'value': value, 'unit': edition['unit'], 'limitation': edition['limitation']})
    if sha256(body) != edition['approved_sha256']:
        raise ValueError('unapproved bytes')
    return body


def _decide(ctx, viewer, record_id, destination):
    from opal.knowledge.browser_artifacts import publication_notebook
    from opal.knowledge.browser_basis import current_config
    from opal.optimization.browser_calculation_report import check_saved_report
    config = current_config(ctx, viewer)
    policy = configured_destinations(config).get(destination)
    if (not isinstance(policy, dict) or not policy.get('approval_id') or not isinstance(policy.get('actors'), list)
            or viewer not in policy['actors']):
        return Eligibility(False, 'no_destination_approval')
    finding = ctx.store.get_visible_entry(record_id, viewer)
    if finding is None or finding.stale or finding.share_scope != 'workspace':
        return Eligibility(False, 'record_restricted')
    if finding.source_user != viewer or not finding.metadata.get('browser_result'):
        return Eligibility(False, 'missing_capture')
    task = ctx.store.get_visible_entry(finding.metadata['task_id'], viewer)
    if (not task or task.metadata.get('investigation_status') != 'completed'
            or task.metadata.get('investigation_finding_id') != record_id):
        return Eligibility(False, 'unconfirmed_result')
    directory, state, notebook = publication_notebook(ctx, finding, viewer)
    reason = _check_capture(state, directory, destination, policy)
    if reason:
        return Eligibility(False, reason)
    reason = _check_inputs(ctx, finding, viewer, state, config, policy, destination)
    if reason:
        return Eligibility(False, reason)
    if not check_saved_report(finding, json.loads(notebook), state['sources'], require_exact=True):
        return Eligibility(False, 'unbound_result')
    body = _approved_edition(finding, policy)
    digest = sha256(body)
    path = directory / ('eligibility-' + sha256(destination.encode()) + '.json')
    decision = {'record': record_id, 'record_version': sha256(canonical(finding.to_dict())),
                'destination': destination, 'policy': sha256(canonical(policy)), 'approval': policy['approval_id'],
                'basis': finding.metadata['browser_basis_sha256'], 'edition_sha256': digest,
                'edition_utf8': body.decode(), 'eligible': True}
    atomic_write(path, canonical(decision))
    return Eligibility(True, 'eligible', digest, path)


def eligibility_for_finding(ctx, viewer, record_id, destination):
    """Re-evaluate capture and destination approval under the writer lock, including after restart."""
    try:
        with ctx.store.locked():
            entry = ctx.store.get_entry(record_id)
            if entry.metadata.get('origin_method') or entry.metadata.get('replacement_intent'):
                from opal.distributed.origin_method import eligibility_for_origin
                return eligibility_for_origin(ctx, entry, destination)
            if entry.metadata.get('imported_execution_sha256'):
                from opal.distributed.trial_edition import eligibility_for_trial
                return eligibility_for_trial(ctx, entry, destination)
            return _decide(ctx, viewer, record_id, destination)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError):
        return Eligibility(False, 'unverified_basis_or_edition')


def queue_edition_decisions(ctx, task, config):
    """Mark a completed-task decision as due before committing the task's visibility change."""
    if not configured_destinations(config):
        return
    root = Path(ctx.root) / 'release-decisions-pending'
    if root.resolve() != root.absolute():
        raise ValueError('Invalid release decision directory')
    root.mkdir(mode=0o700, exist_ok=True)
    atomic_write(root / sha256(task.entry_id.encode()), canonical({'task': task.entry_id}))


def recover_edition_decision(ctx, worker):
    """Resume one interrupted decision at the worker's usual named-task entry point."""
    root = getattr(ctx, 'root', None)
    if root is None:
        return
    directory = Path(root) / 'release-decisions-pending'
    if not directory.is_dir() or directory.resolve() != directory.absolute():
        return
    for path in directory.iterdir():
        if path.is_symlink() or len(path.name) != 64:
            continue
        with ctx.store.locked():
            if not path.exists():
                continue
            task_id = json.loads(path.read_bytes())['task']
            if path.name != sha256(task_id.encode()):
                continue
            task = ctx.store.get_entry(task_id)
            state = task.metadata.get('investigation_status')
            if state == 'completed':
                worker.run_browser_task(ctx, task_id)
            elif state != 'executing' or task.stale:
                path.unlink(missing_ok=True)
            return


def evaluate_configured_editions(ctx, viewer, record_id, config):
    """Record each configured local decision when the worker's finding first becomes visible."""
    for destination in configured_destinations(config):
        decision = eligibility_for_finding(ctx, viewer, record_id, destination)
        if not decision.eligible:
            try:
                root = Path(ctx.root) / 'release-decisions'
                root.mkdir(mode=0o700, exist_ok=True)
                key = sha256(canonical([record_id, destination]))
                atomic_write(root / (key + '.json'), canonical(dict(eligible=False, reason=decision.reason,
                    record=record_id, destination=destination)))
            except OSError:
                # Ordinary local publication is already complete. Without a verified
                # current decision, the outbound caller will hold the edition.
                return False
    return True


def eligibility_for_statement(ctx, viewer, record_id, destination):
    """Resolve a session-authored ruling under its current named policy, role and exact edition."""
    from opal.distributed.statement_release import eligibility_for_statement as decide
    return decide(ctx, viewer, record_id, destination)


def verified_trial_capture(ctx, viewer, task_id, destination):
    """Return a pinned execution receipt for edition checks; missing or unapproved exposure returns None.

    This is an input to a result publisher's exact-content and clearance checks.
    It never issues an affirmative release decision on its own.
    """
    try:
        from opal.distributed.imported_trial_queue import resolve_imported_task_receipt
        from opal.knowledge.browser_basis import current_config
        with ctx.store.locked():
            config = current_config(ctx, viewer)
            policy = configured_destinations(config).get(destination, {})
            if (not policy.get('approval_id') or not isinstance(policy.get('actors'), list)
                    or viewer not in policy['actors']):
                return None
            receipt = resolve_imported_task_receipt(ctx, task_id)
            task = ctx.store.get_entry(task_id)
            if (task.metadata.get('investigation_status') != 'completed' or task.stale
                    or receipt.get('admission_policies', {}).get(destination) != sha256(canonical(policy))
                    or receipt['capture_status'] != 'complete' or receipt.get('exit_code') != 0
                    or receipt.get('observer_complete') is not True or receipt.get('remote_input_unknown') is not False
                    or receipt.get('outbound') != [] or receipt['task_id'] != task_id):
                return None
            grants = receipt['inputs']
            if not 1 < len(grants) < _CAPTURE_LIMIT or grants[0]['name'] != 'mirror.json':
                return None
            sources = [('program', task_id, receipt['code_sha256'])]
            mirror = grants[0]
            reason = record_permission(ctx, viewer, mirror['identity'], mirror['sha256'], policy, destination,
                                       paired_method=bool(ctx.store.get_entry(mirror['identity']).metadata.get('method')))
            if reason:
                return None
            sources.append(('record', mirror['identity'], mirror['sha256']))
            for item in grants[1:]:
                sources.append(('file', item['identity'], item['sha256']))
                if config.datasets[item['identity']].get('share_scope', 'workspace') != 'workspace':
                    return None
            approved = {tuple(item) for item in policy['inputs']}
            if not set(sources).issubset(approved) or not set(receipt['opened_inputs']).issubset({g['identity'] for g in grants}):
                return None
            return receipt
    except (ImportError, LookupError, OSError, TypeError, ValueError, RuntimeError, AttributeError):
        return None
