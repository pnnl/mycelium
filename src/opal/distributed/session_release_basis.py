"""Persist the complete observable session exposure for a conversational review.

A bounded review prompt can omit earlier or later activity in the same log.
At provider dispatch, capture the entire recorded prefix and the exact request.
Use snapshot_receipt when selecting injected records and review_capture at dispatch.
"""
import hashlib
import json
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write, canonical, sha256
from opal.distributed.release_basis import new_capture, record_exposure


def session_capture_enabled(config):
    from opal.distributed.release_basis import configured_destinations
    section = getattr(config, 'raw', {}).get('session_decisions', {})
    return bool(configured_destinations(config) or isinstance(section, dict) and section.get('enabled') is True)


def new_session_capture(config):
    state = new_capture(config)
    if state is None and session_capture_enabled(config):
        state = dict(schema=1, complete=False, private=False, unknown=False, overflow=False, items=[], policies={})
    return state


def review_state_for_operation(journal):
    """Resolve the exact protected capture the current prepared operation recorded before provider dispatch."""
    operation = journal.pending['operation_id']
    path = journal.path.parent / '.review-exposure' / (sha256(operation.encode()) + '.json')
    if path.resolve() != path.absolute() or not path.is_file():
        return None
    data = path.read_bytes()
    state = json.loads(data)
    if state['operation'] != operation or state['session'] != journal.path.name:
        return None
    with journal.guard.lock, journal.path.open('rb') as stream:
        return state if any(event.get('event') == 'review_provider_capture' and event.get('operation_id') == operation
                            and event.get('basis_sha256') == sha256(data) for event in map(json.loads, stream)) else None


def _source(store, viewer, entry_id, expected=None):
    current = store.get_visible_entry(entry_id, viewer)
    if current is None:
        return None
    entry = current.to_dict()
    if expected is not None and entry != expected:
        return None
    visible, private = store._index.lineage_access(entry_id, viewer)
    if not visible:
        return None
    inherited = bool(current.derived_from or current.metadata.get('remote')
                     or current.metadata.get('system_generated') or current.source_user in ('system', 'remote_import'))
    return dict(id=entry_id, version=sha256(canonical(entry)), scope='private' if private else current.share_scope,
                inherited=inherited)


def read_receipt(store, viewer, tool, result):
    """Bind a typed tool response to exactly the record edition that it returned."""
    receipt = dict(sources=[], unknown=True, bytes_sha256=sha256(result.encode()))
    try:
        value = json.loads(result)
        if tool == 'get_finding':
            projection = value
        elif tool == 'get_context':
            projection = value['entry']
            if (set(value) != {'entry', 'context_id', 'available_details'}
                    or value['context_id'] != 'ctx:' + projection['entry_id']
                    or value['available_details'] not in ([], ['investigation_notebook'])):
                return receipt
        elif tool in ('discover', 'get_network_context', 'read_entries'):
            projected = packet_receipt(store, viewer, {**value, 'routes': value.get('routes', [])})
            projected['bytes_sha256'] = receipt['bytes_sha256']
            return projected
        else:
            return receipt
        row = _source(store, viewer, projection['entry_id'], projection)
        if row is not None:
            receipt.update(sources=[row], unknown=False)
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        pass
    return receipt


def snapshot_receipt(store, viewer, records, payload, *, unknown=False):
    """Call under the selection lock with the very records from which the supplied bytes were built."""
    rows = [_source(store, viewer, entry_id, record.to_dict()) for entry_id, record in records.items()]
    return dict(sources=[row for row in rows if row], bytes_sha256=sha256(payload),
                unknown=unknown or None in rows)


def direction_receipt(store, viewer, block, selection):
    """Bind only the retained records selected for this speaker under the review lock."""
    records = {}
    private_jobs = []
    unknown = False
    for key, record in selection.records.items():
        if record is None:
            unknown = True
        elif record.share_scope == 'private' and record.entry_type == 'background_task':
            source = _private_job(store, viewer, record)
            if source:
                private_jobs.append(source)
            else:
                unknown = True
        else:
            records[key] = record
    receipt = snapshot_receipt(store, viewer, records, canonical(block), unknown=unknown)
    receipt['sources'].extend(private_jobs)
    for name, grant in selection.datasets.items():
        receipt['sources'].append(dict(kind='dataset', id=name, version=sha256(canonical(grant)),
                                       scope=grant['share_scope'], inherited=True))
    if block['objectives']:
        receipt['sources'].append(dict(kind='configuration', id='project_objectives',
                                       version=sha256(canonical(selection.objectives)),
                                       scope='workspace', inherited=False))
    return receipt


def _private_job(store, viewer, task):
    """A system-owned private job is readable by its consumer and always prevents external release."""
    from opal.networking.session_direction import _task_visible

    current = store.get_entry(task.entry_id).to_dict()
    if current != task.to_dict() or not _task_visible(store, current, viewer):
        return None
    return dict(id=task.entry_id, version=sha256(canonical(current)), scope='private', inherited=True)


def packet_receipt(store, viewer, packet):
    """Preserve versioned injected previews; opaque selection or relevance text still withholds a ruling."""
    payload = canonical(packet)
    receipt = dict(bytes_sha256=sha256(payload), sources=[], unknown=True)
    try:
        for item in [*packet['entries'], *packet['routes']]:
            entry = store.get_visible_entry(item['entry_id'], viewer)
            if entry is None:
                continue
            # The network reader stamps this exact serialization as source_version on each projection.
            version = sha256(json.dumps(entry.to_dict(), sort_keys=True).encode())
            if item.get('source_version') == version:
                source = _source(store, viewer, entry.entry_id, entry.to_dict())
                if source:
                    receipt['sources'].append(source)
    except (TypeError, KeyError, ValueError):
        pass
    return receipt


def prepared_receipt(store, viewer, snapshot, updates, inbox, message):
    by_id = {record.entry_id: record for record in snapshot}
    ids = {update.entry_id for update in updates} | {update.task_entry_id for update in updates if update.task_entry_id}
    records = {key: by_id[key] for key in ids if key in by_id}
    # The prepared inbox has its own composing operation with an unclassified exposure basis.
    return snapshot_receipt(store, viewer, records, message.encode(),
                            unknown=inbox is not None or set(records) != ids or not records)


def _apply_sources(state, receipt, payload):
    _apply_receipt(state, receipt, sha256(payload))


def _apply_receipt(state, receipt, expected_digest):
    if not isinstance(receipt, dict) or receipt.get('bytes_sha256') != expected_digest:
        state['unknown'] = True
        return
    if receipt.get('unknown') is not False or not isinstance(receipt.get('sources'), list):
        state['unknown'] = True
    for row in receipt.get('sources') or []:
        record_exposure(state, row.get('kind', 'record'), row.get('id'), row.get('version'), row.get('scope'))
        if row.get('inherited') is not False:
            pair = [row.get('id'), row.get('version')]
            inherited = state.setdefault('inherited', [])
            if pair not in inherited and len(inherited) < 256:
                inherited.append(pair)


def _capture_prefix(state, journal, viewer):
    initial = False
    digest = hashlib.sha256()
    with journal.guard.lock, journal.path.open('rb') as stream:
        for line in stream:
            offset = stream.tell() - len(line)
            digest.update(line)
            if not line.endswith(b'\n'):
                state['unknown'] = True
                break
            event = json.loads(line)
            kind = event.get('event')
            if kind == 'session_start':
                initial = (offset == 0 and event.get('user_id') == viewer and event.get('session_id') == journal.path.stem
                           and event.get('release_policies') == state['policies'])
            elif kind == 'turn':
                record_exposure(state, 'turn', str(offset), sha256(line), 'workspace')
                if 'release_exposure' in event:
                    _apply_sources(state, event['release_exposure'], event['content'].encode())
                elif event.get('role') != 'user':
                    # An assistant turn with no observed authoring inputs is opaque.
                    state['unknown'] = True
                if event.get('surfaced_delivery_ids') or event.get('tool_calls'):
                    state['unknown'] = True
            elif kind == 'browser_exposure':
                _apply_receipt(state, event.get('release_exposure'), event.get('bytes_sha256'))
                state['unknown'] = True
            elif kind == 'tool_call':
                _apply_sources(state, event.get('release_exposure'), event['result'].encode())
            elif kind == 'context_packet':
                _apply_sources(state, event.get('release_exposure'), canonical(event['packet']))
            elif kind not in ('session_end', 'session_idle', 'delivery_pull', 'review_requested',
                              'review_completed', 'review_prepared', 'review_failed', 'review_provider_capture'):
                state['unknown'] = True
        state.update(exposure_end=stream.tell(), prefix_sha256=digest.hexdigest())
    if not initial:
        state['unknown'] = True


def review_capture(journal, config, store, viewer, prior, referenced, direction, request, *,
                   injections=(), direction_receipts=(), decision_context=None, guidance_context=None, expected_prompt=None, expected_system=None):
    """Persist a protected provider receipt before dispatch, retaining restrictions over repeated attempts."""
    state = new_session_capture(config)
    if state is None or journal is None or not journal.pending:
        return
    _capture_prefix(state, journal, viewer)
    projections = [*prior, *referenced]
    if len(projections) != len(injections):
        state['unknown'] = True
    for item, receipt in zip(projections, injections):
        _apply_sources(state, receipt, canonical(item))
    if guidance_context:
        _apply_sources(state, guidance_context["receipt"], canonical(guidance_context["rows"]))
    if decision_context is not None:
        _apply_sources(state, decision_context.get('receipt'), canonical(decision_context['block']))
    if direction is not None:
        receipt = direction_receipts[0] if len(direction_receipts) == 1 else None
        _apply_sources(state, receipt, canonical(direction))
    state['provider_bound'] = bool(expected_prompt and expected_system
        and request.get('messages') == [dict(role='user', content=expected_prompt)]
        and request.get('system') == expected_system and isinstance(request.get('model'), str))
    if not state['provider_bound']:
        state['unknown'] = True
    body = canonical(request)
    identity = journal.pending['operation_id']
    directory = journal.path.parent / '.review-exposure'
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.resolve() != directory.absolute():
        raise ValueError('Invalid review exposure directory')
    key = sha256(identity.encode())
    path = directory / (key + '.json')
    state.update(viewer_role=getattr(config, 'users', {}).get(viewer, {}).get('role'),
                 operation=identity, viewer=viewer, session=journal.path.name,
                 through=journal.pending['through'], request_sha256=sha256(body))
    if path.exists():
        old = json.loads(path.read_bytes())
        for kind, source, version in old['items']:
            record_exposure(state, kind, source, version, 'workspace')
        for flag in ('private', 'unknown', 'overflow'):
            state[flag] = state[flag] or old[flag]
        if old.get('request_sha256') != state['request_sha256'] or old.get('policies') != state['policies']:
            state['unknown'] = True
    atomic_write(directory / (key + '-' + sha256(body) + '.bin'), body)
    state['complete'] = not state['unknown'] and not state['overflow']
    atomic_write(path, canonical(state))
    journal.append(dict(event='review_provider_capture', operation_id=identity, basis_sha256=sha256(canonical(state))))
