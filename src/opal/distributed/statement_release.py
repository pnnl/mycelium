"""Bind a session-authored decision to its review operation and exact release edition.

The trusted decision writer binds its completed write while the authenticated user's
review is still pending. The reader verifies the journal, original source versions,
current role and preapproved destination edition under the workspace lock.
Start with bind_review_statement and eligibility_for_statement.
"""
import hashlib
import json
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write, canonical, current_config, sha256
from opal.distributed.release_basis import Eligibility, configured_destinations, record_permission
from opal.distributed.relay_protocol import body as validate_body


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _stored(path):
    _require(path.resolve() == path.absolute(), 'unsafe_storage')
    return path.read_bytes()


def _directory(path):
    _require(path.resolve() == path.absolute(), 'unsafe_storage')
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _record_version(record):
    return sha256(canonical(record.to_dict()))


def statement_edition(record):
    """Project only the canonical decision fields covered by the named edition approval."""
    md = record.metadata
    if getattr(record, 'entry_type', None) in ('open_question', 'hypothesis'):
        from opal.knowledge.knowledge_store import current_plan, revised_text
        kind = 'question' if record.entry_type == 'open_question' else 'hypothesis'
        page = dict(type=kind, author=record.source_user, text=revised_text(record.entry_type, md) or record.content,
                    condition=current_plan(record.entry_type, md), limitations=md.get('limitations', ''),
                    method=None, result=None, decision=None, file_hashes=[], deps=[], links=[])
        return canonical(page)
    audience = md.get('intended_people') or md['audience']
    if isinstance(audience, str):
        audience = [audience]
    value = dict(type='decision', author=record.source_user, text=md['effective_text'],
                 condition=md['condition'], limitations=md.get('limitations', ''), method=None, result=None,
                 decision=dict(state=md['decision_state'], audience=audience, rationale=md['rationale']),
                 file_hashes=[], deps=[], links=[])
    data = canonical(value)
    validate_body(data, dict(kind='page', version=sha256(data), file_hashes=[], deps=[], links=[]))
    return data


def _operation(record):
    if record.entry_type in ('open_question', 'hypothesis'):
        return record.metadata.get('publication_operation')
    return record.metadata.get('session_review_operation')


def _binding_path(root, record):
    key = sha256(canonical([record.entry_id, _record_version(record)]))
    return _directory(root / 'statement-release') / (key + '.json')


def bind_review_statement(journal, store, viewer, record_id, *, source_excerpt):
    """Return whether this exact local ruling has a private binding, leaving incomplete local writes usable."""
    try:
        _bind_statement(journal, store, viewer, record_id, source_excerpt)
        return True
    except (OSError, LookupError, TypeError, ValueError, RuntimeError, AttributeError):
        return False


def _bind_statement(journal, store, viewer, record_id, source_excerpt):
    root = store.store_path.parent
    with store.locked(), journal.guard.lock:
        journal.refresh()
        request = journal.pending
        _require(request and journal.prepared and request['operation_id'] == journal.prepared['operation_id'],
                 'unprepared_statement')
        operation = request['operation_id']
        path = journal.path
        _require(path.parent == root / 'sessions' / viewer and path.resolve() == path.absolute(), 'wrong_session')
        record = store.get_visible_entry(record_id, viewer)
        _require(record and record.source_user == viewer and record.entry_type in ('decision', 'open_question', 'hypothesis')
                 and _operation(record) == operation
                 and record.metadata.get('session_id') == path.stem, 'unbound_statement')
        _require(isinstance(source_excerpt, str) and 0 < len(source_excerpt.strip()) <= 6000, 'missing_quote')
        quotes = [i for i, turn in enumerate(request['transcript'])
                  if turn['role'] == 'user' and source_excerpt in turn['content']]
        _require(len(quotes) == 1, 'ambiguous_quote')
        key = sha256(operation.encode())
        state = _stored(path.parent / '.review-exposure' / (key + '.json'))
        binding = dict(record=record_id, record_version=_record_version(record), viewer=viewer,
                       session=path.name, operation=operation, basis=sha256(state), turn=quotes[0],
                       quote=source_excerpt, edition_sha256=sha256(statement_edition(record)))
        target = _binding_path(root, record)
        data = canonical(binding)
        if target.exists():
            _require(_stored(target) == data, 'binding_changed')
        else:
            atomic_write(target, data)


def _verify_session(path, binding, state):
    _require(path.resolve() == path.absolute(), 'unsafe_storage')
    operation = binding['operation']
    digest = hashlib.sha256()
    cursor = 0
    evidence = []
    with path.open('rb') as stream:
        for line in stream:
            if cursor < state['exposure_end']:
                cursor += len(line)
                digest.update(line)
            event = json.loads(line)
            if event.get('operation_id') != operation:
                continue
            kind = event['event']
            if kind == 'review_requested':
                turns = event['transcript']
                turn = turns[binding['turn']]
                _require(turn['role'] == 'user' and binding['quote'] in turn['content']
                         and event['through'] == state['through'], 'unbound_quote')
            if kind == 'review_provider_capture':
                if event['basis_sha256'] != binding['basis']:
                    continue
            evidence.append(kind)
    _require(cursor == state['exposure_end'] and digest.hexdigest() == state['prefix_sha256'], 'changed_session')
    _require(evidence == ['review_requested', 'review_provider_capture', 'review_prepared', 'review_completed'],
             'unconfirmed_review')


def _decide(ctx, viewer, record_id, destination, *, prior=None, depth=0):
    config = current_config(ctx, viewer)
    policy = configured_destinations(config).get(destination, {})
    role = config.users[viewer].get('role')
    if (not role or not policy.get('approval_id') or not isinstance(policy.get('actors'), list)
            or viewer not in policy['actors'] or not isinstance(policy.get('statement_roles'), list)
            or role not in policy['statement_roles']):
        return Eligibility(False, 'no_destination_approval')
    record = prior if prior is not None else ctx.store.get_visible_entry(record_id, viewer)
    if not record or record.stale or record.share_scope != 'workspace' or record.source_user != viewer:
        return Eligibility(False, 'record_restricted')
    if record.entry_type not in ('decision', 'open_question', 'hypothesis') or record.metadata.get('remote') or record.metadata.get('system_generated'):
        return Eligibility(False, 'unbound_statement')
    root = Path(ctx.root)
    binding_path = _binding_path(root, record)
    if not binding_path.exists():
        return Eligibility(False, 'missing_capture')
    binding = json.loads(_stored(binding_path))
    session = binding['session']
    operation = binding['operation']
    _require(Path(session).name == session and binding['viewer'] == viewer and binding['record'] == record_id
             and binding['record_version'] == _record_version(record) and session == record.metadata['session_id'] + '.jsonl'
             and operation == _operation(record), 'binding_changed')
    session_path = root / 'sessions' / viewer / session
    key = sha256(operation.encode())
    directory = session_path.parent / '.review-exposure'
    raw = _stored(directory / (key + '.json'))
    state = json.loads(raw)
    _require(sha256(raw) == binding['basis'] and state['operation'] == operation
             and state['session'] == session and state['viewer'] == viewer, 'binding_changed')
    for flag in ('private', 'overflow', 'unknown'):
        if state.get(flag) is not False:
            return Eligibility(False, flag)
    if (state.get('schema') != 1 or state.get('complete') is not True or state.get('provider_bound') is not True
            or state.get('viewer_role') != role or state['policies'].get(destination) != sha256(canonical(policy))):
        return Eligibility(False, 'unverified_capture_or_policy')
    request = _stored(directory / (key + '-' + state['request_sha256'] + '.bin'))
    _require(sha256(request) == state['request_sha256'] and json.loads(request)['model'] == policy['model'],
             'unknown_provider')
    _verify_session(session_path, binding, state)
    approved = {tuple(i) for i in policy['inputs']}
    sources = set()
    for kind, identity, version in state['items']:
        if kind == 'turn':
            continue
        if kind == 'record' and identity == record_id and record.metadata.get('replaces_record_sha256') == version:
            predecessor = _prior_edition(ctx, record, binding, version)
            if depth >= 8 or not _decide(ctx, viewer, record_id, destination, prior=predecessor, depth=depth + 1).eligible:
                return Eligibility(False, 'inherited_basis_unknown')
            sources.add(identity)
            continue
        if (kind, identity, version) not in approved:
            return Eligibility(False, 'input_not_approved')
        if kind == 'configuration' and identity == 'project_objectives':
            if sha256(canonical(config.project_objectives)) != version:
                return Eligibility(False, 'input_changed')
            continue
        if kind != 'record':
            return Eligibility(False, 'unknown_source')
        reason = record_permission(ctx, viewer, identity, version, policy, destination)
        if reason:
            return Eligibility(False, reason)
        sources.add(identity)
    if not set(record.derived_from).issubset(sources):
        return Eligibility(False, 'inherited_basis_unknown')
    data = statement_edition(record)
    digest = sha256(data)
    if (digest != binding['edition_sha256'] or not isinstance(policy.get('statement_editions'), list)
            or digest not in policy['statement_editions']):
        return Eligibility(False, 'edition_not_approved')
    path = binding_path.with_suffix('.' + sha256(destination.encode()) + '.eligible.json')
    receipt = dict(record=record_id, record_version=_record_version(record), destination=destination,
                   policy=sha256(canonical(policy)), approval=policy['approval_id'], basis=binding['basis'],
                   actor=viewer, role=role, edition_utf8=data.decode(), edition_sha256=digest, eligible=True)
    atomic_write(path, canonical(receipt))
    return Eligibility(True, 'eligible', digest, path)


def _prior_edition(ctx, record, binding, version):
    from opal.knowledge.authoritative_changes import effective_version
    from opal.knowledge.knowledge_store import Entry
    name = sha256(canonical([record.entry_id, version, binding['operation']]))
    data = _stored(Path(ctx.root) / 'statement-release' / (name + '.prior.json'))
    _require(sha256(data) == version, 'unbound_prior')
    prior = Entry.from_dict(json.loads(data))
    command = ctx.store.get_publication(record.metadata['browser_revision'], 'receipt', source_user=record.source_user)
    _require(command and command.metadata.get('outcome') == 'applied' and command.metadata['target_id'] == record.entry_id
             and command.metadata['actor'] == record.source_user and prior.source_user == record.source_user
             and prior.entry_id == record.entry_id and prior.share_scope == record.share_scope
             and effective_version(prior) == record.metadata['replaces_version'], 'unbound_prior')
    return prior


def eligibility_for_statement(ctx, viewer, record_id, destination):
    """Resolve the current protected review binding and write an exact destination decision while locked."""
    try:
        with ctx.store.locked():
            return _decide(ctx, viewer, record_id, destination)
    except (OSError, IndexError, KeyError, TypeError, ValueError, RuntimeError, AttributeError):
        return Eligibility(False, 'unverified_basis_or_edition')
