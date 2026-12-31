"""Resolve exact source editions for scientific records nominated for federation.

Objectives and Signal strategies are deterministic projections of current, locally owned configuration.
A thread supplies its Germinate question only with a private receipt of the actual synthesis inputs.
Existing decisions, methods, findings and measured results retain their original release checks.
Start with materialize_directions and source_edition.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_registry import private_directory
from opal.distributed.federation_registry_schema import identifier
from opal.distributed.relay_protocol import MAX_BODY, body, canonical, digest, parse, require
from opal.distributed.release_basis import configured_destinations, eligibility_for_finding, eligibility_for_statement, observe_requests, record_permission


def _page(kind, author, text, condition='', limitations=''):
    return dict(type=kind, author=author, text=text, condition=condition, limitations=limitations,
                method=None, result=None, decision=None, links=[], deps=[], file_hashes=[])


def _directions(config):
    raw = config.raw
    for row in raw.get('project', {}).get('objectives', []):
        if isinstance(row, dict) and row.get('owner') and 'adopted_from' not in row:
            yield 'objective', row, row.get('outcome')
    for row in raw.get('signal', {}).get('communication_strategies', []):
        if isinstance(row, dict):
            yield 'communication_strategy', row, row.get('text')


def _direction(config, kind, row, text):
    require(identifier(row['id']) and row['owner'] in config.users, 'unowned_direction')
    direction = {key: row[key] for key in ('owner', 'applicability')}
    if kind == 'communication_strategy':
        direction.update({key: row[key] for key in ('action', 'recipient_role', 'expires_at')})
    page = _page(kind, row['owner'], text, row['applicability'], row['limitations'])
    page[kind] = direction
    raw = canonical(page)
    body(raw, dict(kind='page', version=digest(raw), deps=[], links=[], file_hashes=[]))
    return page


def materialize_directions(ctx):
    """Persist the current source fields of named locally approved objectives and Signal strategies."""
    config = ctx.store.current_browser_config()
    for kind, row, text in _directions(config):
        try:
            page = _direction(config, kind, row, text)
        except (KeyError, TypeError, ValueError):
            continue
        locator = dict(kind=kind, id=row['id'])
        operation = 'federation-direction:' + digest(canonical([ctx.workspace_id, locator]))
        owner = row['owner']
        source = ctx.store.get_publication(operation, 'direction', source_user=owner)
        fields = dict(effective_text=text, limitations=page['limitations'], **{kind: page[kind]})
        if source is None:
            output = dict(output_id='direction', entry_type=kind, content=text,
                          metadata=dict(federation_direction=locator, **fields))
            ctx.store.publish(operation, [output], source_user=owner)
        elif any(source.metadata.get(key) != value for key, value in fields.items()):
            ctx.store.update_entry_metadata_fields(source.entry_id, fields)


def _configured(ctx, entry):
    config = ctx.store.current_browser_config()
    loc = entry.metadata['federation_direction']
    kind = entry.entry_type
    rows = [(item, text) for key, item, text in _directions(config) if kind == key and item['id'] == loc['id']]
    require(len(rows) == 1 and loc['kind'] == kind, 'retired_direction')
    row, text = rows[0]
    page = _direction(config, kind, row, text)
    operation = 'federation-direction:' + digest(canonical([ctx.workspace_id, loc]))
    require(entry.entry_id == ctx.store.publication_entry_id(operation, 'direction', source_user=row['owner'])
            and entry.source_user == row['owner'] and not entry.derived_from and entry.metadata[kind] == page[kind]
            and entry.metadata['effective_text'] == text and entry.metadata['limitations'] == page['limitations'],
            'direction_changed')
    if kind == 'communication_strategy':
        expiration = datetime.strptime(page[kind]['expires_at'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
        require(datetime.now(timezone.utc) < expiration, 'strategy_expired')
    return page, digest(canonical([loc, page]))


def _capture_dir(root):
    return private_directory(Path(root) / 'federation-question-captures')


def synthesize_question(store, root, context, entries, stand_ins, prompt, schema, complete, captured):
    """Observe the actual provider request producing a new thread's open question and bind every input."""
    try:
        config = store.current_browser_config()
        enabled = any('federation_feed' in p for p in configured_destinations(config).values())
    except (LookupError, AttributeError):
        enabled = False
    if not enabled:
        return complete(prompt, schema, 'thread_batch_synthesis')
    requests = []
    with observe_requests(lambda value: requests.append(canonical(value))):
        answer = complete(prompt, schema, 'thread_batch_synthesis')
    if len(requests) != 1 or len(requests[0]) > 256 * 1024:
        return answer
    request = json.loads(requests[0])
    supported = (request.get('system') == '' and request.get('messages') == [dict(role='user', content=prompt)]
                 and set(request) <= {'model', 'system', 'messages', 'max_tokens', 'thinking', 'output_config'}
                 and request.get('thinking', {'type':'adaptive'}) == {'type':'adaptive'}
                 and request.get('output_config', {'effort':'high'}) in ({'effort':'high'}, {'effort':'xhigh'})
                 and not context.existing_threads and not context.prior_progress and not stand_ins)
    if not supported:
        return answer
    versions = {e.entry_id: digest(canonical(e.to_dict())) for e in entries}
    capture = dict(format=1, request=request, sources=versions, project_description=context.project_description,
                   objectives=[asdict(i) for i in context.objectives], response_digest=digest(canonical(answer)),
                   policies={d: digest(canonical(p)) for d, p in configured_destinations(config).items()})
    raw = canonical(capture)
    if len(raw) <= 400 * 1024:
        token = digest(raw)
        atomic_write(_capture_dir(root) / token, raw)
        captured['question_capture'] = token
    return answer


def bind_question_sources(store, root, prepared, updates, entries):
    """Bind each persisted thread's exact model-authored question to its immutable synthesis receipt."""
    token = prepared.metadata.get('question_capture')
    if token is None:
        return
    for update, entry_id in zip(updates, entries, strict=True):
        proof = dict(prepared=prepared.entry_id, capture=token, version=update.material_version,
                     question=update.open_question)
        atomic_write(_capture_dir(root) / (entry_id + '.json'), canonical(proof))


def _question(ctx, entry, destination, policy, reviewer):
    from opal.networking.pollinate_batch_runtime import _normalize_objectives

    directory = _capture_dir(ctx.root)
    proof_path = directory / (entry.entry_id + '.json')
    require(proof_path.is_file(), 'missing_question_capture')
    ctx.store._index.ensure()
    latest = ctx.store._index.connection.execute('SELECT entry_id FROM thread_latest WHERE thread_id=?',
                                                 (entry.metadata['thread_state']['thread_id'],)).fetchone()
    require(latest is not None and latest[0] == entry.entry_id, 'superseded_question')
    proof = json.loads(proof_path.read_bytes())
    prepared = ctx.store.get_entry(proof['prepared'])
    require(prepared.metadata['origin'] == 'pollinate_prepared' and prepared.source_user == 'system'
            and prepared.metadata['question_capture'] == proof['capture'] and not prepared.stale
            and entry.entry_id == ctx.store.publication_entry_id('thread-version:' + proof['version'], 'thread')
            and entry.metadata['thread_state']['open_question'] == proof['question'], 'changed_question_capture')
    raw = (directory / proof['capture']).read_bytes()
    require(digest(raw) == proof['capture'], 'changed_question_capture')
    capture = json.loads(raw)
    config = ctx.store.current_browser_config()
    require(capture['policies'].get(destination) == digest(canonical(policy))
            and capture['request']['model'] == policy.get('model')
            and capture['project_description'] == config.project_description
            and canonical(capture['objectives']) == canonical([asdict(o) for o in _normalize_objectives(config.project_objectives)]),
            'changed_question_basis')
    approved = {tuple(item) for item in policy.get('inputs', [])}
    require(('configuration', 'question_context', digest(canonical([capture['project_description'], capture['objectives']])))
            in approved, 'unapproved_question_context')
    for key, version in capture['sources'].items():
        source = ctx.store.get_entry(key)
        require(not source.metadata.get('pending_review') and not source.metadata.get('from_intent_review')
                and not source.metadata.get('capture') == 'inferred' and not source.metadata.get('browser_contribution'),
                'unverified_source_history')
        require(('record', key, version) in approved, 'input_not_approved')
        reason = record_permission(ctx, reviewer, key, version, policy, destination)
        require(reason is None, reason or 'restricted_input')
    require(set(entry.derived_from).issubset(capture['sources']), 'unverified_question_dependency')
    return _page('question', 'system', proof['question'], limitations='Open question from the originating workspace.'), digest(raw)


def source_edition(ctx, entry, destination, policy, reviewer):
    """Reconstruct a current eligible edition exclusively from its authoritative producer and complete inputs."""
    require(entry.source_hub == ctx.store.hub_id and entry.source_user != 'remote_import' and not entry.metadata.get('remote')
            and not entry.stale and entry.share_scope == 'workspace' and not entry.metadata.get('revoked')
            and entry.metadata.get('release_eligible') is not False and not entry.metadata.get('pending_review')
            and not entry.metadata.get('resolved_by_session_id'), 'record_restricted')
    require(ctx.store.get_visible_entry(entry.entry_id, reviewer) is not None, 'record_restricted')
    if entry.entry_type in ('objective', 'communication_strategy'):
        return _configured(ctx, entry)
    if entry.entry_type == 'finding' and 'federation_method_document' in entry.metadata:
        from opal.distributed.federation_method_documents import current_method
        return current_method(ctx, entry, destination)
    if entry.entry_type == 'finding' and 'federation_feature_report' in entry.metadata:
        from opal.distributed.federation_feature_reports import feature_edition
        return feature_edition(ctx, entry, destination, policy)
    if entry.entry_type == 'thread':
        return _question(ctx, entry, destination, policy, reviewer)
    if entry.entry_type not in ('decision', 'finding', 'open_question', 'hypothesis'):
        raise ValueError('unsupported_release_source')
    reader = eligibility_for_finding if entry.entry_type == 'finding' else eligibility_for_statement
    decision = reader(ctx, entry.source_user, entry.entry_id, destination)
    require(decision.eligible, decision.reason)
    receipt = json.loads(decision.decision_path.read_bytes())
    raw = receipt['edition_utf8'].encode()
    require(receipt['record'] == entry.entry_id and receipt['destination'] == destination and receipt['eligible']
            and receipt['policy'] == digest(canonical(policy)) and digest(raw) == receipt['edition_sha256'] == decision.digest,
            'changed_source_decision')
    page = parse(raw, MAX_BODY)
    if set(page) == {'value', 'unit', 'limitation'} and entry.entry_type == 'finding':
        page = _page('finding', entry.source_user, f"{page['value']} {page['unit']}", limitations=page['limitation'])
    return page, digest(canonical(receipt))


def pinned_enterprise_method(ctx, mirror, *, viewer=None):
    """Read the canonical authorized receiver bytes, validated Git history and exact predecessor for a local trial."""
    from opal.distributed.federation_access import can_read
    from opal.distributed.federation_dispatch import task_ready
    from opal.distributed.federation_subscriptions import configuration, journal

    registry, _ = configuration(ctx)
    require(task_ready(ctx, mirror, viewer=viewer), 'method_feed_unavailable')
    with journal(ctx, registry) as (_, db):
        saved = db.execute('SELECT edition,body FROM editions WHERE mirror=?', (mirror.entry_id,)).fetchone()
        require(saved is not None and can_read(ctx.root, saved['edition'], viewer or ''), 'method_unavailable')
        edition = json.loads(saved['edition'])
        raw = saved['body']
        page = parse(raw, MAX_BODY)
        remote = mirror.metadata['remote']
        require(edition[0] == registry and edition[4] == digest(raw) and mirror.entry_type == page['type'] == 'finding'
                and page['text'] == mirror.content and page['author'] == remote['author'] and page['method']
                and page['method'] == mirror.metadata['method'] and not page['deps'], 'unverified_method_origin')
        if page['links']:
            require(len(page['links']) == 1 and page['links'][0]['relation'] == 'refines', 'unverified_method_lineage')
            previous = page['links'][0]['target']
            old_key = canonical([*edition[:3], previous['page'], previous['version']]).decode()
            # Both original wire references must occur on the same independently verified feed.
            candidates = db.execute("""SELECT notice.header AS notice, release.header AS release
                FROM receipts notice JOIN receipts release ON notice.feed=release.feed
                WHERE notice.edition=? AND notice.kind='superseded' AND release.edition=? AND release.kind='page'""",
                (old_key, saved['edition']))
            matched = False
            for row in candidates:
                notice, posted = json.loads(row['notice']), json.loads(row['release'])
                if (all(notice[k] == v for k, v in previous.items()) and
                        all(posted[k] == v for k, v in notice['replacement'].items())):
                    matched = True
                    break
            require(matched, 'unconfirmed_supersession')
    return registry, dict(site=edition[1], workspace=edition[2], page=edition[3], version=edition[4]), raw
