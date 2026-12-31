"""Authenticate cross-site questions and releases under the separate transport UID.

A signed and encrypted request carries a short-lived assertion for exactly one project,
feed, edition, person, purpose and receiving service. Both sites fetch fresh registry and Git
authority, including withdrawals. Only the selected HTTPS route receives the opaque packet.
The worker socket dispatches peer_decision and never returns signing or decryption keys.
"""
import asyncio
import base64
from pathlib import Path
import secrets
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_access import edition_key
from opal.distributed.federation_exchange import validate_peer_reply
from opal.distributed.federation_feed import _next_commits, _revision
from opal.distributed.federation_peer_wire import call_mcp, check_enrollment, open_message, seal, validate_payload
from opal.distributed.federation_registry import authorized_feed, git_cache, private_directory, private_json, registry_lock, verify_authority
from opal.distributed.federation_registry_bridge import _select_binding, feed_descriptor
from opal.distributed.federation_registry_schema import exact, identifier, origin
from opal.distributed.relay_git import request_deadline
from opal.distributed.relay_protocol import MAX_BODY, MAX_EVENTS, SHA256, announcement, body, canonical, digest, require

CONFIG_DIR = Path('/etc/mycelium/transport')
ROUTE = {'registry_id','projection_id','feed_id','edition'}
CALLER = {'organization_id','workspace_id','service_identity','subject_id'}
REQUEST = {'protocol','nonce','issued','issuer','audience','endpoint_hash','registry_id','principal','operation','payload'}


def _check_principal(p):
    exact(p, ROUTE | CALLER)
    edition_key(p['edition'])
    require(all(identifier(p[k]) for k in (ROUTE | CALLER) - {'edition'})
            and p['edition'][0] == p['registry_id'] and p['projection_id'] != 'public', 'peer_authority_unavailable')


def _live(config, local_workspace, principal, *, local_routes):
    _check_principal(principal)
    binding = dict(workspace_id=local_workspace, registry_id=principal['registry_id'], projection_id=principal['projection_id'])
    trust, state = _select_binding(config, binding)
    view, grants = verify_authority(trust, state, local_routes=local_routes)
    return trust, state, view, grants


def _members(view, principal):
    feed = view['feeds'].get(principal['feed_id'])
    edition = principal['edition']
    require(feed and origin(feed) == tuple(edition[1:3]) and feed['audience'] == principal['projection_id'],
            'peer_authority_unavailable')
    members = {row['service_identity']: row for row in view['members']}
    source, caller = members[feed['writer_identity']], members[principal['service_identity']]
    require(source != caller and origin(caller) == (principal['organization_id'], principal['workspace_id'])
            and principal['subject_id'] in caller['subjects'] and 1 in source['protocol_versions']
            and 1 in caller['protocol_versions'], 'peer_authority_unavailable')
    return feed, source, caller


def _published(trust, state, descriptor, edition, local_routes):
    feed = feed_descriptor(state, trust, descriptor)
    folder = private_directory(Path(state) / ('feed-' + feed['feed_id']))
    with registry_lock(folder), request_deadline():
        git = git_cache(folder / 'git', feed['url'], trust, local_routes)
        head = git.tip()
        pin_path = folder / 'peer-head.json'
        saved = private_json(pin_path) if pin_path.exists() else None
        require(all(git.descendant(pin, head) for pin in (feed['initial_commit'], *feed.get('required_pins', ()))),
                'peer_history_rewound')
        network = feed.get('wire_network', trust['registry_id'])
        if saved:
            previous = saved['commit']
            tree, raw = git.validate_history(previous, previous)
            lines = raw.splitlines()
        else:
            previous = feed['initial_commit']
            tree, lines = _revision(git, feed, network, None, previous, 0)
        for commit in _next_commits(git, previous, head):
            tree, lines = _revision(git, feed, network, previous, commit, len(lines))
            previous = commit
            # Preserve verified progress if a long history needs several bounded requests.
            atomic_write(pin_path, canonical(dict(commit=previous)))
        require(previous == head, 'peer_temporarily_unavailable')
        require(len(lines) <= MAX_EVENTS, 'peer_history_unavailable')
        page = None
        withdrawn = False
        for index, line in enumerate(lines, 1):
            event = announcement(line, network=network, site=feed['site'],
                                 workspace=feed['workspace'], sequence=index)
            if [event['page'], event['version']] == edition[3:]:
                if event['kind'] == 'page':
                    page = event
                if event['kind'] == 'withdrawn':
                    withdrawn = True
        atomic_write(pin_path, canonical(dict(commit=head)))
        require(page and not withdrawn, 'peer_edition_unavailable')
        raw = git.path(tree, f"pages/{edition[3]}@{edition[4]}.json", MAX_BODY)
        body(raw, page)


def _source_binding(config, workspace_id, p, local_routes):
    trust, state, view, grants = _live(config, workspace_id, p, local_routes=local_routes)
    feed, source, caller = _members(view, p)
    require(trust['service_identity'] == source['service_identity'] and origin(trust) == origin(source),
            'peer_authority_unavailable')
    _published(trust, state, feed, p['edition'], local_routes)
    return source, caller, view, grants


def _reply(view, grants, workspace_id, **result):
    return dict(workspace_id=workspace_id, registry_id=view['registry_id'], projection_id=view['projection_id'],
                grants=grants, observed_at=view['observed_at'], authorized=True, **result)


def _check_clearance(keys, workspace, action, envelope, principal):
    exact(envelope, {'message','signature'})
    m = envelope['message']
    exact(m, {'format','workspace','action','subject','content','reviewer','expires'})
    require(type(m['format']) is int and m['format'] == 1 and m['action'] == action and m['workspace'] == workspace
            and type(m['expires']) is int and time.time() < m['expires'] and identifier(m['reviewer']),
            'peer_clearance_unavailable')
    key = keys['reviewers'][principal['registry_id']][principal['projection_id']][action][m['reviewer']]
    signer = Ed25519PublicKey.from_public_bytes(base64.b64decode(key, validate=True))
    signer.verify(base64.b64decode(envelope['signature'], validate=True), canonical(m))
    return m


def _outbound(config, request, keys, local_routes):
    exact(request, {'workspace_id','purpose','registry_id','projection_id','feed_id','edition','target','viewer',
                    'operation','payload','clearance'})
    operation, payload, viewer = request['operation'], request['payload'], request['viewer']
    validate_payload(operation, payload)
    require(identifier(viewer), 'peer_authority_unavailable')
    ws = request['workspace_id']
    trust, state = _select_binding(config, request)
    subject = trust['subjects'][viewer]
    p = {k: request[k] for k in ROUTE}
    p.update({k: trust[k] for k in ('organization_id','workspace_id','service_identity')}, subject_id=subject['subject_id'])
    _check_principal(p)
    m = _check_clearance(keys, ws, 'ask', request['clearance'], p)
    require(m['subject'] == dict(viewer=viewer, service_identity=request['target'], **{k:p[k] for k in ROUTE}),
            'wrong_question_clearance')
    approved = m['content']
    require(approved['request_id'] == payload['request_id'] and
            (operation != 'ask_about_record' or (approved['question'] == payload['question']
                                                 and approved['deadline'] == payload['deadline'])), 'wrong_question_clearance')
    view, grants = verify_authority(trust, state, local_routes=local_routes)
    authorized_feed(trust, view, grants, p['feed_id'], 'ask', viewer)
    require(m['reviewer'] in grants[p['feed_id']], 'peer_reviewer_unavailable')
    feed, source, _ = _members(view, p)
    require(source['service_identity'] == request['target'] and subject['organization_id'] == trust['organization_id'],
            'peer_authority_changed')
    _published(trust, state, feed, p['edition'], local_routes)
    return p, source, view, grants


def _send(config, request, key_path, local_routes, http_transport):
    keys = private_json(key_path)
    p, source, _, _ = _outbound(config, request, keys, local_routes)
    m = dict(protocol=1, issued=int(time.time()), nonce=secrets.token_hex(32), issuer=p['service_identity'],
             audience=source['service_identity'], endpoint_hash=digest(source['endpoint'].encode()), registry_id=p['registry_id'],
             principal=p, operation=request['operation'], payload=request['payload'])
    packet = seal(keys, m, m['audience'])
    encrypted = asyncio.run(call_mcp(source['endpoint'], m['operation'], packet, transport=http_transport))
    keys = private_json(key_path)
    answer = open_message(keys, encrypted)
    exact(answer, {'protocol','issuer','audience','registry_id','request_sha256','reply'})
    require(type(answer['protocol']) is int and answer['protocol'] == 1 and answer['issuer'] == m['audience']
            and answer['audience'] == m['issuer'] and answer['registry_id'] == p['registry_id']
            and answer['request_sha256'] == digest(canonical(m)) and time.time() < m['issued'] + 60, 'wrong_peer_reply')
    validate_peer_reply(answer['reply'], m['payload']['request_id'], p['edition'])
    latest, current_source, view, grants = _outbound(config, request, keys, local_routes)
    require(latest == p and current_source == source, 'peer_authority_changed')
    return _reply(view, grants, request['workspace_id'], reply=answer['reply'])


def _received(config, request, keys, local_routes):
    m = open_message(keys, request['packet'])
    exact(m, REQUEST)
    p = m['principal']
    _check_principal(p)
    validate_payload(m['operation'], m['payload'])
    require(type(m['protocol']) is int and m['protocol'] == 1 and m['operation'] == request['operation']
            and type(m['issued']) is int and m['issued'] <= time.time() < m['issued'] + 60
            and isinstance(m['nonce'], str) and SHA256.fullmatch(m['nonce'])
            and m['issuer'] == p['service_identity'] and m['registry_id'] == p['registry_id']
            and m['endpoint_hash'] == request['endpoint_hash'], 'invalid_peer_delegation')
    source, caller, view, grants = _source_binding(config, request['workspace_id'], p, local_routes)
    require(m['audience'] == source['service_identity'] and m['endpoint_hash'] == digest(source['endpoint'].encode()),
            'peer_route_changed')
    if request['purpose'] == 'peer_open':
        return _reply(view, grants, request['workspace_id'], principal=p, payload=m['payload'])
    answer = validate_peer_reply(request['reply'], m['payload']['request_id'], p['edition'])
    if answer['status'] == 'answered':
        allowed = _check_clearance(keys, request['workspace_id'], 'answer', request['clearance'], p)
        content = allowed['content']
        require(allowed['subject'] == p and allowed['reviewer'] in grants[p['feed_id']]
                and allowed['reviewer'] == answer['answer']['author']
                and content['request_id'] == answer['request_id'] and content['answer'] == answer['answer'],
                'wrong_answer_clearance')
    else:
        require(request['clearance'] is None, 'unexpected_answer_clearance')
    proof = dict(protocol=1, registry_id=p['registry_id'], issuer=m['audience'], audience=caller['service_identity'],
                 request_sha256=digest(canonical(m)), reply=answer)
    return _reply(view, grants, request['workspace_id'], packet=seal(keys, proof, m['issuer']))


def peer_decision(config, request, *, local_routes=None, key_dir=CONFIG_DIR, http_transport=None):
    """Resolve a worker request using only local keys, trusted registry routes and freshly fetched feed state."""
    purpose, ws = request['purpose'], request['workspace_id']
    require(identifier(ws), 'invalid_local_peer_workspace')
    key_path = key_dir / ('peer-' + ws + '.json')
    if purpose == 'peer_send':
        return _send(config, request, key_path, local_routes, http_transport)
    keys = private_json(key_path)
    if purpose == 'peer_check':
        exact(request, {'workspace_id','registry_id','projection_id','principal','purpose'})
        p = request['principal']
        require(all(p[k] == request[k] for k in ('registry_id','projection_id')), 'invalid_peer_binding')
        source, caller, view, grants = _source_binding(config, ws, p, local_routes)
        check_enrollment(keys, p['registry_id'], source['service_identity'], caller['service_identity'])
        return _reply(view, grants, ws)
    fields = {'purpose','workspace_id','operation','endpoint_hash','packet'}
    if purpose == 'peer_reply':
        fields.update(('reply', 'clearance'))
    exact(request, fields)
    require(purpose in ('peer_open','peer_reply'), 'invalid_peer_operation')
    return _received(config, request, keys, local_routes)
