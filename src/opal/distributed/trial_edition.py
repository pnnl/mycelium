"""Prepare, locally review and approve the exact destination edition of a verified trial.

The publisher and the authenticated browser share the same bounded projection. Both
reopen the execution and the selected method and compare the actual measured value.
Only an exact standing demonstration grant or an exact current reviewer receipt
clears the resulting bytes. Start with review_previews and eligibility_for_trial.
"""
import json
from pathlib import Path
import secrets

from opal.knowledge.authoritative_changes import effective_version, reviewer_authorized
from opal.knowledge.browser_basis import atomic_write, current_config
from opal.optimization.browser_queue import _allowed_file, _open_input
from opal.distributed.release_basis import Eligibility, configured_destinations, verified_trial_capture
from opal.distributed.relay_protocol import canonical, digest, require
from opal.distributed.trial_finding import finding_output, trial_material
from opal.distributed.trial_return import render_demo_return

HELD = (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError)


def _template(policy, method, data):
    options = policy['trial_editions']
    require(isinstance(options, list) and 0 < len(options) <= 32, 'invalid_trial_policy')
    selected = [item for item in options if item['method'] == method and item['input_id'] == data.identity
                and item['input_sha256'] == data.sha256]
    require(len(selected) == 1, 'no_exact_template')
    return selected[0]


def _reference(ctx, config, viewer, template):
    path, scope = _allowed_file(config, viewer, template['comparison_id'])
    require(scope == 'workspace', 'restricted_reference')
    with _open_input(ctx.data_dir, path) as stream:
        raw = stream.read(4097)
    require(len(raw) <= 4096, 'unbounded_comparison')
    return raw


def _candidate(ctx, entry, destination):
    task_id = entry.metadata['task_id']
    require(entry.source_user == 'system' and not entry.stale and entry.share_scope == 'workspace'
            and not entry.metadata.get('revoked') and entry.metadata.get('release_eligible') is not False
            and entry.entry_id == ctx.store.publication_entry_id('paired-trial-finding:' + task_id, 'finding'),
            'unbound_finding')
    material = trial_material(ctx, task_id)
    grant, receipt, data = material.admission, material.receipt, material.data
    address, network = material.method, material.network
    expected = finding_output(ctx, task_id, material)
    require(expected['content'] == entry.content and expected['derived_from'] == entry.derived_from
            and all(entry.metadata.get(k) == v for k,v in expected['metadata'].items() if k != 'pending_review'),
            'changed_finding')
    viewer = material.viewer
    config = current_config(ctx, viewer)
    policy = configured_destinations(config)[destination]
    if 'federation_feed' in policy:
        from opal.distributed.federation_publication import target
        route = dict(enabled=True, site=ctx.store.hub_id, workspace=ctx.workspace_id, network=target(policy)['registry_id'])
    else:
        route = policy['git_feed']
    require(route['enabled'] is True and route['site'] == ctx.store.hub_id != 'local'
            and route['workspace'] == ctx.workspace_id and route['network'] == network,
            'wrong_destination')
    require(verified_trial_capture(ctx, viewer, task_id, destination) == receipt, 'unapproved_capture')
    template = _template(policy, address, data)
    demo_policy = policy.get('demo_standing_approval')
    demo = (isinstance(demo_policy, dict) and demo_policy.get('mode') == 'demo'
            and isinstance(demo_policy.get('approval_id'), str) and bool(demo_policy['approval_id'].strip())
            and demo_policy.get('edition') == template and demo_policy.get('edition_sha256') == digest(canonical(template)))
    mirror = grant['mirror']
    grants = dict(invocation=grant['invocation'], task=task_id, revision=receipt['revision'],
                  code_sha256=grant['code_sha256'], input_versions={mirror['id']: mirror['sha256'], data.identity: data.sha256},
                  imported_mirror=dict(identity=mirror['id'], sha256=mirror['sha256'], method=address))
    raw = render_demo_return(approval=template, network=network, audience=destination, method=address,
                             method_body=material.method_body, input_id=data.identity, data=data.data, receipt=receipt,
                             output=material.output, grants=grants, demo=demo,
                             read_comparison=lambda: _reference(ctx, config, viewer, template))
    binding = dict(record=entry.entry_id, record_version=effective_version(entry), destination=destination,
                   policy=digest(canonical(policy)), approval=policy['approval_id'], edition_sha256=digest(raw),
                   basis=entry.metadata['imported_execution_sha256'], workspace=ctx.workspace_id, network=network)
    return raw, binding, policy, demo


def _reviewer(ctx, viewer, policy):
    config = ctx.store.current_browser_config()
    members = policy.get('trial_reviewers')
    return (reviewer_authorized(config, viewer) and isinstance(members, list) and viewer in members)


def _cleared(ctx, entry, binding, policy):
    if entry.metadata.get('pending_review'):
        return False
    rows = ctx.store._index.connection.execute(
        'SELECT event FROM local_changes WHERE entry_id=? ORDER BY sequence DESC', (entry.entry_id,))
    for row in rows:
        event = json.loads(row[0])
        action = event.get('action', {})
        if action.get('kind') == 'finding.review':
            actor = action['actor']
            if (action.get('edition') == {**binding, 'reviewer':actor}
                    and action.get('version') == effective_version(entry) and _reviewer(ctx, actor, policy)):
                return True
        elif set(event['effects']).intersection({'scientific', 'eligibility', 'staleness', 'review', 'attribution'}):
            break
    return False


def preview(ctx, viewer, entry, destination):
    """Return complete bytes and a reviewer-specific token after rechecking the current source and policy."""
    permitted = configured_destinations(current_config(ctx, viewer)).get(destination, {})
    require(_reviewer(ctx, viewer, permitted), 'review_unavailable')
    raw, binding, policy, demo = _candidate(ctx, entry, destination)
    require(not demo and _reviewer(ctx, viewer, policy) and not _cleared(ctx, entry, binding, policy),
            'review_unavailable')
    receipt = {**binding, 'reviewer': viewer}
    from opal.distributed.imported_trial_queue import _private_bytes, _private_directory
    path = Path(ctx.root) / 'trial-previews'
    require(path.resolve() == path.absolute(), 'unsafe_preview_storage')
    name = _private_directory(path) / digest(canonical(receipt))
    if name.exists():
        offered = json.loads(_private_bytes(name, 8192))
        require(offered['receipt'] == receipt, 'changed_preview')
    else:
        offered = dict(receipt=receipt, token=secrets.token_urlsafe(32))
        atomic_write(name, canonical(offered))
    return dict(destination=destination, edition_utf8=raw.decode(), token=offered['token']), receipt


def review_previews(ctx, viewer, entry):
    if not entry.metadata.get('imported_execution_sha256'):
        return []
    result = []
    for dest in configured_destinations(current_config(ctx, viewer)):
        try:
            item, _ = preview(ctx, viewer, entry, dest)
            result.append(item)
        except HELD:
            continue
    return result


def eligibility_for_trial(ctx, entry, destination):
    try:
        raw, binding, policy, demo = _candidate(ctx, entry, destination)
        if not demo and not _cleared(ctx, entry, binding, policy):
            return Eligibility(False, 'exact_local_review_required')
        parent = Path(ctx.root) / 'trial-editions'
        require(parent.absolute() == parent.resolve(), 'unsafe_storage')
        parent.mkdir(mode=0o700, exist_ok=True)
        path = parent / (digest(canonical([entry.entry_id, destination])) + '.json')
        task = ctx.store.get_entry(entry.metadata['task_id'])
        scope = json.loads(task.content)['scope']
        reader = scope.get('requested_by') or scope['consumer']
        notice = dict(reader=reader, role=ctx.store.current_browser_config().users[reader].get('role'), demo=demo)
        atomic_write(path, canonical({**binding, 'edition_utf8':raw.decode(), 'eligible':True, 'notice':notice}))
        return Eligibility(True, 'eligible', binding['edition_sha256'], path)
    except HELD:
        return Eligibility(False, 'unverified_basis_or_edition')


def retention_after_method_retirement(ctx, entry, destination, prior):
    """Recheck authority for a status-only notice about an already confirmed immutable trial result."""
    from opal.optimization.browser_queue import _fingerprint
    from opal.distributed.relay_protocol import ADDRESS
    try:
        if (entry.stale or entry.share_scope != 'workspace' or entry.metadata.get('revoked')
                or entry.metadata.get('release_eligible') is False or len(entry.derived_from) != 1
                or prior.get('local_version') != effective_version(entry) or not entry.metadata.get('imported_execution_sha256')):
            return False
        path = Path(ctx.root) / 'trial-editions' / (digest(canonical([entry.entry_id, destination])) + '.json')
        require(path.is_file() and path.absolute() == path.resolve(), 'missing_edition')
        saved = json.loads(path.read_bytes())
        raw = saved.pop('edition_utf8').encode()
        proof = saved.pop('notice')
        require(saved.pop('eligible') is True and saved['edition_sha256'] == prior['version'] == digest(raw)
                and saved['record_version'] == prior['local_version'] and saved['network'] == prior['network']
                and saved['workspace'] == ctx.workspace_id and saved['destination'] == destination
                and saved['record'] == entry.entry_id and saved['basis'] == entry.metadata['imported_execution_sha256'],
                'unconfirmed_edition')
        method, = json.loads(raw)['deps']
        source = ctx.store.get_entry(entry.derived_from[0])
        remote = source.metadata['remote']
        require(source.stale and source.source_user == 'remote_import' and not source.metadata.get('revoked')
                and remote['network'] == saved['network'] and {field: remote[field] for field in ADDRESS} == method,
                'unconfirmed_origin')
        from opal.distributed.relay_premises import _notices
        require(any(row['event']['kind'] in ('withdrawn', 'superseded') and row['event']['network'] == saved['network']
                    and all(row['event'][key] == method[key] for key in ADDRESS) for row in _notices(Path(ctx.root))),
                'unconfirmed_retirement')
        reader = proof['reader']
        config = current_config(ctx, reader)
        policy = configured_destinations(config)[destination]
        require(saved['policy'] == digest(canonical(policy)) and reader in policy['actors']
                and config.users[reader].get('role') == proof['role'], 'authority_changed')
        grant, = entry.metadata['trial_file_grants']
        template, = [item for item in policy['trial_editions'] if item['method'] == method and item['input_id'] == grant['id']]
        filename, scope = _allowed_file(config, reader, grant['id'])
        require(filename == Path(grant['path']) and scope == 'workspace', 'restricted_input')
        with _open_input(ctx.data_dir, filename) as stream:
            require(_fingerprint(stream) == template['input_sha256'], 'input_changed')
        if entry.metadata['trial_measurement']['value'] is not None:
            require(digest(_reference(ctx, config, reader, template)) == template['comparison_sha256'], 'comparison_changed')
        return proof['demo'] is True or _cleared(ctx, entry, saved, policy)
    except HELD:
        return False
