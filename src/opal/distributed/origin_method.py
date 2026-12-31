"""Produce an attributable paired-measurement method from an explicitly approved local input.

This bounded writer reads one current workspace dataset and one configured integer
offset. It executes the numerical procedure, retains its local calculation and emits
only its fixed procedure and permitted fingerprint. A replacement must name the
previous edition and match the authenticated owner's wording and protected action.
"""
import json
from pathlib import Path

from opal.knowledge.authoritative_changes import effective_version, reviewer_authorized
from opal.knowledge.browser_basis import atomic_write, current_config
from opal.optimization.browser_queue import _allowed_file, _open_input
from opal.distributed.imported_trial_queue import _private_bytes, _private_directory
from opal.distributed.relay_protocol import body, canonical, digest, require
from opal.distributed.release_basis import Eligibility, configured_destinations
from opal.distributed.trial_return import _independent_measurement


def method_page(offset, file_hashes, predecessor=None):
    """Return the fixed scientific edition of this local paired-measurement procedure."""
    return dict(type='finding', author='system',
                text=f'Apply an after-reading offset of {offset} reading units and take the signed median paired change.',
                condition='One integer before and after reading per pair.',
                limitations='The procedure describes only the declared paired measurements.',
                method=dict(purpose='Summarize signed paired measurement changes.',
                            inputs=['One row per pair with integer before and after readings.'],
                            procedure=['Subtract the recorded offset from each after reading.',
                                       'Subtract its paired before reading and take the median of the differences.'],
                            limits=['Missing pairs preclude a numerical comparison.'],
                            parameters=dict(after_offset=offset)), result=None, decision=None,
                file_hashes=file_hashes, deps=[], links=[dict(relation='refines', target=predecessor)] if predecessor else [])


def _project(ctx, destination, policy, spec):
    viewer = spec['beneficiary']
    config = current_config(ctx, viewer)
    if 'federation_feed' in policy:
        from opal.distributed.federation_publication import target
        route = dict(enabled=True, site=ctx.store.hub_id, workspace=ctx.workspace_id, network=target(policy)['registry_id'])
    else:
        route = policy['git_feed']
    require(route['enabled'] is True and route['site'] == ctx.store.hub_id != 'local'
            and route['workspace'] == ctx.workspace_id and route['network']
            and spec['audience'] == destination and spec['network'] == route['network']
            and isinstance(policy.get('approval_id'), str) and bool(policy['approval_id'].strip())
            and isinstance(policy['actors'], list) and viewer in policy['actors']
            and config.users[viewer].get('role') == spec['role'] and bool(spec['role'])
            and spec['template'] == 'paired-median-method-v1', 'method_not_authorized')
    filename, scope = _allowed_file(config, viewer, spec['input_id'])
    require(scope == 'workspace', 'private_method_input')
    with _open_input(ctx.data_dir, filename) as stream:
        source = stream.read(4 * 1024 * 1024 + 1)
    fingerprint = digest(source)
    require(fingerprint == spec['input_sha256'] and spec['released_file_hashes'] in ([], [fingerprint]),
            'method_input_changed')
    computed = _independent_measurement(source, spec['after_offset'])
    predecessor = None
    if 'replaces' in spec:
        predecessor = dict(site=route['site'], workspace=route['workspace'], page=spec['replaces'],
                           version=spec['replaces_edition'])
    page = method_page(spec['after_offset'], spec['released_file_hashes'], predecessor)
    raw = canonical(page)
    require(digest(raw) == spec['edition_sha256'], 'method_edition_not_approved')
    body(raw, dict(kind='page', version=digest(raw), file_hashes=page['file_hashes'], links=page['links'], deps=[]))
    return raw, dict(template=spec['template'], input_id=spec['input_id'], input_sha256=fingerprint,
                     after_offset=spec['after_offset'], computed=computed, policy=digest(canonical(policy)),
                     destination=destination, beneficiary=viewer, role=spec['role'], edition_sha256=digest(raw))


def _vault(ctx):
    path = Path(ctx.root) / 'origin-methods'
    require(path.resolve() == path.absolute(), 'unsafe_method_vault')
    return _private_directory(path)


def _save(ctx, key, record):
    path = _vault(ctx) / digest(key.encode())
    encoded = canonical(record)
    if path.exists():
        require(_private_bytes(path, 65536) == encoded, 'changed_method_capture')
    else:
        atomic_write(path, encoded)


def persist_origin_method(ctx, destination, spec):
    """Materialize a current configured method with a protected calculation before its first publication."""
    with ctx.store.locked():
        policy = configured_destinations(ctx.store.current_browser_config())[destination]
        require(spec in policy['origin_methods'] and 'replaces' not in spec, 'missing_origin_grant')
        raw, capture = _project(ctx, destination, policy, spec)
        operation = 'origin-method:' + digest(canonical([ctx.workspace_id, destination, spec]))
        key = ctx.store.publication_entry_id(operation, 'method')
        _save(ctx, key, {**capture, 'operation':operation, 'record':key})
        page = json.loads(raw)
        output = dict(output_id='method', entry_type='finding', content=page['text'], share_scope='workspace',
                      metadata=dict(system_generated=True, derived_from_user=spec['beneficiary'],
                                    method=page['method'], origin_method=True))
        ctx.store.publish(operation, [output], source_user='system')
        return key


def _predecessor_policy_matches(policy_hash, policy, predecessor):
    """Allow newly appended exact correction grants for this method while preserving prior authority."""
    if digest(canonical(policy)) == policy_hash:
        return True
    grants = policy['origin_methods']
    for length in range(len(grants) - 1, 0, -1):
        if grants[length].get('replaces') != predecessor:
            return False
        if digest(canonical({**policy, 'origin_methods': grants[:length]})) == policy_hash:
            return True
    return False


def _replacement(ctx, entry, spec, capture, raw, policy):
    old_id = entry.metadata['replacement_intent']['target_id']
    old = ctx.store.get_entry(old_id)
    old_capture = json.loads(_private_bytes(_vault(ctx) / digest(old_id.encode()), 65536))
    intent = ctx.store.exact_finding_replacement(old, entry)
    require(intent and (intent['authority'] == 'beneficiary' and intent['actor'] == spec['beneficiary']
            or intent['authority'] == 'reviewer' and reviewer_authorized(
                current_config(ctx, intent['actor']), intent['actor'])), 'unverified_replace_actor')
    require(old.share_scope == 'workspace' and not old.metadata.get('revoked')
            and old.metadata.get('release_eligible') is not False
            and old.metadata.get('replaced_by') == entry.entry_id and old.stale
            and intent['target_version'] == effective_version(old)
            and entry.derived_from == [old_id] and spec['replaces'] == old_id
            and old_capture['edition_sha256'] == spec['replaces_edition']
            and old_capture['destination'] == capture['destination']
            and old_capture['input_sha256'] == capture['input_sha256']
            and old_capture['beneficiary'] == capture['beneficiary']
            and old_capture['role'] == capture['role'] and _predecessor_policy_matches(old_capture['policy'], policy, old_id)
            and entry.content == json.loads(raw)['text'], 'unverified_replacement')
    # No user-supplied correction text, reason, extra evidence or inherited result
    # supplies the body: the complete calculation just ran again under this grant.
    return {**capture, 'record':entry.entry_id, 'operation':intent['operation'],
            'replaces':old_id, 'replaces_edition':old_capture['edition_sha256']}


def eligibility_for_origin(ctx, entry, destination):
    try:
        require(entry.source_hub == ctx.store.hub_id and entry.source_user == 'system'
                and not entry.stale and entry.share_scope == 'workspace' and not entry.metadata.get('revoked')
                and entry.metadata.get('release_eligible') is not False, 'restricted_method')
        policy = configured_destinations(ctx.store.current_browser_config())[destination]
        specs = policy['origin_methods']
        require(isinstance(specs, list) and 0 < len(specs) <= 32, 'invalid_methods')
        intent = entry.metadata.get('replacement_intent')
        if intent:
            selected = [s for s in specs if s.get('replaces') == intent['target_id']
                        and entry.content == method_page(s['after_offset'], [])['text']]
        else:
            op = entry.metadata['publication_operation']
            selected = [s for s in specs if 'replaces' not in s and
                        op == 'origin-method:' + digest(canonical([ctx.workspace_id, destination, s]))]
        require(len(selected) == 1, 'unapproved_method')
        spec = selected[0]
        raw, capture = _project(ctx, destination, policy, spec)
        if intent:
            saved = _replacement(ctx, entry, spec, capture, raw, policy)
            _save(ctx, entry.entry_id, saved)
        else:
            key = ctx.store.publication_entry_id(op, 'method')
            saved = json.loads(_private_bytes(_vault(ctx) / digest(key.encode()), 65536))
            require(key == entry.entry_id and _predecessor_policy_matches(saved['policy'], policy, key)
                    and saved == {**capture, 'policy':saved['policy'], 'operation':op, 'record':key}
                    and not entry.derived_from and entry.metadata['method'] == json.loads(raw)['method'],
                    'missing_method_capture')
        require(entry.content == json.loads(raw)['text'] and entry.metadata['derived_from_user'] == spec['beneficiary'],
                'method_changed')
        path = _vault(ctx) / (digest(canonical([entry.entry_id, destination])) + '.eligible')
        receipt = dict(record=entry.entry_id, record_version=effective_version(entry), destination=destination,
                       policy=capture['policy'], eligible=True, edition_utf8=raw.decode(), edition_sha256=digest(raw))
        atomic_write(path, canonical(receipt))
        return Eligibility(True, 'eligible', digest(raw), path)
    except (KeyError, OSError, IndexError, TypeError, ValueError, RuntimeError, AttributeError):
        return Eligibility(False, 'unverified_origin_method')
