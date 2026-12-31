"""Pass fresh registry decisions from the transport service to its authenticated workspace worker.

Socket activation checks the kernel identity of the worker before selecting a preinstalled binding.
The transport fetches and retains private projection history. The worker installs the resulting
grants at the verified time. A dispatch decision covers only the specified task and viewer.
Use sync_workspace for ordinary synchronization and main for the systemd service.
"""

import os
import json
from pathlib import Path
import pwd
import socket
import stat
import struct
import sys
import time

from opal.distributed.federation_access import MAX_READ_LEASE, replace_grants
from opal.distributed.federation_registry import (authorized_feed, bootstrap_config, git_cache, private_directory, private_json,
                                      registry_lock, verify_authority)
from opal.distributed.federation_registry_schema import exact, identifier
from opal.distributed.relay_git import OID, request_deadline
from opal.distributed.relay_protocol import InvalidFeed, canonical, require
from opal.distributed.transport_ipc import read_frame, write_frame


CONFIG = '/etc/mycelium/transport/federation.json'
SOCKET = '/run/mycelium/registry.sock'
WORKER_CONFIG = '/etc/mycelium/federation-workspaces.json'
IDENTITY = ('workspace_id', 'registry_id', 'projection_id')


def _select_binding(config, request):
    exact(config, {'bindings'})
    require(isinstance(config['bindings'], list) and len(config['bindings']) <= 512, 'invalid_registry_bindings')
    selected = [row for row in config['bindings'] if all(row[k] == request[k] for k in IDENTITY)]
    require(len(selected) == 1, 'unknown_registry_binding')
    row = selected[0]
    exact(row, {*IDENTITY, 'bootstrap', 'state_dir'})
    trust = bootstrap_config(row['bootstrap'])
    require(all(trust[k] == row[k] for k in ('registry_id', 'projection_id')), 'wrong_registry_binding')
    return trust, row['state_dir']


def feed_descriptor(state, trust, descriptor):
    """Attach the original feed identity and required Git pins after a verified migration."""
    feed_id = descriptor['feed_id']
    migration = Path(state) / 'legacy-migration.json'
    if migration.exists():
        receipt = private_json(migration)
        require(receipt['registry_id'] == trust['registry_id'] and receipt['projection_id'] == trust['projection_id'],
                'wrong_migration_receipt')
        if feed_id in receipt['feed_ids']:
            from opal.distributed.federation_registry_migration import migration_witnesses
            descriptor = dict(descriptor, wire_network=receipt['network'],
                              required_pins=sorted(migration_witnesses(receipt).get(feed_id, ())))
    return descriptor


def verify_request(config, request, *, local_routes=None):
    """Resolve only a configured authority and return grant facts and the requested outbound decision."""
    if isinstance(request, dict) and request.get('purpose') in ('peer_send', 'peer_open', 'peer_reply', 'peer_check'):
        from opal.distributed.federation_peer_authority import peer_decision
        return peer_decision(config, request, local_routes=local_routes)
    window = isinstance(request, dict) and request.get('purpose') == 'window'
    write = isinstance(request, dict) and request.get('purpose') == 'write'
    fields = {*IDENTITY, 'purpose', 'feed_id', 'viewer'}
    if window:
        fields.update(('previous_commit', 'after', 'limit'))
    if write:
        fields.add('publication')
    exact(request, fields)
    if write:
        require(isinstance(request['publication'], dict) and request['publication'].get('action') in
                ('prepare', 'push', 'cancel'), 'invalid_registry_publication')
    if window:
        prior = request['previous_commit']
        require((prior is None or (isinstance(prior, str) and OID.fullmatch(prior)))
                and type(request['after']) is int and request['after'] >= 0
                and type(request['limit']) is int and 0 <= request['limit'] <= 24, 'invalid_registry_window')
    require(all(identifier(request[k]) for k in IDENTITY), 'invalid_bridge_identity')
    purpose, feed_id, viewer = (request[k] for k in ('purpose', 'feed_id', 'viewer'))
    require(purpose in ('sync', 'publish', 'subscribe', 'dispatch', 'ask', 'window', 'write')
            and (viewer is None or identifier(viewer)), 'invalid_bridge_request')
    require((purpose == 'sync' and feed_id is None and viewer is None) or
            (purpose != 'sync' and identifier(feed_id)), 'invalid_bridge_request')
    trust, state = _select_binding(config, request)
    result = {k: request[k] for k in IDENTITY}
    try:
        view, grants = verify_authority(trust, state, local_routes=local_routes)
    except InvalidFeed as error:
        if error.args != ('projection_revoked',):
            raise
        return dict(result, observed_at=time.time(), grants={}, feeds={}, authorized=False, commit=None,
                    project_member=False, project_viewers=[], own_feed_ids=[])
    own_feeds = [k for k, row in view['feeds'].items() if all(row[field] == trust[field] for field in
                 ('organization_id', 'workspace_id'))]
    allowed = True
    if purpose != 'sync':
        try:
            action = 'publish' if write else purpose
            if window:
                require(feed_id not in own_feeds, 'local_feed_subscription')
                action = 'dispatch' if viewer is not None and request['limit'] == 0 else 'subscribe'
            authorized_feed(trust, view, grants, feed_id, action, viewer)
        except InvalidFeed:
            allowed = False
    feeds = {k: {field: value for field, value in row.items() if field != 'url'} for k, row in view['feeds'].items()}
    member = next((row for row in view['members'] if all(row[k] == trust[k] for k in
                   ('organization_id', 'workspace_id', 'service_identity'))), None)
    project_viewers = [] if member is None else [viewer for viewer, subject in trust['subjects'].items()
                      if subject['organization_id'] == member['organization_id'] and subject['subject_id'] in member['subjects']]
    result.update(observed_at=view['observed_at'], grants=grants, feeds=feeds, authorized=allowed, commit=view['commit'],
                  project_member=member is not None, project_viewers=project_viewers, own_feed_ids=own_feeds)
    if (window or write) and allowed:
        descriptor = view['feeds'][feed_id]
        descriptor = feed_descriptor(state, trust, descriptor)
        feed_state = private_directory(Path(state) / ('feed-' + feed_id))
        with registry_lock(feed_state), request_deadline():
            git = git_cache(feed_state / 'git', descriptor['url'], trust, local_routes)
            if window:
                from opal.distributed.federation_feed import read_window

                result['window'] = read_window(git, descriptor, trust['registry_id'], request['previous_commit'],
                                               request['after'], limit=request['limit'])
            else:
                from opal.distributed.federation_feed_writer import publish_bound_feed

                publisher_state = private_directory(feed_state / 'publisher')
                network = descriptor.get('wire_network', trust['registry_id'])
                try:
                    result['publication'] = publish_bound_feed(publisher_state, git, descriptor, network, request['publication'])
                except InvalidFeed as error:
                    if str(error) not in ('event_limit', 'feed_size', 'cache_quota'):
                        raise
                    result['publication'] = dict(status='capacity_hold',reason=str(error))
    return result


def _peer_uid(sock):
    require(sys.platform == 'linux', 'linux_registry_bridge_required')
    packet = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
    return struct.unpack('3i', packet)[1]


def serve_connection(sock, config_path=CONFIG):
    """Process one request after authenticating systemd's connected Unix socket and the worker UID."""
    worker = pwd.getpwnam('mycelium-worker').pw_uid
    transport = pwd.getpwnam('mycelium-transport').pw_uid
    require(worker != transport and worker != 0 and transport != 0 and os.geteuid() == transport
            and _peer_uid(sock) == worker, 'wrong_registry_peer')
    sock.settimeout(30)
    try:
        result = verify_request(private_json(config_path), read_frame(sock))
        write_frame(sock, dict(ok=True, result=result))
    except Exception:
        write_frame(sock, dict(ok=False))


def _workspace_binding(workspace_root, request):
    path = Path(WORKER_CONFIG)
    info = path.lstat()
    require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022
            and 0 < info.st_size <= 512 * 1024, 'invalid_worker_registry_config')
    bindings = json.loads(path.read_bytes())['bindings']
    selectors = [k for k in IDENTITY if k in request]
    matches = [row for row in bindings if all(row[k] == request[k] for k in selectors)]
    root = Path(workspace_root).absolute()
    require(matches and (len(selectors) < len(IDENTITY) or len(matches) == 1) and root.resolve() == root
            and all(row['workspace_root'] == str(root) for row in matches),
            'wrong_local_workspace')


def _worker_request(workspace_root, request):
    worker = pwd.getpwnam('mycelium-worker').pw_uid
    transport = pwd.getpwnam('mycelium-transport').pw_uid
    require(worker != transport and worker != 0 and transport != 0 and os.geteuid() == worker, 'wrong_registry_worker')
    _workspace_binding(workspace_root, request)
    path = Path(SOCKET)
    node = path.lstat()
    require(path.resolve() == path and node.st_uid == 0 and stat.S_ISSOCK(node.st_mode)
            and path.parent.stat().st_uid == 0 and not path.parent.stat().st_mode & 0o022,
            'unexpected_registry_socket')
    started = time.time()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(30)
        sock.connect(SOCKET)
        require(_peer_uid(sock) in (0, transport), 'wrong_registry_issuer')
        write_frame(sock, request)
        response = read_frame(sock)
    require(response.get('ok') is True and isinstance(response.get('result'), dict), 'registry_unavailable')
    result = response['result']
    require(all(result.get(k) == request[k] for k in IDENTITY if k in request), 'wrong_registry_observation')
    if request['purpose'] in ('peer_open', 'peer_reply'):
        _workspace_binding(workspace_root, {k: result[k] for k in IDENTITY})
    observed, now = result['observed_at'], time.time()
    require(started <= observed <= now < observed + MAX_READ_LEASE, 'expired_registry_observation')
    replace_grants(workspace_root, result['registry_id'], result['projection_id'], result['grants'], observed_at=observed)
    if request['purpose'] != 'sync':
        require(result['authorized'], 'registry_action_denied')
    return result


def sync_workspace(workspace_root, workspace_id, registry_id, projection_id, *, purpose='sync', feed_id=None, viewer=None):
    """Install current grants from the transport UID. A protected user action requires its authenticated viewer."""
    request = dict(workspace_id=workspace_id, registry_id=registry_id, projection_id=projection_id,
                   purpose=purpose, feed_id=feed_id, viewer=viewer)
    return _worker_request(workspace_root, request)


def fetch_workspace_feed(workspace_root, workspace_id, registry_id, projection_id, feed_id, previous_commit,
                         after, *, limit=8, viewer=None):
    """Receive a bounded, freshly authorized Git window while Git and its credentials stay under the transport UID."""
    request = dict(workspace_id=workspace_id, registry_id=registry_id, projection_id=projection_id, purpose='window',
                   feed_id=feed_id, viewer=viewer, previous_commit=previous_commit, after=after, limit=limit)
    return _worker_request(workspace_root, request)['window']


def publish_workspace_feed(workspace_root, workspace_id, registry_id, projection_id, feed_id, publication, *, viewer=None):
    """Submit one previously cleared writer operation to the currently authenticated publisher route."""
    request = dict(workspace_id=workspace_id, registry_id=registry_id, projection_id=projection_id, purpose='write',
                   feed_id=feed_id, viewer=viewer, publication=publication)
    result = _worker_request(workspace_root, request)['publication']
    if result.get('status') == 'capacity_hold':
        require(result.get('reason') in ('event_limit','feed_size','cache_quota'), 'unknown_capacity_hold')
        from opal.knowledge.browser_basis import atomic_write
        folder = private_directory(Path(workspace_root) / 'federation-publication-health')
        atomic_write(folder / (feed_id + '.json'), canonical(dict(registry=registry_id, projection=projection_id,
                     feed=feed_id, last_capacity_hold=time.time(), reason=result['reason'])))
        raise InvalidFeed(result['reason'])
    return result


def main():
    with socket.socket(fileno=0) as sock:
        serve_connection(sock)


if __name__ == '__main__':
    main()
