"""Validate the identities and wire bytes shared by enterprise registry hosts and subscribers.

A project is one readership with a set of qualified workspace services and named subjects.
Each feed binds a stable origin and legacy announcement identity to one independent repository.
Public catalog entries carry only explicitly cleared publisher and feed descriptors.
Start with validate_projection for the reader and validate_policy for the authority.
"""

import re
from urllib.parse import urlsplit

from opal.distributed.relay_git import OID
from opal.distributed.relay_protocol import ID, directory, require


MAX_REGISTRY = 512 * 1024
MEMBER_FIELDS = {'organization_id', 'workspace_id', 'service_identity', 'subjects', 'endpoint', 'protocol_versions'}
FEED_FIELDS = {'feed_id', 'organization_id', 'workspace_id', 'site', 'workspace', 'audience', 'url', 'writer_identity'}


def identifier(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def exact(value, fields):
    require(isinstance(value, dict) and set(value) == set(fields), 'invalid_registry_fields')


def hosts(value):
    require(isinstance(value, list) and 0 < len(value) <= 32, 'invalid_registry_hosts')
    require(all(isinstance(host, str) and re.fullmatch(r'[a-z0-9.-]+', host) for host in value), 'invalid_registry_hosts')


def git_url(value, allowed_hosts):
    require(isinstance(value, str) and value.isascii(), 'invalid_registry_git_url')
    require(directory(f'site workspace {value}\n'.encode(), allowed_hosts) == {'site': ('workspace', value)},
            'invalid_registry_git_url')


def _endpoint(url, allowed_hosts):
    require(isinstance(url, str), 'invalid_peer_endpoint')
    parts = urlsplit(url)
    require(parts.scheme == 'https' and parts.netloc in allowed_hosts and parts.hostname == parts.netloc
            and re.fullmatch(r'/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*', parts.path)
            and url == 'https://' + parts.netloc + parts.path, 'invalid_peer_endpoint')


def _id_list(values):
    require(isinstance(values, list) and len(values) <= 512 and all(identifier(item) for item in values)
            and len(set(values)) == len(values), 'invalid_registry_id_list')


def _member(row, allowed_hosts):
    exact(row, MEMBER_FIELDS)
    require(all(identifier(row[key]) for key in ('organization_id', 'workspace_id', 'service_identity')),
            'invalid_registry_member')
    _id_list(row['subjects'])
    versions = row['protocol_versions']
    require(isinstance(versions, list) and versions and len(versions) <= 8
            and all(type(v) is int and 1 <= v <= 255 for v in versions) and len(set(versions)) == len(versions),
            'invalid_peer_protocol')
    _endpoint(row['endpoint'], allowed_hosts)


def _feed(feed_id, row, projection_id, allowed_hosts, pinned):
    exact(row, FEED_FIELDS | ({'initial_commit'} if pinned else set()))
    if pinned:
        require(isinstance(row['initial_commit'], str) and OID.fullmatch(row['initial_commit']), 'invalid_feed_pin')
    require(all(identifier(row[key]) for key in FEED_FIELDS - {'url'}) and row['site'] != 'local'
            and feed_id == row['feed_id'] and row['audience'] == projection_id, 'invalid_feed_identity')
    git_url(row['url'], allowed_hosts)


def origin(row):
    return row['organization_id'], row['workspace_id']


def validate_projection(value, registry_id, projection_id, allowed_hosts, *, pinned=True):
    """Check one entire scoped snapshot before accepting any of its grants."""
    exact(value, {'format', 'registry_id', 'projection_id', 'version', 'feeds', 'members'})
    require(type(value['format']) is int and value['format'] == 1 and identifier(registry_id)
            and identifier(projection_id) and value['registry_id'] == registry_id
            and value['projection_id'] == projection_id, 'unexpected_registry_projection')
    require(type(value['version']) is int and value['version'] >= 1, 'invalid_projection_version')
    members, feeds = value['members'], value['feeds']
    require(isinstance(members, list) and len(members) <= 512 and isinstance(feeds, dict) and len(feeds) <= 512,
            'registry_size')
    require(projection_id != 'public' or not members, 'public_roster')
    for row in members:
        _member(row, allowed_hosts)
    by_origin = {origin(row): row for row in members}
    require(len(by_origin) == len(members) == len({row['service_identity'] for row in members}), 'duplicate_member')
    for feed_id, row in feeds.items():
        _feed(feed_id, row, projection_id, allowed_hosts, pinned)
        if projection_id != 'public':
            require(origin(row) in by_origin and by_origin[origin(row)]['service_identity'] == row['writer_identity'],
                    'unknown_project_writer')
    require(len({row['url'] for row in feeds.values()}) == len(feeds), 'shared_repository')


def validate_policy(policy):
    """Verify the complete canonical policy and each independently serializable projection."""
    exact(policy, {'registry_id', 'host', 'allowed_hosts', 'projects', 'feeds', 'maintainers'})
    require(identifier(policy['registry_id']), 'invalid_registry_id')
    hosts(policy['allowed_hosts'])
    _id_list(policy['maintainers'])
    require(policy['maintainers'], 'registry_maintainers')
    require(policy['host'] in policy['allowed_hosts'], 'invalid_registry_host')
    require(isinstance(policy['projects'], dict) and len(policy['projects']) <= 512
            and all(identifier(k) and k != 'public' for k in policy['projects']), 'invalid_project_id')
    require(isinstance(policy['feeds'], dict) and len(policy['feeds']) <= 4096, 'registry_size')
    projections = {}
    services = {}
    endpoints = {}
    for project_id, members in [*policy['projects'].items(), ('public', [])]:
        projections[project_id] = dict(format=1, registry_id=policy['registry_id'], projection_id=project_id,
                                       version=1, members=members, feeds={})
    for feed_id, row in policy['feeds'].items():
        require(isinstance(row, dict) and isinstance(row.get('audience'), str)
                and row['audience'] in projections, 'unknown_projection')
        projections[row['audience']]['feeds'][feed_id] = row
    for project_id, projection in projections.items():
        validate_projection(projection, policy['registry_id'], project_id, policy['allowed_hosts'], pinned=False)
        for row in projection['members']:
            owner = origin(row)
            require(services.setdefault(row['service_identity'], owner) == owner
                    and endpoints.setdefault(row['endpoint'], owner) == owner, 'ambiguous_peer_identity')
    for row in policy['feeds'].values():
        require(services.setdefault(row['writer_identity'], origin(row)) == origin(row), 'ambiguous_writer')
        git_url(row['url'], [policy['host']])
    require(set(policy['maintainers']).isdisjoint(services), 'shared_maintainer_identity')
    urls = [row['url'] for row in policy['feeds'].values()]
    require(len(set(urls)) == len(urls), 'shared_repository')
    return projections
