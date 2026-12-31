"""Exercise a registry-bound publication through the transport's real Git writer.

The test prepares and pushes exact edition bytes, reads them from protected
main, then recovers the confirmed commit through a new transport request.
Release clearance happens upstream of this service interface.
"""
import base64
import json

import pytest

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_registry_bridge import verify_request
from opal.distributed.federation_registry_host import apply_policy
from opal.distributed.relay_protocol import canonical, digest
from test_federation_registry import PROJECT, config, git, policy, reachable_bytes, routes

pytestmark = pytest.mark.gate


def test_confirm_and_replay_a_scoped_publication(tmp_path):
    """A protected objective reaches only the selected repository, and recovery returns its original commit even after
    a later publication has moved that feed's main."""
    folder = tmp_path.resolve()
    host = folder / 'authority'
    first = apply_policy(host, policy(), 'new', clear_public=True)
    trust_path = config(folder, first['projections'])
    trust = json.loads(trust_path.read_bytes())
    trust.update(organization_id='org-a', service_identity='service-a',
                 subjects={'lead': dict(organization_id='org-a', subject_id='jeff')})
    atomic_write(trust_path, canonical(trust))
    identity = dict(workspace_id='source-lab', registry_id='enterprise', projection_id=PROJECT)
    bindings = dict(bindings=[dict(identity, bootstrap=str(trust_path), state_dir=str(folder / 'service-state'))])
    mappings = routes(host, first)
    request = dict(identity, purpose='write', viewer='lead', feed_id='restricted')
    page = dict(type='objective', author='lead', text='Compare paired readings.', condition='Paired runs.',
                limitations='One sensor.', method=None, result=None, decision=None, deps=[], links=[], file_hashes=[],
                objective=dict(owner='lead', applicability='Paired runs.'))
    raw = canonical(page)
    event = dict(protocol=1, network='enterprise', site='a', workspace='legacy-a', page='goal',
                 kind='page', version=digest(raw), review='approved', deps=[], links=[], file_hashes=[])
    def submit(action, publication='objective-release', **payload):
        phase = dict(action=action, publication_id=publication, **payload)
        return verify_request(bindings, dict(request, publication=phase), local_routes=mappings)['publication']

    item = dict(event=event, body_b64=base64.b64encode(raw).decode())
    prepared = submit('prepare', items=[item])
    reply = submit('push', ticket=prepared['ticket'], approval_sha256=prepared['approval_sha256'])
    assert reply['status'] == 'confirmed' and submit('cancel') == reply
    scoped = host / 'repos/feed-restricted.git'
    assert git(scoped, 'show', 'main:pages/goal@' + digest(raw) + '.json') == raw
    assert git(scoped, 'rev-list', '--count', 'main').strip() == b'2'
    assert reply['commit'] == git(scoped, 'rev-parse', 'main').decode().strip()
    assert git(host / 'repos/feed-cleared.git', 'show', 'main:released.jsonl') == b''
    others = [repo for repo in (host / 'repos').iterdir() if repo != scoped]
    assert others and not [repo.name for repo in others if page['text'].encode() in reachable_bytes(repo)]

    later = dict(event=dict(event, page='later-goal'), body_b64=item['body_b64'])
    prepared = submit('prepare', 'later-release', items=[later])
    moved = submit('push', 'later-release', ticket=prepared['ticket'], approval_sha256=prepared['approval_sha256'])
    assert moved['status'] == 'confirmed' and moved['commit'] != reply['commit'] and submit('cancel') == reply
