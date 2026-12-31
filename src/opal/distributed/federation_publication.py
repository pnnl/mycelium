"""Approve exact scientific releases for one writer, readership and source record.

An authorized reviewer signs the canonical destination, immutable source proof and outgoing
edition with an independently held Ed25519 key. A signed successor must name the previous
decision. The publishing worker recomputes the inputs before preparing and pushing Git bytes.
Start with prepare_decision, install_decision and eligibility.
"""

import base64
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_registry import private_directory, registry_lock
from opal.distributed.federation_registry_schema import exact, identifier
from opal.distributed.federation_release_sources import source_edition
from opal.distributed.relay_protocol import body, canonical, digest, require
from opal.distributed.release_basis import Eligibility, configured_destinations
from opal.distributed.transport_ipc import TransportError


class ReleaseAuthorityUnavailable(TransportError):
    """The registry could not attest authority; the writer must retry without changing Git."""


class ReleaseInputUnavailable(ReleaseAuthorityUnavailable):
    """Only this record's originating scientific evidence needs reconciliation."""


def _current_signer(ctx, policy, actor):
    from opal.distributed.federation_registry_bridge import sync_workspace

    try:
        sync_workspace(ctx.root, ctx.workspace_id, **target(policy), purpose='publish', viewer=actor)
    except (ValueError, OSError, RuntimeError, LookupError) as error:
        if error.args == ('registry_action_denied',):
            raise ValueError('release_signer_removed') from None
        raise ReleaseAuthorityUnavailable('release_authority_unavailable') from error


def target(policy):
    binding = policy['federation_feed']
    exact(binding, {'registry_id', 'projection_id', 'feed_id'})
    require(all(identifier(value) for value in binding.values()), 'invalid_federation_destination')
    return binding


def _rules(ctx, destination, actor):
    config = ctx.store.current_browser_config()
    policy = configured_destinations(config).get(destination, {})
    route = target(policy)
    reviewers = policy.get('public_release_reviewers' if route['projection_id'] == 'public' else 'release_reviewers', [])
    require(isinstance(reviewers, list) and actor in reviewers and actor in config.users, 'reviewer_not_authorized')
    key = config.raw.get('federation_release_keys', {}).get(actor)
    require(isinstance(key, str), 'unknown_release_signer')
    return policy, key


def _files(ctx, destination, entry_id):
    root = private_directory(Path(ctx.root) / 'federation-release-decisions')
    key = digest(canonical([destination, entry_id]))
    return root / (key + '.json'), root / (key + '.eligible'), root / (key + '.disposition')


def verify_release_signature(signature, message, key):
    """Verify the base64 Ed25519 signature of canonical JSON using the source authority's pinned public key."""
    try:
        public = Ed25519PublicKey.from_public_bytes(base64.b64decode(key, validate=True))
        public.verify(base64.b64decode(signature, validate=True), canonical(message))
    except (InvalidSignature, ValueError, TypeError):
        raise ValueError('invalid_release_signature') from None


def onward_authorized(ctx, edition, destination, grant):
    """Validate a source-owned authorization to use these exact edition bytes in this particular downstream feed."""
    from datetime import datetime, timezone
    from opal.distributed.federation_access import edition_key

    try:
        edition_key(edition)
        config = ctx.store.current_browser_config()
        route = target(configured_destinations(config)[destination])
        envelope = grant['origin_clearance']
        exact(envelope, {'message', 'signature'})
        m = envelope['message']
        exact(m, {'format', 'action', 'edition', 'target', 'expires_at'})
        require(m['format'] == 1 and m['action'] == 'onward_release' and m['edition'] == edition and m['target'] == route,
                'invalid_onward_grant')
        deadline = datetime.strptime(m['expires_at'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
        require(datetime.now(timezone.utc) < deadline, 'expired_onward_grant')
        registry, org, workspace = edition[:3]
        key = config.raw['federation_origin_keys'][registry][org][workspace]
        verify_release_signature(envelope['signature'], m, key)
        return True
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def _projection(page, excerpt):
    if excerpt is not None:
        require(isinstance(excerpt, str) and excerpt.strip() and excerpt in page['text'], 'invalid_redaction')
        page = dict(page, text=excerpt)
    raw = canonical(page)
    body(raw, dict(kind='page', version=digest(raw), **{k: page[k] for k in ('deps', 'links', 'file_hashes')}))
    return page


def _decision(ctx, entry, destination, actor, previous, action, excerpt):
    policy, _ = _rules(ctx, destination, actor)
    message = dict(format=1, workspace=ctx.workspace_id, hub=ctx.store.hub_id, destination=destination,
                   target=target(policy), record=entry.entry_id, version=effective_version(entry), reviewer=actor,
                   policy_sha256=digest(canonical(policy)), previous=previous, action=action, excerpt=excerpt)
    require(action in ('release', 'withdraw'), 'invalid_release_action')
    if action == 'withdraw':
        require(previous and excerpt is None, 'missing_prior_edition')
        return message
    from opal.distributed.federation_dispatch import OriginFeedUnavailable, checking_release_inputs
    try:
        with checking_release_inputs(ctx, entry, actor):
            page, proof = source_edition(ctx, entry, destination, policy, actor)
    except OriginFeedUnavailable as error:
        raise ReleaseInputUnavailable('origin_feed_unavailable') from error
    if 'federation_method_document' in entry.metadata:
        from opal.distributed.federation_method_documents import permits_historical_review
        message['allow_history'] = permits_historical_review(ctx, entry, message['target'])
        if page['links']:
            path, _, _ = _files(ctx, destination, entry.entry_id)
            require(previous, 'unconfirmed_method_predecessor')
            predecessor = json.loads((path.parent / (previous + '.signed')).read_bytes())
            require(digest(canonical(predecessor)) == previous, 'unconfirmed_method_predecessor')
            prior = predecessor['message']
            require(prior['action'] == 'release' and prior['target'] == message['target'] and prior['record'] == entry.entry_id
                    and (digest(canonical(prior['edition'])) == page['links'][0]['target']['version']
                         or prior['basis'] == proof), 'unconfirmed_method_predecessor')
    edition = _projection(page, excerpt)
    history = _history(ctx)
    withdrawal = digest(canonical([message['target'],entry.entry_id,digest(canonical(edition))]))
    require(not (history / (withdrawal + '.withdrawn')).exists(), 'edition_retired_on_feed')
    locator = digest(canonical([destination, entry.entry_id, digest(canonical(edition))]))
    pointer = history / (locator + '.confirmed')
    if pointer.exists():
        key = json.loads(pointer.read_bytes())
        status = json.loads((history / (key + '.status')).read_bytes())
        require(status['kind'] != 'withdrawn', 'edition_retired_on_feed')
    return dict(message, basis=proof, edition=edition)


def prepare_decision(ctx, entry_id, destination, actor, *, action='release', excerpt=None):
    """Produce the exact human-readable signing message for the locally selected record and destination."""
    with ctx.store.locked():
        entry = ctx.store.get_entry(entry_id)
        if 'federation_method_document' in entry.metadata:
            from opal.distributed.federation_method_documents import materialize_methods
            materialize_methods(ctx)
            entry = ctx.store.get_entry(entry_id)
        path, _, _ = _files(ctx, destination, entry_id)
        previous = digest(path.read_bytes()) if path.is_file() else None
        return _decision(ctx, entry, destination, actor, previous, action, excerpt)


def install_decision(ctx, envelope):
    """Verify the independent signature, current authority, source proof and predecessor before accepting a review."""
    exact(envelope, {'message', 'signature'})
    m = envelope['message']
    require(isinstance(m, dict) and identifier(m.get('record')) and identifier(m.get('destination')), 'invalid_release')
    with ctx.store.locked():
        policy, public = _rules(ctx, m['destination'], m['reviewer'])
        verify_release_signature(envelope['signature'], m, public)
        path, _, _ = _files(ctx, m['destination'], m['record'])
        raw = canonical(envelope)
        with registry_lock(path.parent):
            _current_signer(ctx, policy, m['reviewer'])
            if path.exists() and path.read_bytes() == raw:
                return digest(raw)
            expected = prepare_decision(ctx, m['record'], m['destination'], m['reviewer'], action=m['action'], excerpt=m['excerpt'])
            require(m == expected, 'changed_release_decision')
            atomic_write(path.parent / (digest(raw) + '.signed'), raw)
            atomic_write(path, raw)
            return digest(raw)


def eligibility(ctx, entry, destination):
    """Recheck the complete signed decision and save the exact current eligibility or a bounded hold reason."""
    path, approved, disposition = _files(ctx, destination, entry.entry_id)
    try:
        require(path.is_file(), 'edition_not_nominated')
        envelope = json.loads(path.read_bytes())
        m = envelope['message']
        require(m['action'] == 'release', 'edition_withdrawn')
        policy, public = _rules(ctx, destination, m['reviewer'])
        verify_release_signature(envelope['signature'], m, public)
        require(m['policy_sha256'] == digest(canonical(policy)), 'release_policy_changed')
        require(not entry.stale and entry.share_scope == 'workspace' and not entry.metadata.get('revoked')
                and entry.metadata.get('release_eligible') is not False and not entry.metadata.get('pending_review'),
                'record_restricted')
        _current_signer(ctx, policy, m['reviewer'])
        require(m['version'] == effective_version(entry), 'changed_release_decision')
        current = _decision(ctx, entry, destination, m['reviewer'], m['previous'], 'release', m['excerpt'])
        require(m == current, 'changed_release_decision')
        raw = canonical(m['edition'])
        version = digest(raw)
        receipt = dict(record=entry.entry_id, destination=destination, policy=digest(canonical(policy)), eligible=True,
                       reviewer=m['reviewer'], basis=m['basis'], signed=digest(canonical(envelope)), edition_utf8=raw.decode(), edition_sha256=version)
        atomic_write(approved, canonical(receipt))
        answer = Eligibility(True, 'eligible', version, approved)
    except ReleaseInputUnavailable:
        atomic_write(disposition, canonical(dict(eligible=False, reason='origin_feed_unavailable')))
        raise
    except ReleaseAuthorityUnavailable:
        raise
    except (ValueError, LookupError, OSError, TypeError, AttributeError, RuntimeError) as error:
        reason = error.args[0] if error.args and identifier(error.args[0]) else 'unverified_release'
        answer = Eligibility(False, str(reason))
    result = canonical(dict(eligible=answer.eligible, reason=answer.reason))
    if not disposition.exists() or disposition.read_bytes() != result:
        atomic_write(disposition, result)
    return answer


def awaiting_method_correction(ctx, entry, destination, prior):
    """Qualify the still-cleared historical procedure while its declared successor awaits a separate signature."""
    from opal.distributed.federation_method_documents import current_method, historical_method

    if 'federation_method_document' not in entry.metadata:
        return False
    try:
        path, _, _ = _files(ctx, destination, entry.entry_id)
        envelope = json.loads(path.read_bytes())
        message = envelope['message']
        policy, key = _rules(ctx, destination, message['reviewer'])
        verify_release_signature(envelope['signature'], message, key)
        require(message['action'] == 'release' and message['policy_sha256'] == digest(canonical(policy))
                and message['record'] == entry.entry_id and message['target'] == target(policy)
                and digest(canonical(message['edition'])) == prior['version'], 'historical_method_unavailable')
        current, _ = current_method(ctx, entry, destination)
        return (current['links'] == [dict(relation='refines', target=prior['address'])]
                and historical_method(ctx, entry, destination, message))
    except (KeyError, ValueError, TypeError, OSError):
        return False


class RegistryPublisher:
    """Adapt the existing two-phase publisher to one authenticated and pinned registry feed."""

    def __init__(self, ctx, destination, policy):
        from opal.distributed.federation_registry_bridge import sync_workspace

        self.ctx, self.destination = ctx, destination
        self.reviewers = []
        self.target = target(policy)
        view = sync_workspace(ctx.root, ctx.workspace_id, **self.target, purpose='publish')
        feed = view['feeds'][self.target['feed_id']]
        require(feed['site'] == ctx.store.hub_id != 'local' and feed['audience'] == self.target['projection_id'],
                'wrong_source_binding')
        self.feed = feed
        self.route = dict(site=feed['site'], workspace=feed['workspace'],
                          network=feed.get('wire_network', self.target['registry_id']))

    def confirmation_basis(self, items):
        approvals = {}
        for item in items:
            event = item['event']
            if event['kind'] == 'page':
                _, path, _ = _files(self.ctx, self.destination, event['page'])
                approvals[event['page']] = json.loads(path.read_bytes())['signed']
        return dict(destination=self.destination, target=self.target, organization_id=self.feed['organization_id'],
                    workspace_id=self.feed['workspace_id'], approvals=approvals)

    def approval_lock(self):
        return registry_lock(private_directory(Path(self.ctx.root) / 'federation-release-decisions'), shared=True)

    def bind_reviewers(self, items):
        """Require the signed local reviewer for each new scientific body at transport dispatch."""
        reviewers = set()
        for item in items:
            if item['event']['kind'] == 'page':
                _, path, _ = _files(self.ctx, self.destination, item['event']['page'])
                receipt = json.loads(path.read_bytes())
                require(receipt['edition_sha256'] == item['event']['version'], 'changed_release_decision')
                reviewers.add(receipt['reviewer'])
        self.reviewers = sorted(reviewers)

    def request(self, operation, payload):
        from opal.distributed.federation_registry_bridge import publish_workspace_feed

        policy = configured_destinations(self.ctx.store.current_browser_config()).get(self.destination, {})
        require(operation == 'publish' and target(policy) == self.target, 'destination_changed')
        from opal.distributed.federation_registry_bridge import sync_workspace
        for reviewer in self.reviewers[1:]:
            sync_workspace(self.ctx.root, self.ctx.workspace_id, **self.target, purpose='publish', viewer=reviewer)
        viewer = self.reviewers[0] if self.reviewers else None
        return publish_workspace_feed(self.ctx.root, self.ctx.workspace_id, **self.target, publication=payload, viewer=viewer)



def _history(ctx):
    return private_directory(Path(ctx.root) / 'federation-release-history')


def save_confirmed_source(ctx, binding, items, reply):
    """Preserve confirmed source bytes and signed authority using separate delivery and edition identities."""
    if not binding:
        return
    root = _history(ctx)
    target = binding['target']
    for offset, item in enumerate(items):
        event = dict(item['event'], seq=reply['seq'] + offset)
        edition = [target['registry_id'], binding['organization_id'], binding['workspace_id'], event['page'], event['version']]
        key = digest(canonical([target, edition]))
        header_digest = digest(canonical(event))
        counters = dict(commit=reply['commit'], seq=event['seq'], event_sha256=header_digest)
        if event['kind'] == 'page':
            raw = base64.b64decode(item['body_b64'], validate=True)
            page = body(raw, event)
            saved = dict(**target, destination=binding['destination'], edition=edition, body=page,
                         site=event['site'], workspace=event['workspace'], signed=binding['approvals'][event['page']], **counters)
            atomic_write(root / (key + '.page'), canonical(saved))
            index = digest(canonical([binding['destination'], event['page'], event['version']]))
            atomic_write(root / (index + '.confirmed'), canonical(key))
        elif event['kind'] == 'withdrawn':
            withdrawal = digest(canonical([target,event['page'],event['version']]))
            atomic_write(root / (withdrawal + '.withdrawn'),canonical(counters))
        atomic_write(root / (key + '.status'), canonical(dict(kind=event['kind'], **counters)))


def confirmed_source_edition(ctx, registry_id, projection_id, feed_id, edition, viewer=None):
    """Resolve a presently authorized confirmed source, including a previously redacted version of the same basis."""
    from opal.distributed.federation_access import edition_key

    edition_key(edition)
    binding = dict(registry_id=registry_id, projection_id=projection_id, feed_id=feed_id)
    require(edition[0] == registry_id and all(identifier(v) for v in binding.values()), 'source_unavailable')
    key = digest(canonical([binding, list(edition)]))
    with ctx.store.locked():
        root = _history(ctx)
        require((root / (key + '.page')).is_file() and (root / (key + '.status')).is_file(), 'source_unavailable')
        saved = json.loads((root / (key + '.page')).read_bytes())
        status = json.loads((root / (key + '.status')).read_bytes())
        require(status['kind'] in ('page', 'qualified', 'superseded') and saved['edition'] == list(edition)
                and digest(canonical(saved['body'])) == edition[4] and all(saved[k] == v for k, v in binding.items()),
                'source_unavailable')
        destination, record = saved['destination'], ctx.store.get_entry(edition[3])
        approved = eligibility(ctx, record, destination)
        require(approved.eligible, 'source_unavailable')
        current = json.loads(approved.decision_path.read_bytes())
        policy, _ = _rules(ctx, destination, current['reviewer'])
        require(target(policy) == binding and ctx.store.get_visible_entry(edition[3], viewer or current['reviewer']),
                'source_unavailable')
        signed_path = approved.decision_path.parent / (saved['signed'] + '.signed')
        old = json.loads(signed_path.read_bytes())
        require(digest(canonical(old)) == saved['signed'], 'source_unavailable')
        message = old['message']
        _, reviewer_key = _rules(ctx, destination, message['reviewer'])
        if message['reviewer'] != current['reviewer']:
            _current_signer(ctx, policy, message['reviewer'])
        verify_release_signature(old['signature'], message, reviewer_key)
        require(message['action'] == 'release' and message['edition'] == saved['body'] and message['record'] == edition[3]
                and message['target'] == binding and message['policy_sha256'] == current['policy'], 'source_unavailable')
        is_current = approved.digest == edition[4] and status['kind'] != 'superseded'
        same_basis = message['basis'] == current['basis'] and message['version'] == effective_version(record)
        if not same_basis:
            from opal.distributed.federation_method_documents import historical_method
            prior_address = dict(site=saved['site'], workspace=saved['workspace'], page=edition[3], version=edition[4])
            successor = json.loads(current['edition_utf8'])['links'] == [dict(relation='refines', target=prior_address)]
            require(not is_current and (status['kind'] == 'superseded' or successor)
                    and historical_method(ctx, record, destination, message),
                    'source_unavailable')
        elif not is_current:
            live = json.loads(current['edition_utf8'])
            historical = saved['body']
            require(historical['text'] in live['text'] and dict(historical, text=live['text']) == live, 'source_unavailable')
        return dict(saved, status='current' if is_current else 'historical')
