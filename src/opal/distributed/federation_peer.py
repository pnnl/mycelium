"""Connect a verified local question and its exact source to the isolated peer transport.

The requester supplies its current signed clearance. The source checks the live service and
person against its published edition before delegating to the local exchange. Private proof and
credential handling stays inside the transport service. Start with send_request or receive_packet.
"""
from opal.distributed.federation_exchange import (answer_for_review, handle_peer_request, principal_key, validate_peer_reply)
from opal.distributed.federation_exchange_policy import signed_approval
from opal.distributed.federation_publication import confirmed_source_edition
from opal.distributed.federation_registry_bridge import _worker_request
from opal.distributed.federation_requester import validate_outbound
from opal.distributed.federation_subscriptions import configuration
from opal.distributed.relay_protocol import require


def _enabled(ctx, registry, projection):
    configured = configuration(ctx)
    require(configured and registry == configured[0] and projection in configured[1] and projection != 'public',
            'peer_authority_unavailable')


def send_request(ctx, viewer, route, operation, payload):
    """Send one still-approved submission or poll and accept only its authenticated addressed reply."""
    registry = route['edition'][0]
    _enabled(ctx, registry, route['projection'])
    clearance = validate_outbound(ctx, viewer, route, operation, payload)
    request = dict(workspace_id=ctx.workspace_id, purpose='peer_send', registry_id=registry,
                   projection_id=route['projection'], feed_id=route['feed'], edition=route['edition'],
                   target=route['service_identity'], viewer=viewer, operation=operation, payload=payload, clearance=clearance)
    reply = _worker_request(ctx.root, request)['reply']
    validate_outbound(ctx, viewer, route, operation, payload)
    return validate_peer_reply(reply, payload['request_id'], route['edition'])


def revalidate_request(ctx, principal):
    """Return the exact authorized Git publication body after current caller, project and source approval checks."""
    return _source_record(ctx, principal)['body']


def _source_record(ctx, principal):
    registry, projection = principal['registry_id'], principal['projection_id']
    _enabled(ctx, registry, projection)
    _worker_request(ctx.root, dict(workspace_id=ctx.workspace_id, purpose='peer_check', principal=principal,
                                   registry_id=registry, projection_id=projection))
    return confirmed_source_edition(ctx, registry, projection, principal['feed_id'], principal['edition'])


def receive_packet(ctx, endpoint_hash, operation, packet):
    """Authenticate and dispatch a single opaque peer call and seal its permitted reply to that caller."""
    request = dict(workspace_id=ctx.workspace_id, endpoint_hash=endpoint_hash, operation=operation, packet=packet)
    incoming = _worker_request(ctx.root, dict(request, purpose='peer_open'))
    principal, payload = incoming['principal'], incoming['payload']
    revalidate_request(ctx, principal)
    reply = handle_peer_request(ctx, principal, operation, payload)
    validate_peer_reply(reply, payload['request_id'], principal['edition'])
    source = _source_record(ctx, principal)
    clearance = None
    if reply['status'] == 'answered':
        reply['edition_status'] = source['status']
        review = answer_for_review(ctx, principal_key(principal), payload['request_id'])
        clearance = signed_approval(ctx, 'answer', principal, review['content'])
    return _worker_request(ctx.root, dict(request, purpose='peer_reply', reply=reply, clearance=clearance))['packet']
