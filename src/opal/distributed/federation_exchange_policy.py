"""Verify source-owned signatures for an exact cross-workspace question, investigation or reply.

Each document binds the scientific edition, qualified principals, destination,
and the complete inputs or answer in its decision. A reviewer signs outside
the worker. The worker verifies the current key, role and expiry on each use.
"""
from pathlib import Path
import time

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_publication import verify_release_signature
from opal.distributed.federation_registry import private_directory, private_json
from opal.distributed.federation_registry_schema import identifier
from opal.distributed.relay_protocol import canonical, digest, require


def exchange_settings(ctx):
    config = ctx.store.current_browser_config()
    federation = config.raw.get('enterprise_federation', {})
    settings = federation.get('peer_exchange', {})
    require(federation.get('enabled') is True and isinstance(settings, dict) and settings.get('enabled') is True,
            'peer_exchange_unavailable')
    return config, settings


def approval_document(ctx, action, subject, content, reviewer, expires):
    """Build the exact document a local delegated reviewer inspects before signing."""
    require(action in ('ask', 'compute', 'answer', 'decline') and identifier(reviewer) and type(expires) is int,
            'invalid_exchange_approval')
    return dict(format=1, workspace=ctx.workspace_id, action=action, subject=subject, content=content,
                reviewer=reviewer, expires=expires)


def _verify(ctx, envelope):
    config, settings = exchange_settings(ctx)
    require(isinstance(envelope, dict) and set(envelope) == {'message', 'signature'}, 'invalid_exchange_approval')
    message = envelope['message']
    require(isinstance(message, dict) and set(message) == {'format','workspace','action','subject','content','reviewer','expires'}
            and message['format'] == 1 and message['workspace'] == ctx.workspace_id
            and message['action'] in ('ask', 'compute', 'answer','decline') and type(message['expires']) is int
            and time.time() < message['expires'] and len(canonical(message)) <= 32768, 'invalid_exchange_approval')
    role = 'compute' if message['action'] == 'decline' else message['action']
    reviewers = settings.get('reviewers', {}).get(role, [])
    actor = message['reviewer']
    require(isinstance(reviewers, list) and identifier(actor) and actor in reviewers and actor in config.users,
            'exchange_reviewer_unavailable')
    verify_release_signature(envelope['signature'], message, config.raw['federation_release_keys'][actor])
    return message


def _approval_path(ctx, action, subject, content):
    root = private_directory(Path(ctx.root) / 'peer-approvals')
    return root / (digest(canonical([action, subject, content])) + '.json')


def install_approval(ctx, envelope):
    """Store a verified decision under the hash of its intended use and exact approved content."""
    message = _verify(ctx, envelope)
    path = _approval_path(ctx, message['action'], message['subject'], message['content'])
    atomic_write(path, canonical(envelope))
    return path.stem


def current_approval(ctx, action, subject, content):
    return signed_approval(ctx, action, subject, content)['message']


def signed_approval(ctx, action, subject, content):
    """Return the current signed envelope for a second local verification by the credential owner."""
    envelope = private_json(_approval_path(ctx, action, subject, content))
    message = _verify(ctx, envelope)
    require((message['action'],message['subject'],message['content']) == (action,subject,content),
            'exchange_approval_changed')
    return envelope
