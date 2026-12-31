"""Verify the durable publication ledger and resolve its immutable notebook.

Ordinary readers require a published ledger bound to the exact finding, author
and scope. Task reconciliation also verifies the recorded deliveries and the
notebook before the worker can make a result discoverable.
"""
import json
from pathlib import Path
from uuid import UUID

from opal.knowledge.browser_basis import BrowserOutputBlocked, current_config, dataset_scope, sha256


def _publication(root, record_id, task_id, requester, scope, basis_hash):
    if str(UUID(record_id)) != record_id:
        raise ValueError('invalid finding')
    link = root / 'browser-investigations' / (record_id + '.json')
    if link.resolve() != link.absolute():
        raise ValueError('invalid registry')
    manifest = json.loads(link.read_bytes())
    directory = manifest['directory']
    if manifest['finding'] != record_id or str(UUID(directory)) != directory:
        raise ValueError('invalid registry')
    path = link.parent / directory / 'basis.json'
    if path.resolve() != path.absolute():
        raise ValueError('invalid ledger')
    data = path.read_bytes()
    if basis_hash is not None and sha256(data) != basis_hash:
        raise ValueError('ledger changed')
    basis = json.loads(data)
    if (basis['status'] != 'published' or basis['finding'] != record_id
            or basis['task_id'] != task_id or basis['requester'] != requester
            or basis['scope'] != scope or basis['notebook_hash'] != manifest['digest']):
        raise ValueError('unfinalized publication')
    return path.parent, basis


def published_basis(root, record_id, task_id, requester, scope, basis_hash):
    """Check publication for the knowledge index, treating storage failures as lookup misses."""
    try:
        _publication(root, record_id, task_id, requester, scope, basis_hash)
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
        return False


def publication_notebook(ctx, finding, viewer):
    """Read the notebook for a previously authorized finding or the worker reconciling its own claim."""
    config = current_config(ctx, viewer)
    directory, basis = _publication(Path(ctx.root), finding.entry_id, finding.metadata['task_id'],
                                    finding.source_user, finding.share_scope, finding.metadata.get('browser_basis_sha256'))
    if any(dataset_scope(ctx, viewer, source['id'], config) is None
           for source in basis['sources'] if source['kind'] == 'file'):
        raise ValueError('input restricted')
    notebook = directory / 'notebook.ipynb'
    if notebook.resolve() != notebook.absolute():
        raise ValueError('invalid notebook')
    data = notebook.read_bytes()
    if sha256(data) != basis['notebook_hash']:
        raise ValueError('notebook changed')
    return directory, basis, data


def browser_artifact(ctx, viewer, record_id, artifact_id):
    """Return verified bytes, media type and download name or a uniform lookup miss."""
    if artifact_id != 'notebook':
        raise KeyError('not_found')
    try:
        with ctx.store.locked():
            record = ctx.store.get_visible_entry(record_id, viewer)
            if record is None or record.stale or not record.metadata.get('browser_result'):
                raise ValueError()
            if not ctx.store._index.context_lineage(record_id, viewer, 'network', None)[0]:
                raise ValueError()
            _, _, data = publication_notebook(ctx, record, viewer)
    except (BrowserOutputBlocked, ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError):
        raise KeyError('not_found') from None
    return data, 'application/x-ipynb+json', 'investigation.ipynb'
