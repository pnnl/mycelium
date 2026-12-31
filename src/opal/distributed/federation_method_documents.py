"""Publish locally owned, reviewed procedure documents as typed scientific methods.

The site operator supplies bounded, versioned scientific fields and exact permitted feed
bindings in the workspace configuration. The worker materializes one stable, attributed
source record per document. A release reviewer signs the complete projected edition;
corrections name the exact earlier digest confirmed on the same destination.
Start with materialize_methods, current_method and historical_method.
"""

import json
from pathlib import Path

from opal.distributed.federation_registry_schema import exact, identifier
from opal.distributed.relay_protocol import SHA256, body, canonical, digest, require


def _documents(ctx):
    docs = ctx.store.current_browser_config().raw.get('project', {}).get('method_documents', [])
    require(isinstance(docs, list) and len(docs) <= 64, 'invalid_method_documents')
    return docs


def _select(rows, field, value):
    matches = [row for row in rows if isinstance(row, dict) and row.get(field) == value]
    require(len(matches) == 1, 'unknown_method_document')
    return matches[0]


def _revision(ctx, document, revision):
    exact(document, {'id', 'owner', 'current', 'revisions'})
    require(identifier(document['id']) and identifier(revision) and identifier(document['current'])
            and document['owner'] in ctx.store.current_browser_config().users
            and isinstance(document['revisions'], list) and 0 < len(document['revisions']) <= 64,
            'invalid_method_document')
    row = _select(document['revisions'], 'revision', revision)
    exact(row, {'revision', 'text', 'condition', 'limitations', 'method', 'targets',
                'historical_targets', 'refines'})
    for key in ('targets', 'historical_targets'):
        require(isinstance(row[key], list) and len(row[key]) <= 64, 'invalid_method_targets')
        for binding in row[key]:
            exact(binding, {'registry_id', 'projection_id', 'feed_id'})
            require(all(identifier(value) for value in binding.values()), 'invalid_method_targets')
    require(isinstance(row['refines'], dict) and len(row['refines']) <= 64 and
            all(identifier(k) and isinstance(v, str) and SHA256.fullmatch(v) for k, v in row['refines'].items()),
            'invalid_method_predecessor')
    page = dict(type='finding', author=document['owner'], text=row['text'], condition=row['condition'],
                limitations=row['limitations'], method=row['method'], result=None, decision=None,
                file_hashes=[], deps=[], links=[])
    require(isinstance(page['method'], dict), 'missing_method')
    raw = canonical(page)
    body(raw, dict(kind='page', version=digest(raw), file_hashes=[], deps=[], links=[]))
    return row, page


def _operation(ctx, document):
    return 'federation-method:' + digest(canonical([ctx.workspace_id, document['id']]))


def _fields(document, page):
    return dict(federation_method_document=document['id'], effective_text=page['text'],
                method=page['method'], condition=page['condition'], limitations=page['limitations'])


def materialize_methods(ctx):
    """Create or update the current typed source while retaining its stable local record identity."""
    try:
        documents = _documents(ctx)
    except (ValueError, AttributeError):
        return
    for doc in documents:
        try:
            _select(documents, 'id', doc['id'])
            _, page = _revision(ctx, doc, doc['current'])
            op, owner = _operation(ctx, doc), doc['owner']
            entry = ctx.store.get_publication(op, 'method', source_user=owner)
            fields = _fields(doc, page)
            if entry is None:
                output = dict(output_id='method', entry_type='finding', content=page['text'], metadata=fields)
                ctx.store.publish(op, [output], source_user=owner)
            elif any(entry.metadata.get(k) != v for k, v in fields.items()):
                ctx.store.update_entry_metadata_fields(entry.entry_id, fields)
        except (KeyError, AttributeError, TypeError, ValueError):
            continue


def _predecessor(ctx, destination, binding, record, version):
    root = Path(ctx.root) / 'federation-release-history'
    pointer = root / (digest(canonical([destination, record, version])) + '.confirmed')
    require(pointer.is_file(), 'unconfirmed_method_predecessor')
    key = json.loads(pointer.read_bytes())
    require(isinstance(key, str) and SHA256.fullmatch(key), 'unconfirmed_method_predecessor')
    prior = json.loads((root / (key + '.page')).read_bytes())
    state = json.loads((root / (key + '.status')).read_bytes())
    require(all(prior[k] == v for k, v in binding.items()) and prior['destination'] == destination
            and prior['edition'][3:] == [record, version] and key == digest(canonical([binding, prior['edition']]))
            and prior['body'].get('method') and digest(canonical(prior['body'])) == version
            and state['kind'] in ('page', 'qualified', 'superseded'), 'unconfirmed_method_predecessor')
    return dict(site=prior['site'], workspace=prior['workspace'], page=record, version=version)


def _project(ctx, entry, destination, document, revision, *, historical=False):
    from opal.distributed.federation_publication import target
    from opal.distributed.release_basis import configured_destinations

    owner = document['owner']
    require(entry.entry_id == ctx.store.publication_entry_id(_operation(ctx, document), 'method', source_user=owner)
            and entry.source_user == owner and not entry.derived_from, 'method_source_changed')
    row, page = _revision(ctx, document, revision)
    binding = target(configured_destinations(ctx.store.current_browser_config())[destination])
    require(binding in row['targets'] and (not historical or binding in row['historical_targets']),
            'method_source_outside_audience')
    if not historical:
        require(all(entry.metadata.get(k) == v for k, v in _fields(document, page).items()), 'method_source_changed')
    if row['refines']:
        version = row['refines'].get(destination)
        require(version is not None, 'unconfirmed_method_predecessor')
        prior = _predecessor(ctx, destination, binding, entry.entry_id, version)
        page['links'] = [dict(relation='refines', target=prior)]
    return page, digest(canonical([document['id'], owner, revision, binding, page]))


def current_method(ctx, entry, destination):
    """Rebuild the exact current edition from the source owner's authorized procedure and feed bindings."""
    document = _select(_documents(ctx), 'id', entry.metadata['federation_method_document'])
    return _project(ctx, entry, destination, document, document['current'])


def permits_historical_review(ctx, entry, binding):
    """Bind the source owner's explicit historical audience into the reviewer's current signing message."""
    doc = _select(_documents(ctx), 'id', entry.metadata['federation_method_document'])
    row = _select(doc['revisions'], 'revision', doc['current'])
    return binding in row['historical_targets']


def historical_method(ctx, entry, destination, message):
    """Check retained per-revision historical permission and reconstruct the previously signed projection."""
    from opal.distributed.federation_publication import _projection

    identity = entry.metadata.get('federation_method_document')
    if not identity or message.get('allow_history') is not True:
        return False
    doc = _select(_documents(ctx), 'id', identity)
    for row in doc['revisions']:
        try:
            if row['revision'] == doc['current']:
                continue
            page, basis = _project(ctx, entry, destination, doc, row['revision'], historical=True)
            if basis == message['basis'] and _projection(page, message['excerpt']) == message['edition']:
                return True
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return False
