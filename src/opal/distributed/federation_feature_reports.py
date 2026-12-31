"""Publish a source owner's exact feature observation with its confirmed procedure citation.

A privileged workspace configuration supplies the report, its author, source-method revision and
permitted audiences. The writer signs the observation with the physical address of the already
approved method on that feed. A subsequent method correction qualifies the retained observation.
Start with materialize_reports and feature_edition.
"""
import json
from pathlib import Path

from opal.distributed.federation_method_documents import _documents, _operation, _predecessor, _project, _select
from opal.distributed.federation_registry_schema import exact, identifier
from opal.distributed.relay_protocol import InvalidFeed, body, canonical, digest, require


def _reports(ctx):
    reports = ctx.store.current_browser_config().raw.get('project', {}).get('feature_reports', [])
    require(isinstance(reports, list) and len(reports) <= 64, 'invalid_feature_reports')
    return reports


def _source(ctx, row):
    exact(row, {'id', 'owner', 'text', 'condition', 'limitations', 'method_document_id', 'method_revision', 'targets'})
    require(identifier(row['id']) and identifier(row['method_revision']) and row['owner'] in ctx.store.current_browser_config().users
            and isinstance(row['targets'], list) and len(row['targets']) <= 64, 'invalid_feature_report')
    for binding in row['targets']:
        exact(binding, {'registry_id', 'projection_id', 'feed_id'})
        require(all(identifier(value) for value in binding.values()), 'invalid_feature_target')
    doc = _select(_documents(ctx), 'id', row['method_document_id'])
    _select(doc['revisions'], 'revision', row['method_revision'])
    method = ctx.store.get_publication(_operation(ctx, doc), 'method', source_user=doc['owner'])
    require(method and method.metadata['federation_method_document'] == doc['id'], 'missing_report_method')
    page = dict(type='finding', author=row['owner'], text=row['text'], condition=row['condition'],
                limitations=row['limitations'], method=None, result=None, decision=None, file_hashes=[], deps=[], links=[])
    raw = canonical(page)
    body(raw, dict(kind='page', version=digest(raw), deps=[], links=[], file_hashes=[]))
    return doc, method, page


def _identity(ctx, row):
    return 'federation-feature:' + digest(canonical([ctx.workspace_id, row['id']]))


def _fields(row):
    return dict(federation_feature_report=row['id'], effective_text=row['text'], condition=row['condition'],
                limitations=row['limitations'], method_document_id=row['method_document_id'], method_revision=row['method_revision'])


def materialize_reports(ctx):
    """Persist each independently authored feature observation and retain its local procedure dependency."""
    try:
        rows = _reports(ctx)
    except (ValueError, AttributeError):
        return
    for row in rows:
        try:
            _select(rows, 'id', row['id'])
            _, method, _ = _source(ctx, row)
            op, owner = _identity(ctx, row), row['owner']
            entry = ctx.store.get_publication(op, 'report', source_user=owner)
            fields = _fields(row)
            if entry is None:
                output = dict(output_id='report', entry_type='finding', content=row['text'],
                              derived_from=[method.entry_id], metadata=fields)
                ctx.store.publish(op, [output], source_user=owner)
            elif entry.derived_from == [method.entry_id] and any(entry.metadata.get(k) != v for k, v in fields.items()):
                ctx.store.update_entry_metadata_fields(entry.entry_id, fields)
        except (KeyError, TypeError, ValueError):
            continue


def _method_address(ctx, row, doc, method, destination, binding):
    from opal.distributed.federation_publication import awaiting_method_correction, confirmed_source_edition, eligibility

    historical = doc['current'] != row['method_revision']
    page, _ = _project(ctx, method, destination, doc, row['method_revision'], historical=historical)
    version = digest(canonical(page))
    address = _predecessor(ctx, destination, binding, method.entry_id, version)
    history = Path(ctx.root) / 'federation-release-history'
    pointer = digest(canonical([destination, method.entry_id, version]))
    receipt_key = json.loads((history / (pointer + '.confirmed')).read_bytes())
    receipt = json.loads((history / (receipt_key + '.page')).read_bytes())
    try:
        confirmed_source_edition(ctx, **binding, edition=receipt['edition'])
    except InvalidFeed as error:
        # The source may already have qualified this previously signed edition
        # while its separately signed successor is still in review.
        if error.args != ('source_unavailable',) or not historical:
            raise
        decision = eligibility(ctx, method, destination)
        require(decision.reason in ('unconfirmed_method_predecessor', 'changed_release_decision') and
                awaiting_method_correction(ctx, method, destination, dict(version=version, address=address)),
                'source_unavailable')
    return address


def feature_edition(ctx, entry, destination, policy):
    """Reconstruct the exact permitted source observation and bind its approved method on this destination."""
    from opal.distributed.federation_publication import target

    row = _select(_reports(ctx), 'id', entry.metadata['federation_feature_report'])
    doc, method, page = _source(ctx, row)
    binding = target(policy)
    require(binding in row['targets'] and entry.source_user == row['owner'] and entry.derived_from == [method.entry_id]
            and entry.entry_id == ctx.store.publication_entry_id(_identity(ctx, row), 'report', source_user=row['owner'])
            and all(entry.metadata.get(k) == v for k, v in _fields(row).items()), 'feature_source_outside_audience')
    page['deps'] = [_method_address(ctx, row, doc, method, destination, binding)]
    proof = digest(canonical([row['id'], row['method_document_id'], row['method_revision'], binding, page]))
    return page, proof


def corrected_feature_method(ctx, entry):
    """Check whether the approved observation's declared procedure has since changed at its source."""
    doc = _select(_documents(ctx), 'id', entry.metadata['method_document_id'])
    return doc['current'] != entry.metadata['method_revision']
