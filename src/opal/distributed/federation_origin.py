"""Trace a scientist's visible local record to the remote editions that contributed to it.

Local citations come from the Knowledge Store. A received record and its forwarded
citations must resolve through an actual verified delivery in the subscription
journal. The result identifies the exact scientific edition for the member to
select. Transport subsequently authenticates the selected origin before sending.
"""
from collections import deque
import json

from opal.distributed.federation_access import can_read
from opal.distributed.federation_subscriptions import configuration, journal
from opal.distributed.relay_protocol import canonical, digest, require


def temporary_peer_failure(error):
    """Classify availability failures without accepting a failed identity or authorization check."""
    from httpx import TransportError as HTTPError
    from opal.distributed.transport_ipc import TransportError
    if isinstance(error, BaseExceptionGroup):
        return all(temporary_peer_failure(child) for child in error.exceptions)
    if isinstance(error, (ConnectionError, TimeoutError, FileNotFoundError, HTTPError, TransportError)):
        return True
    return str(error) in ('registry_unavailable','peer_temporarily_unavailable','transport_outcome_unknown')


def _forwarded(db, address):
    rows = db.execute("""
        SELECT DISTINCT e.mirror FROM receipts r JOIN editions e ON e.edition=r.edition
        WHERE r.kind='page' AND json_extract(r.header,'$.site')=? AND json_extract(r.header,'$.workspace')=?
          AND json_extract(r.header,'$.page')=? AND json_extract(r.header,'$.version')=?
        LIMIT 257
    """, tuple(address[k] for k in ('site', 'workspace', 'page', 'version'))).fetchall()
    require(len(rows) <= 256, 'question_ancestry_limit')
    return [row['mirror'] for row in rows]


def visible_origins(ctx, viewer, trigger_id):
    """List exact visible original editions and their causal paths without resolving or contacting any endpoint."""
    settings = configuration(ctx)
    if settings is None:
        return []
    registry, _ = settings
    with journal(ctx, registry) as (_, db), ctx.store.locked():
        remaining = deque([(trigger_id, (trigger_id,))])
        seen, choices = set(), []
        while remaining:
            record_id, path = remaining.popleft()
            if record_id in seen:
                continue
            seen.add(record_id)
            require(len(seen) <= 256, 'question_ancestry_limit')
            entry = ctx.store.get_visible_entry(record_id, viewer)
            if entry is None:
                continue
            cited = list(entry.derived_from)
            if entry.source_user == 'remote_import':
                row = db.execute('SELECT edition,body FROM editions WHERE mirror=?', (record_id,)).fetchone()
                if not row or not can_read(ctx.root, row['edition'], viewer):
                    continue
                edition, raw = json.loads(row['edition']), row['body']
                require(edition[0] == registry and digest(raw) == edition[4], 'changed_source_edition')
                page = json.loads(raw)
                kind = 'method' if isinstance(page.get('method'), dict) else page['type']
                choices.append(dict(mirror=record_id, edition=edition, kind=kind, path=list(path),
                                    historical=bool(entry.stale or entry.metadata.get('basis_changed'))))
                for ref in page['deps'] + [link['target'] for link in page['links']]:
                    cited.extend(_forwarded(db, ref))
            for parent in dict.fromkeys(cited):
                if parent not in seen:
                    remaining.append((parent, (*path, parent)))
            require(len(remaining) <= 512, 'question_ancestry_limit')
        return choices


def select_origin(ctx, viewer, trigger_id, selected_mirror=None, *, approved_route=None):
    """Resolve a member's exact selection and the currently readable project feed that actually delivered it."""
    from opal.distributed.federation_registry_bridge import sync_workspace

    if approved_route:
        sync_workspace(ctx.root, ctx.workspace_id, approved_route['registry_id'], approved_route['projection_id'],
                       purpose='ask', feed_id=approved_route['feed_id'], viewer=viewer)
    origins = visible_origins(ctx, viewer, trigger_id)
    eligible = [row for row in origins if selected_mirror is None or row['mirror'] == selected_mirror]
    require(len(eligible) == 1, 'select_one_visible_source' if eligible else 'source_unavailable')
    origin = eligible[0]
    encoded = canonical(origin['edition']).decode()
    registry = origin['edition'][0]
    with journal(ctx, registry) as (_, db):
        routes = db.execute("""
            SELECT DISTINCT f.feed,f.projection FROM feeds f JOIN receipts r ON r.feed=f.feed
            WHERE r.edition=? AND r.kind='page' AND f.present AND f.projection!='public'
            ORDER BY f.projection,f.feed
        """, (encoded,)).fetchall()
    unavailable = False
    for feed, projection in routes:
        if approved_route and (feed,projection) != (approved_route['feed_id'],approved_route['projection_id']):
            continue
        if not can_read(ctx.root, encoded, viewer, feed=feed):
            continue
        from opal.distributed.federation_subscriptions import RECOVERY_ERRORS
        try:
            live = sync_workspace(ctx.root, ctx.workspace_id, registry, projection,
                                  purpose='ask', feed_id=feed, viewer=viewer)
        except RECOVERY_ERRORS as error:
            unavailable |= temporary_peer_failure(error)
            continue
        descriptor = live['feeds'].get(feed, {})
        if ([descriptor.get('organization_id'), descriptor.get('workspace_id')] == origin['edition'][1:3]
                and can_read(ctx.root, encoded, viewer, feed=feed)):
            return dict(origin, projection=projection, feed=feed, service_identity=descriptor['writer_identity'])
    raise ValueError('peer_temporarily_unavailable' if unavailable else 'peer_authority_unavailable')
