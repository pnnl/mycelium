"""Check the peer editions used by a proposed local task before dispatch.

Walk the task's declared record inputs and their transitive citations and authoring exposures.
Every foreign edition needs a current, independently authorized route at its applied Git head.
Local work has no Git prerequisite. Start with task_ready at the queue selection boundary.
"""

import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar

from opal.distributed.federation_access import can_read, installed
from opal.distributed.federation_premises import inputs
from opal.distributed.federation_registry_bridge import fetch_workspace_feed
from opal.distributed.federation_subscriptions import RECOVERY_ERRORS, configuration, journal
from opal.distributed.relay_protocol import require


class OriginFeedUnavailable(Exception):
    """The origin supplied no verified current disposition; keep the existing publication pending retry."""


_RELEASE_CHECK = ContextVar('federation_release_frontier', default=False)


@contextmanager
def checking_release_inputs(ctx, source, reviewer):
    """Check imported exposures before cached read-lease expiry can be mistaken for an authoritative removal."""
    token = _RELEASE_CHECK.set(True)
    try:
        if ctx.store.get_visible_entry(source.entry_id, reviewer) is None:
            require(task_ready(ctx, source, viewer=reviewer), 'restricted_origin')
        yield
    finally:
        _RELEASE_CHECK.reset(token)


def _dependencies(ctx, task):
    payload = json.loads(task.content) if task.entry_type == 'background_task' else {}
    require(isinstance(payload, dict), 'invalid_task_payload')
    scope = payload.get('scope') or {}
    require(isinstance(scope, dict), 'invalid_task_scope')
    required = scope.get('required_data') or []
    locked = task.metadata.get('pollination_ready_ids', payload.get('candidate_entry_ids', []))
    require(isinstance(required, list) and isinstance(locked, list), 'invalid_task_inputs')
    ids = [task.entry_id, *required, *locked]
    require(len(ids) <= 512 and all(isinstance(key, str) for key in ids), 'task_input_limit')
    must_exist = {key.removeprefix('ctx:') for key in required
                  if key.startswith('ctx:') or re.fullmatch(r'[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}', key)}
    ids = [key.removeprefix('ctx:') for key in ids]
    with ctx.store.locked():
        index = ctx.store._index
        index.ensure()
        rows = index.connection.execute("""
            WITH RECURSIVE lineage(id) AS (
                SELECT value FROM json_each(?)
                UNION SELECT r.parent FROM refs r JOIN lineage l ON r.child=l.id
                UNION SELECT x.parent FROM browser_exposures x JOIN lineage l ON x.child=l.id LIMIT 5001
            )
            SELECT s.federation_edition AS edition,e.id AS mirror,e.active FROM lineage l
              LEFT JOIN entry_state s ON s.entry_id=l.id LEFT JOIN entries e ON e.id=l.id
        """, (json.dumps(ids),)).fetchall()
        require(must_exist <= {row['mirror'] for row in rows}, 'unresolved_task_record')
        return rows


def _eligible_route(ctx, db, registry, projections, dep, viewer, decisions, deadline):
    from opal.knowledge.scientific_premises import premise_state
    mirror = ctx.store.get_entry(dep['mirror'])
    state = premise_state(ctx.store)
    mirror = state.project_edition(mirror, viewer or '')
    if mirror.stale or mirror.metadata.get('basis_changed') or state.is_affected(mirror.entry_id, viewer or ''):
        return None
    release = _RELEASE_CHECK.get()
    uncertain = False
    routes = db.execute("""SELECT DISTINCT f.* FROM receipts r JOIN feeds f ON r.feed=f.feed
                           WHERE r.edition=? AND r.kind='page' AND f.present
                           ORDER BY f.feed""", (dep['edition'],))
    for row in routes:
        feed, projection = row['feed'], row['projection']
        if projection not in projections:
            continue
        if not release and (not row['current'] or row['fault'] or not can_read(ctx.root, dep['edition'], viewer or '', feed=feed)):
            continue
        if db.execute("SELECT 1 FROM receipts WHERE edition=? AND feed=? AND kind='withdrawn' LIMIT 1",
                      (dep['edition'], feed)).fetchone():
            continue
        review = db.execute("""SELECT json_extract(header,'$.review') FROM receipts
                               WHERE feed=? AND edition=? AND kind IN ('page','qualified') ORDER BY seq DESC LIMIT 1""",
                            (feed, dep['edition'])).fetchone()
        if not review or review[0] == 'pending':
            continue
        key = (feed, row['commit_oid'], row['seq'], viewer)
        if time.monotonic() >= deadline:
            uncertain = True
            break
        if key not in decisions or decisions[key][1] <= time.monotonic():
            started = time.monotonic()
            try:
                head = fetch_workspace_feed(ctx.root, ctx.workspace_id, registry, projection, feed,
                                            row['commit_oid'], row['seq'], limit=0, viewer=viewer)
                current = head['current'] and head['head'] == row['commit_oid'] and head['total'] == row['seq']
            except RECOVERY_ERRORS as error:
                if error.args != ('registry_action_denied',):
                    uncertain = True
                continue
            if not current:
                uncertain = True
            decisions[key] = current, started + 30
        if decisions[key][0] and can_read(ctx.root, dep['edition'], viewer or '', feed=feed):
            return feed, decisions[key][1]
    if release and uncertain:
        raise OriginFeedUnavailable()
    return None


def task_ready(ctx, task, *, viewer=None, decisions=None):
    """Require a fresh feed head for each peer input, using public readership for shared workers."""
    root = getattr(ctx, 'root', None)
    if not root:
        return True
    try:
        if not installed(root) and configuration(ctx) is None:
            return True
        dependencies = _dependencies(ctx, task)
        if len(dependencies) > 5000:
            return False
        foreign = [row for row in dependencies if row['edition'] is not None
                   and not (_RELEASE_CHECK.get() and row['edition'] == 'opaque')]
        if not foreign:
            return True
        registry, projections = configuration(ctx) or (None, [])
        if not registry:
            return False
        decisions = decisions if decisions is not None else {}
        with journal(ctx, registry) as (_, db):
            remaining = [row['mirror'] for row in foreign]
            visited = set()
            verified = []
            deadline = decisions.setdefault('deadline', time.monotonic() + 30)
            while remaining:
                mirror = remaining.pop()
                if mirror in visited:
                    continue
                visited.add(mirror)
                row = db.execute('SELECT edition,mirror,body FROM editions WHERE mirror=?', (mirror,)).fetchone()
                if row is None or len(visited) > 256:
                    return False
                route = _eligible_route(ctx, db, registry, projections, row, viewer, decisions, deadline)
                if route is None:
                    return False
                verified.append((mirror, row['edition'], *route))
                parents = inputs(db, row['body'])
                if None in parents:
                    return False
                remaining.extend(parents - visited)
            from opal.knowledge.scientific_premises import premise_state
            state = premise_state(ctx.store)
            return all(time.monotonic() < expires and can_read(ctx.root, edition, viewer or '', feed=feed)
                       and not state.is_affected(mirror, viewer or '') for mirror, edition, feed, expires in verified)
    except RECOVERY_ERRORS as error:
        if _RELEASE_CHECK.get():
            raise OriginFeedUnavailable() from error
        return False
