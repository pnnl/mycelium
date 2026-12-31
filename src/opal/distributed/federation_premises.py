"""Resolve exact scientific inputs disclosed by an imported release against verified delivery receipts.

A reference can resolve through more than one route to the same edition. Different editions
at the same wire address leave the reference ambiguous. Dispatch holds unresolved inputs.
The scientific premise reader follows only unambiguous edges to qualify affected local work.
"""

from collections import defaultdict
from contextlib import closing
import json
import sqlite3


def inputs(db, body):
    """Return exact receiving mirror IDs for declared dependencies, or None for an unresolved reference."""
    result = set()
    for reference in json.loads(body)['deps']:
        rows = db.execute("""SELECT DISTINCT e.mirror FROM receipts r JOIN editions e ON e.edition=r.edition
                            WHERE r.kind='page' AND json_extract(r.header,'$.site')=?
                              AND json_extract(r.header,'$.workspace')=? AND json_extract(r.header,'$.page')=?
                              AND json_extract(r.header,'$.version')=? LIMIT 2""",
                          tuple(reference[k] for k in ('site', 'workspace', 'page', 'version'))).fetchall()
        result.add(rows[0][0] if len(rows) == 1 else None)
    return result


def descendants(journals):
    """Build origin-to-consumer links for the immutable scientific releases received in this workspace."""
    edges = defaultdict(set)
    for path in journals:
        with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            for child, body in db.execute("SELECT mirror,body FROM editions WHERE json_array_length(body,'$.deps')>0"):
                for parent in inputs(db, body) - {None}:
                    edges[parent].add(child)
    return edges


def withdrawn_editions(journals):
    """Locate exact versions whose publisher withdrew at least one route; readership is rechecked on every projection."""
    editions = {}
    for path in journals:
        with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute("""SELECT DISTINCT e.mirror,e.edition FROM receipts r JOIN editions e ON e.edition=r.edition
                                 WHERE r.kind='withdrawn'""")
            editions.update(rows)
    return editions


def correction_notices(journals):
    """Locate the exact feed that cleared each change, independently of all other routes to the same edition."""
    changes = defaultdict(list)
    for path in journals:
        with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute("""
                SELECT e.mirror,e.edition,r.feed,MAX(r.kind='superseded')
                FROM editions e JOIN receipts r ON r.edition=e.edition
                WHERE r.kind='superseded' OR (r.kind='qualified' AND json_extract(r.header,'$.reason')='basis_changed')
                GROUP BY e.mirror,e.edition,r.feed
            """)
            for mirror, edition, feed, superseded in rows:
                changes[mirror].append((edition, feed, bool(superseded)))
    return changes
