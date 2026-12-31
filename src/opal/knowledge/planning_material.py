"""Recover a thread's material across incremental publications.

material_memberships returns the supporting record and authorizing publication
together so each operator can check both for its audience.
"""


def material_memberships(store, thread_id):
    """Read in publication order under the caller's store lock. Access checks belong to the caller."""
    return store._index.connection.execute("""
        SELECT m.entry_id, m.origin FROM material_memberships m
        JOIN entries e ON m.origin=e.id WHERE m.thread_id=? ORDER BY e.position, m.entry_id
    """, (thread_id,))
