"""Filter context and its derivation before routing summaries or source previews.

Eligibility checks bounded source ancestry through the authoritative index. It
rejects stale roots and hidden, revoked, future, or strict-solo peer ancestry.
A current correction can cite its superseded predecessor. ContextEligibility
supplies one scoped read budget per pass.
"""

from datetime import datetime, timezone


class ContextEligibility:
    """Check visible, current source ancestry before any routing or selection prompt."""

    def __init__(self, store, user_id, mode, cutoff, maximum_reads, maximum_bytes=8 * 1024 * 1024):
        self.store = store
        self.user_id = user_id
        self.mode = mode
        self.cutoff = cutoff
        if cutoff:
            _timestamp(cutoff)
        self.maximum_reads = maximum_reads
        self.maximum_bytes = maximum_bytes
        self.bytes_read = 0
        self.cache = {}
        self.reads = 0
        self.exhausted = False
        self.qualifications = {}
        self.lineage_nodes = 0

    def read(self, entry_id):
        if entry_id in self.cache:
            cached = self.cache[entry_id]
            with self.store.locked():
                if cached and self.store._index.has_federation_editions():
                    return self.store.get_visible_entry(entry_id, self.user_id)
            return cached
        if self.reads >= self.maximum_reads:
            self.exhausted = True
            return None
        self.reads += 1
        with self.store.locked():
            rows = self.store._index.rows("id=? AND (scope!='private' OR user=?)", (entry_id, self.user_id), 1)
            if not rows:
                self.cache[entry_id] = None
                return None
            if self.bytes_read + rows[0]['length'] > self.maximum_bytes:
                self.exhausted = True
                return None
            self.bytes_read += rows[0]['length']
            entry = self.store.get_visible_entry(entry_id, self.user_id)
        self.cache[entry_id] = entry
        return entry

    def accepts(self, entry):
        if entry.stale:
            return False
        with self.store.locked():
            allowed, qualifications = self.store._index.context_lineage(
                entry.entry_id, self.user_id, self.mode, self.cutoff)
            if allowed:
                from opal.knowledge.scientific_premises import premise_state
                if premise_state(self.store).qualification(entry.entry_id, self.user_id):
                    qualifications['basis_changed'] = True
        self.qualifications[entry.entry_id] = qualifications
        self.lineage_nodes += qualifications['lineage_nodes']
        if qualifications['lineage_nodes'] > 5000:
            self.exhausted = True
        return allowed


def _timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
