"""Refresh actual scientific inputs around ordinary investigator tool calls.

The initial required records and context packet identify what a run has seen.
Subsequent typed read responses extend that set. A changed version or a new
qualification stops the next tool dispatch and asks for a fresh read.
"""

import json

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.scientific_premises import premise_state


class PremiseCheckpoint:
    def __init__(self, store, viewer, mode):
        self.store = store if isinstance(store, KnowledgeStore) and mode != "none" else None
        self.viewer = viewer
        self.mode = mode
        self.seen = {}

    def _current(self, key, state):
        allowed, _ = self.store._index.context_lineage(key, self.viewer, self.mode, None)
        entry = self.store.get_visible_entry(key, self.viewer) if allowed else None
        if entry is None or entry.stale:
            return None
        return effective_version(entry), state.visible_causes(key, self.viewer)

    def observe(self, keys):
        """Remember the first authorized version observed in a run, keeping subsequent changes detectable."""
        if self.store is None:
            return
        with self.store.locked():
            state = premise_state(self.store)
            for raw in keys:
                if isinstance(raw, str):
                    key = raw.removeprefix("ctx:")
                    if key not in self.seen and (current := self._current(key, state)):
                        self.seen[key] = current

    def begin(self, scope, packet):
        self.observe(scope.required_data or [])
        self.observe(row["entry_id"] for row in packet.get("entries", []) if "entry_id" in row)
        changed = [key for key, (_, affected) in self.seen.items() if affected]
        if changed:
            return (
                "\nReconsider these sources before relying on them. Their scientific basis changed. "
                + json.dumps(changed)
            )
        return ""

    def refresh(self):
        if self.store is None or not self.seen:
            return ""
        with self.store.locked():
            state = premise_state(self.store)
            changed = []
            unavailable = False
            for key, previous in list(self.seen.items()):
                current = self._current(key, state)
                if current != previous:
                    if current is None:
                        unavailable = True
                        del self.seen[key]
                    else:
                        self.seen[key] = current
                        changed.append(key)
        if changed or unavailable:
            return json.dumps(
                dict(
                    status="premise_changed",
                    current_sources=changed,
                    guidance="Reopen current scientific inputs before continuing. Previously used material changed or became unavailable.",
                )
            )
        return ""

    def observe_result(self, name, result):
        if self.store is None or name not in (
            "discover",
            "read_entries",
            "get_network_context",
            "get_finding",
            "store_get",
            "get_context",
        ):
            return
        try:
            value = json.loads(result)
            records = (
                [value.get("entry", value)]
                if name in ("get_finding", "store_get", "get_context")
                else value["entries"]
            )
            self.observe(row["entry_id"] for row in records if isinstance(row, dict) and "entry_id" in row)
        except (KeyError, TypeError, ValueError):
            return
