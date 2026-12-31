"""Resolve changed scientific premises for exact local record versions.

Each scientific write pins its cited versions under the workspace writer lease.
Replay follows those citations transitively and actual record openings only at
the changed source. The private audit retains every reason. Use premise_state
under the caller's authorization snapshot and qualification for viewer-safe output.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import json

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import Entry


def _queued_inputs(record):
    if record['entry_type'] != 'background_task':
        return []
    try:
        task = json.loads(record['content'])
        required = task.get('scope', {}).get('required_data', [])
        if isinstance(required, list):
            return [key.removeprefix('ctx:') for key in required if isinstance(key, str)]
    except (AttributeError, TypeError, ValueError):
        pass
    return []


def _cited(record):
    md = record["metadata"] if isinstance(record["metadata"], dict) else {}
    refs = list(record["derived_from"]) + _queued_inputs(record)
    material = md.get("thread_state")
    if isinstance(material, dict):
        refs.extend(material.get("material_evidence_ids") or [])
    history = md.get("browser_history") or []
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        refs.extend(
            r["id"]
            for r in history[-1].get("evidence", [])
            if isinstance(r, dict) and isinstance(r.get("id"), str)
        )
    return dict.fromkeys(refs)


def pin_citations(record, index):
    """Freeze referenced scientific records at a primary write, including a legacy source's first known version."""
    pins = []
    for ref in _cited(record):
        rows = index.rows("id=?", (ref,))
        if rows:
            pins.append([ref, effective_version(Entry.from_dict(index.read(rows)[0]))])
    return pins


@dataclass(frozen=True)
class Reason:
    kind: str
    source: str | None
    version: str
    sequence: int
    witness: str | None = None
    remote: bytes | None = None
    epoch: int = 0
    feed: str | None = None


class PremiseState:
    def __init__(self, store):
        self.store = store
        self.current = {}
        self.editions = {}
        self.cited = defaultdict(set)
        self.opened = defaultdict(set)
        self.first = {}
        self.affected = defaultdict(set)
        self.causes = []
        self._raw_versions = {}
        self._records = {}
        self.foreign_dependents = {}
        self.route_withdrawals = defaultdict(set)
        self.correction_notices = {}
        self.legacy_notices = {}

    def is_affected(self, entry_id, viewer=""):
        return (any(self._notice_visible(cause, viewer) for cause in self.affected.get(entry_id, ()))
                or bool(self._visible_withdrawals(entry_id, viewer)))

    def _notice_visible(self, cause, viewer):
        if cause.feed is None:
            return True
        from opal.distributed.federation_access import can_read
        return can_read(self.store.store_path.parent, cause.remote.decode(), viewer, feed=cause.feed)

    def project_edition(self, entry, viewer):
        """Apply only directly authorized notices to this detached copy of a received record."""
        from opal.distributed.federation_access import can_read
        notices = self.correction_notices.get(entry.entry_id)
        if not notices:
            return entry
        root = self.store.store_path.parent
        legacy = self.legacy_notices.get(entry.entry_id, ())
        visible = [retired for edition, feed, retired in notices if can_read(root, edition, viewer, feed=feed)]
        if visible or 'basis_changed' in legacy:
            entry.metadata['basis_changed'] = True
        else:
            entry.metadata.pop('basis_changed', None)
        if any(visible):
            entry.stale = True
            entry.stale_reason = 'Origin superseded this edition'
        elif (entry.stale_reason or '').startswith('Origin superseded this edition'):
            retirement = next((kind for kind in ('withdrawn', 'superseded') if kind in legacy), None)
            entry.stale = bool(retirement)
            entry.stale_reason = f'Origin {retirement}' if retirement else None
        return entry

    def _visible_withdrawals(self, entry_id, viewer):
        from opal.distributed.federation_access import withdrawal_applies
        root = self.store.store_path.parent
        return {cause for cause in self.route_withdrawals.get(entry_id, ())
                if withdrawal_applies(root, cause.remote.decode(), viewer)}

    def visible_causes(self, entry_id, viewer):
        """Return the complete authorized cause set to the internal execution checkpoint."""
        visible = self._visible_withdrawals(entry_id, viewer)
        for cause in self.affected.get(entry_id, ()):
            if self._notice_visible(cause, viewer) and self._cause_is_visible(cause, viewer):
                visible.add(cause)
        return frozenset(visible)

    def _cause_is_visible(self, cause, viewer):
        if cause.remote is not None:
            return True
        if cause.source and not self._visible_cause(cause.source, viewer):
            return False
        if not cause.witness:
            return True
        witness = self._entry(cause.witness)
        correcting_record = witness.metadata.get("source_id") if witness else None
        return bool(correcting_record and self._visible_cause(cause.witness, viewer)
                    and self._visible_cause(correcting_record, viewer))

    def qualification(self, entry_id, viewer):
        """Return scoped reasons for a previously authorized projection without exposing hidden causes or their count."""
        visible = []
        for cause in sorted(
            self.visible_causes(entry_id, viewer), key=lambda c: (c.sequence, c.kind, c.source or "")
        ):
            if cause.remote is not None:
                reason = dict(kind="released_premise_changed")
                if cause.feed and cause.source and self._visible_cause(cause.source, viewer):
                    reason.update(source_id=cause.source, version=cause.version)
            else:
                reason = dict(kind=cause.kind, source_id=cause.source, version=cause.version)
                if cause.witness:
                    reason["relationship_id"] = cause.witness
                    reason["correcting_record_id"] = self._entry(cause.witness).metadata["source_id"]
            if reason not in visible:
                visible.append(reason)
            if len(visible) == 4:
                break
        return dict(basis_changed=True, reasons=visible) if visible else {}

    def _visible_cause(self, key, viewer):
        if not self.store._index.context_lineage(key, viewer, "team", None)[0]:
            return False
        return viewer != "system" or not self.store._index.lineage_access(key, viewer)[1]

    def read_history(self):
        cursor = 0
        while events := self.store.read_changes(cursor):
            for event in events:
                self._observe(event)
            cursor = events[-1]["sequence"]
        self._openings()

    def _entry(self, key):
        if key not in self._records:
            self._records[key] = self.store._stored_entry(key)
        return self._records[key]

    def _observe(self, event):
        key, version, seq = event["entry_id"], event["effective_version"], event["sequence"]
        prior = self.current.get(key)
        if prior is None and event.get("previous_version"):
            prior = self.editions.setdefault(
                (key, event["previous_version"]), (key, event["previous_version"], 0)
            )
        node = prior if prior and prior[1] == version else (key, version, seq)
        self.current[key] = node
        self.editions[(key, version)] = node
        self._raw_versions[key, event["after_state"]] = node
        if event.get("before_state"):
            self._raw_versions[key, event["before_state"]] = prior
        if prior != node:
            self.first[node] = seq
            if event["entry_type"] != "relationship":
                for pin in self._pins(event):
                    self.cited[pin].add(node)
        effects = set(event["effects"])
        if event["entry_type"] == "relationship":
            relation = event.get("relation")
            if relation and relation["predicate"] in ("refines", "challenges") and not event["stale"]:
                target = (relation["target_id"], relation["target_version"])
                epoch = self.editions.get(target, (*target, 0))[2]
                self.causes.append(Reason(relation["predicate"], *target, seq, witness=key, epoch=epoch))
            return
        if event["entry_type"] in ("task", "background_task"):
            return
        if event.get("previous_version") and effects & {"scientific", "decision", "attribution"}:
            self.causes.append(Reason("revised", key, event["previous_version"], seq, epoch=prior[2]))
        if "qualification" in effects and event.get("qualification", {}).get("basis_changed") is True:
            if self._entry(key).source_user == "remote_import" and key not in self.correction_notices:
                self.causes.append(Reason("released_premise_changed", key, version, seq, epoch=node[2]))
        retired = "staleness" in effects and event["stale"]
        if retired and any(superseded for _, _, superseded in self.correction_notices.get(key, ())):
            # An older receiver wrote this source notice as a workspace-wide retirement.
            # After its repair the journal still contains that same historical transition.
            current = self._entry(key)
            retired = current.stale and not (current.stale_reason or '').startswith('Origin superseded this edition')
        if retired or ("eligibility" in effects and event["revoked"]):
            self.causes.append(Reason("withdrawn", key, version, seq, epoch=node[2]))

    def _pins(self, event):
        if "cited_versions" in event:
            return [
                self.editions.get((key, version), (key, version, 0)) for key, version in event["cited_versions"]
            ]
        # Older rows retain immutable derived_from IDs but never recorded historical
        # mutable evidence lists. Infer only versions witnessed before the write.
        entry = self._entry(event["entry_id"])
        return [self.current[ref] for ref in entry.derived_from if ref in self.current] if entry else []

    def _openings(self):
        from opal.knowledge.premise_receipts import recorded_openings

        for key, version_hash, source, source_hash in recorded_openings(self.store):
            node = self._raw_versions.get((key, version_hash))
            premise = self._raw_versions.get((source, source_hash))
            if node and premise:
                self.opened[premise].add(node)

    def propagate(self, cause, starts, *, direct, exclude=()):
        queue = deque(starts)
        visited = set(exclude)
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            if node in direct or self.first.get(node, 0) <= cause.sequence:
                if self.current.get(node[0]) == node:
                    self.affected[node[0]].add(cause)
                queue.extend(self.cited.get(node, ()))

    def local_changes(self):
        for cause in self.causes:
            node = (cause.source, cause.version, cause.epoch)
            starts = set(self.cited.get(node, ())) | self.opened.get(node, set())
            excluded = set()
            if cause.witness:
                edge = self._entry(cause.witness)
                excluded.add(self.current.get(edge.metadata["source_id"]))
            if cause.kind == "withdrawn":
                retired = self._entry(cause.source)
                if retired.metadata.get("replaced_by"):
                    excluded.add(self.current.get(retired.metadata["replaced_by"]))
            if cause.kind != "revised":
                starts.add(node)
            direct = self._received_consumers(cause.source)
            self.propagate(cause, starts | direct, direct=direct, exclude=excluded)

    def record_route_notices(self, withdrawn):
        for key, edition in withdrawn.items():
            reason = Reason('route_withdrawn', None, json.loads(edition)[4], 0, remote=edition.encode())
            self._mark_received_consumers(key, reason, self.route_withdrawals)
        for key, notices in self.correction_notices.items():
            for edition, feed, retired in notices:
                kind = 'superseded' if retired else 'released_premise_changed'
                reason = Reason(kind, key, json.loads(edition)[4], 0, remote=edition.encode(), feed=feed)
                self._mark_received_consumers(key, reason, self.affected)

    def _mark_received_consumers(self, key, reason, affected):
        if key not in self.current:
            return
        pending = [self.current[key], *self._received_consumers(key)]
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            if self.current.get(node[0]) == node:
                affected[node[0]].add(reason)
            pending.extend(self.cited.get(node, ()))
            pending.extend(self.opened.get(node, ()))

    def _received_consumers(self, source):
        # A received release keeps its exact historical inputs even if it arrived after the correction.
        queue, seen = list(self.foreign_dependents.get(source, ())), set()
        while queue:
            key = queue.pop()
            if key not in seen:
                seen.add(key)
                queue.extend(self.foreign_dependents.get(key, ()))
        return {self.current[key] for key in seen if key in self.current}


def _stamp(path):
    try:
        info = path.stat()
        return (info.st_ino, info.st_mtime_ns, info.st_size)
    except FileNotFoundError:
        return None


def premise_state(store):
    """Rebuild from authoritative scientific writes and pinned private receipts when either changes."""
    from opal.knowledge.knowledge_index import PREMISE_TRANSITION
    from opal.distributed.relay_premises import remote_changes

    with store.locked():
        root = store.store_path.parent
        journals = sorted((root / "federation").glob("subscriptions-*/receiver.sqlite"))
        key = tuple(
            _stamp(path)
            for path in (
                store.store_path,
                root / "relay-premise-notices",
                root / "relay-imports",
                root / "statement-release",
                *sorted((root / "relay-publications").glob("*")),
                *journals,
            )
        )
        cached = getattr(store, "_premise_snapshot", None)
        if cached and cached[0] == key:
            return cached[1]
        state = PremiseState(store)
        store._index.ensure()
        transition = store._index.connection.execute(
            f"SELECT 1 FROM local_changes WHERE {PREMISE_TRANSITION} LIMIT 1"
        ).fetchone()
        from opal.distributed.federation_premises import correction_notices, descendants, withdrawn_editions
        state.correction_notices = correction_notices(journals)
        withdrawn = withdrawn_editions(journals)
        if state.correction_notices or withdrawn or transition or (root / "relay-imports").is_dir() or (root / "relay-premise-notices").is_dir():
            state.read_history()
            state.foreign_dependents = descendants(journals)
            state.local_changes()
            state.record_route_notices(withdrawn)
            remote_changes(state)
        store._premise_snapshot = (key, state)
        return state
