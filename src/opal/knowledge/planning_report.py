"""Bind a planned investigation's reports to its authorized evidence.

Use reporting around a single execution. The provider and the store recheck the
same lease and grant before each call or report. Only findings actually written
by this invocation can become its submitted answer. Register the actual
projections given to the model. Uncited records constrain readership through
the store's existing authoring exposure edges, separate from scientific credit.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Callable


def _version(entry):
    # Match the exact projection hash on network context previews and full reads.
    return sha256(json.dumps(entry.to_dict(), sort_keys=True).encode()).hexdigest()


@dataclass
class _Report:
    store: object
    check: Callable
    key: str
    journal: str
    requester: str | None
    beneficiary: str
    created: set = field(default_factory=set)
    exposures: dict = field(default_factory=dict)
    blocked: bool = False

    def _current(self, key):
        entry = self.store.get_visible_entry(key, "")
        if entry is None:
            raise PermissionError("Investigation input unavailable")
        for person in ("", self.beneficiary, self.requester):
            if person is None:
                continue
            visible, private = self.store._index.lineage_access(
                key, person, honor_revocation=True, include_decision_basis=True
            )
            if not visible or private:
                raise PermissionError("Investigation input unavailable")
        return _version(entry)

    def observe(self, store, records):
        """Do not drop a returned record just because permission disappeared before registration."""
        with self.store.locked():
            if self.blocked:
                raise PermissionError("Investigation input changed")
            self.blocked = True
            if store is not self.store:
                raise PermissionError("Unexpected investigation workspace")
            for key, version in records:
                if key in self.created:
                    continue
                current = self._current(key)
                if ((version is not None and version != current)
                        or self.exposures.setdefault(key, current) != current):
                    raise PermissionError("Investigation input changed")
            self.blocked = False

    def recheck(self):
        """Prevent replay of any stale disclosure, including a result omitted from the final citations."""
        with self.store.locked():
            if self.blocked or any(self._current(key) != version for key, version in self.exposures.items()):
                raise PermissionError("Investigation input changed")


_active = ContextVar("planning_report", default=None)


@contextmanager
def reporting(store, check, entry, scope):
    """Collect exact finding IDs under the current execution grant and clear the scope even on interruption."""
    meta = entry.metadata
    report = _Report(store, check, meta["planning_request"], meta["planning_journal"],
                     scope.requested_by, scope.consumer)
    token = _active.set(report)
    try:
        yield report.created
    finally:
        _active.reset(token)


def check_provider():
    """Revalidate a running plan before disclosing another turn to the provider."""
    report = _active.get()
    if report:
        report.check()
        report.recheck()


def check_exposures():
    """Recheck all retained evidence at a tool boundary after verifying the worker claim."""
    report = _active.get()
    if report:
        report.recheck()


def observe_context(store, packet):
    """Pin only the selected and rendered context, including its displayed routing previews."""
    report = _active.get()
    if report:
        rows = [*packet.get("entries", []), *packet.get("routes", [])]
        report.observe(store, ((row["entry_id"], row["source_version"]) for row in rows))


def observe_selector(store, prompt):
    """Bind the nested selector's actual previews even if none are chosen for the investigator."""
    report = _active.get()
    if report:
        supplied = json.loads(prompt)
        rows = [*supplied["candidates"], *supplied["routes"]]
        report.observe(store, ((row.get("source_entry_id", row["entry_id"]), row["source_version"]) for row in rows))


def observe_guidance(store, rows):
    """Bind the authorized guidance supplied at startup or refreshed at a tool boundary."""
    report = _active.get()
    if report:
        report.observe(store, ((row["id"], None) for row in rows))


def observe_model_view(store, view):
    """Bind just the chosen graph or topic before Markdown rendering discards record identities."""
    report = _active.get()
    if report:
        records = [*view.concepts, *view.questions, *view.threads, *view.edges, *view.records.values()]
        report.observe(store, ((row["entry_id"], None) for row in records))


def _opened_records(rows):
    from opal.knowledge.knowledge_store import Entry

    for row in rows:
        yield row["entry_id"], _version(Entry.from_dict(row))
        for link in row.get("qualified_by", {}).get("links", []):
            yield link["relationship_id"], None
            yield link["source"].removeprefix("ctx:"), None
        for reason in row.get("reasons", []):
            for field in ("source_id", "relationship_id", "correcting_record_id"):
                if field in reason:
                    yield reason[field], None


def observe_tool(store, name, result):
    """Register typed memory results before a checkpoint can forget an unavailable source."""
    report = _active.get()
    if report is None or name not in {"discover", "read_entries", "get_network_context", "store_get", "store_read"}:
        return
    value = json.loads(result)
    if isinstance(value, dict) and ("error" in value or value.get("status") in {"restricted", "skipped"}):
        return
    if name in {"discover", "read_entries", "get_network_context"}:
        observe_context(store, value)
    else:
        report.observe(store, _opened_records([value] if name == "store_get" else value))


def bind_exposures(fields):
    """Merge scoped inputs with federation dependencies at creation and notebook finalization."""
    report = _active.get()
    if report and (report.blocked or report.exposures):
        report.recheck()
        fields["planning_input_versions"] = dict(report.exposures)
        fields["federation_input_ids"] = sorted(set(fields.get("federation_input_ids", ())).union(report.exposures))


def bind_report(store, author, parents, metadata):
    """Bind an active job's finding under the store lock, preserving any additional citations."""
    report = _active.get()
    if not report:
        return None, parents, metadata
    if store is not report.store or author not in ("system", report.requester):
        raise PermissionError("Unverified report author or workspace")
    report.check()
    fields = dict(metadata or {})
    bind_exposures(fields)
    fields.update(planning_request=report.key, planning_journal=report.journal,
                  derived_from_user=report.beneficiary)
    if report.requester:
        fields["requested_by"] = report.requester
    else:
        fields.pop("requested_by", None)
    return report.created, list(dict.fromkeys([*(parents or []), report.journal])), fields
