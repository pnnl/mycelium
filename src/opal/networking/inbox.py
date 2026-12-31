"""Persist prepared per-user inbox messages and derive unread state.

Prepared items append to one hashed-user JSONL file. Actual surfacing remains
authoritative in the unified session logs through ``surfaced_delivery_ids``;
therefore reading or prefetching the inbox never consumes an item. ``InboxStore``
is the public entry point for enqueue and unread selection.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.RLock] = {}


@dataclass(frozen=True)
class InboxItem:
    """One immutable prepared activation addressed to exactly one user."""

    delivery_id: str
    recipient_user_id: str
    thread_id: str
    source_entry_id: str
    material_version: str
    message: str
    alternative_summary: str
    reason: str
    target_advanced: str
    evidence_entry_ids: tuple[str, ...]
    utility: float
    prepared_at: str
    alternative_entry_ids: tuple[str, ...] = ()
    authoring_id: str | None = None
    purpose: str | None = None

    @property
    def planned(self) -> bool:
        """Keep planning rows out of legacy readers even if one marker was damaged."""
        return self.purpose is not None or self.delivery_id.startswith("mycelium:")

    @classmethod
    def create(
        cls,
        *,
        workspace_id: str,
        recipient_user_id: str,
        thread_id: str,
        source_entry_id: str,
        material_version: str,
        message: str,
        reason: str,
        target_advanced: str,
        evidence_entry_ids: tuple[str, ...],
        utility: float,
        alternative_summary: str = "",
        alternative_entry_ids: tuple[str, ...] = (),
        identity: str | None = None,
        authoring_id: str | None = None,
    ) -> "InboxItem":
        """Build one row whose ID is stable for its workspace, recipient and identity.

        A news row is identified by its thread and material version: one version,
        one telling. A step row passes its own ``identity``, which replaces the
        thread and version in the ID's input so work on an already-told version
        is not dropped as a replay. No field records the identity on the row.
        """
        row_identity = (thread_id, material_version) if identity is None else (identity,)
        return cls(
            delivery_id=_delivery_id(workspace_id, recipient_user_id, row_identity),
            recipient_user_id=recipient_user_id,
            thread_id=thread_id,
            source_entry_id=source_entry_id,
            material_version=material_version,
            message=message,
            alternative_summary=" ".join(alternative_summary.split())[:240],
            reason=reason,
            target_advanced=target_advanced,
            evidence_entry_ids=evidence_entry_ids,
            utility=utility,
            prepared_at=datetime.now(timezone.utc).isoformat(),
            alternative_entry_ids=alternative_entry_ids, authoring_id=authoring_id,
        )

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.authoring_id is None:
            del payload["authoring_id"]
        if self.purpose is None:
            del payload["purpose"]
        payload["evidence_entry_ids"] = list(self.evidence_entry_ids)
        if self.alternative_entry_ids:
            payload["alternative_entry_ids"] = list(self.alternative_entry_ids)
        else:
            del payload["alternative_entry_ids"]
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "InboxItem":
        """Load a row; a key that rows written earlier carry and this class no longer has is ignored."""
        return cls(
            delivery_id=payload["delivery_id"],
            recipient_user_id=payload["recipient_user_id"],
            thread_id=payload["thread_id"],
            source_entry_id=payload["source_entry_id"],
            material_version=payload["material_version"],
            message=payload["message"],
            alternative_summary=payload["alternative_summary"],
            reason=payload["reason"],
            target_advanced=payload["target_advanced"],
            evidence_entry_ids=tuple(payload["evidence_entry_ids"]),
            utility=float(payload["utility"]),
            prepared_at=payload["prepared_at"],
            alternative_entry_ids=tuple(payload.get("alternative_entry_ids", ())),
            authoring_id=payload.get("authoring_id"), purpose=payload.get("purpose"),
        )


def step_identity(journal_entry_id: str) -> str:
    """The identity of a step row: the Germinate journal that gave the step."""
    return "step:" + journal_entry_id


def step_delivery_id(*, workspace_id: str, recipient_user_id: str, journal_entry_id: str) -> str:
    """The delivery ID of the row that carries this journal's step to this person, whether or not it was written."""
    return _delivery_id(workspace_id, recipient_user_id, (step_identity(journal_entry_id),))


def _delivery_id(workspace_id: str, recipient_user_id: str, row_identity: tuple[str, ...]) -> str:
    id_input = ":".join(("opal-inbox", workspace_id, recipient_user_id, *row_identity))
    return str(uuid.uuid5(uuid.NAMESPACE_URL, id_input))


class InboxStore:
    """Append prepared items and derive unread state from unified session logs."""

    def __init__(self, workspace_root: Path, sessions_dir: Path | None = None):
        self._root = Path(workspace_root)
        self._inbox_dir = self._root / "inbox"
        self._sessions_dir = Path(sessions_dir or self._root / "sessions")
        self._inbox_dir.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for(self._inbox_dir)

    def enqueue(self, item: InboxItem) -> bool:
        """Append a new prepared item, returning false for an idempotent replay."""
        path = self._user_path(item.recipient_user_id)
        with self._lock:
            for previous in self._read_items(path):
                if previous.delivery_id == item.delivery_id:
                    if (item.planned or previous.planned) and item != previous:
                        raise ValueError("Conflicting prepared delivery")
                    return False
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(item.to_dict(), sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return True

    def unread(
        self,
        user_id: str,
        *,
        limit: int | None = 3,
    ) -> tuple[InboxItem, ...]:
        """Return prepared items, best first, without changing their delivery state; `limit=None` returns every one."""
        with self._lock:
            items = self._read_items(self._user_path(user_id))
            surfaced = self.surfaced_delivery_ids(user_id)
        unread = [
            item
            for item in items
            if item.delivery_id not in surfaced
        ]
        unread.sort(key=lambda item: (-item.utility, item.prepared_at, item.delivery_id))
        if limit is None:
            return tuple(unread)
        return tuple(unread[: max(0, limit)])

    def prepared_items(self, user_id: str) -> tuple[InboxItem, ...]:
        """Return one recipient's immutable inbox history without marking anything read."""
        with self._lock:
            return tuple(self._read_items(self._user_path(user_id)))

    def prepared_material_versions(self, user_id: str) -> set[str]:
        """Return all versions already admitted to this user's durable inbox."""
        return {
            item.material_version
            for item in self._read_items(self._user_path(user_id))
        }

    def prepared_delivery_ids(self, user_id: str) -> set[str]:
        """Return the delivery IDs of every row in this user's durable inbox, shown or not."""
        return {
            item.delivery_id
            for item in self._read_items(self._user_path(user_id))
        }

    def surfaced_evidence_entry_ids(self, user_id: str, *, store=None) -> set[str]:
        """Return evidence contained in inbox items actually shown to this user."""
        surfaced = self.surfaced_delivery_ids(user_id, include_browser=False)
        evidence = set()
        for item in self.prepared_items(user_id):
            # Legacy routing has no planning policy or sealed answer. Its awareness
            # must never expose a review request or a restricted optional notice.
            if item.planned or item.delivery_id not in surfaced:
                continue
            if store is not None:
                source = store.get_visible_entry(item.source_entry_id, user_id)
                if source is None or source.metadata.get("discovery"):
                    continue
                if any(not store._index.context_lineage(key, user_id, "network", None)[0]
                       for key in item.evidence_entry_ids):
                    continue
            evidence.update(item.evidence_entry_ids)
        return evidence

    def surfaced_delivery_ids(self, user_id: str, *, include_browser=True) -> set[str]:
        """Scan the user's unified logs for explicit user-visible receipts."""
        user_dir = self._sessions_dir / user_id
        if not user_dir.exists():
            return set()
        surfaced = set()
        for session_path in sorted(user_dir.glob("*.jsonl")):
            for event in _read_jsonl(session_path):
                if include_browser and event.get("event") == "delivery_presented" and event.get("delivery_id"):
                    surfaced.add(event["delivery_id"])
                    continue
                if event.get("event") != "turn" or event.get("role") != "assistant":
                    continue
                delivery_ids = event.get("surfaced_delivery_ids") or []
                if isinstance(delivery_ids, list):
                    surfaced.update(
                        str(delivery_id)
                        for delivery_id in delivery_ids
                        if delivery_id
                    )
        return surfaced

    def _user_path(self, user_id: str) -> Path:
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]
        return self._inbox_dir / f"{digest}.jsonl"

    @staticmethod
    def _read_items(path: Path) -> list[InboxItem]:
        return [InboxItem.from_dict(payload) for payload in _read_jsonl(path)]


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Corrupt JSONL at {path}:{line_number}: {error}."
                ) from error
            if not isinstance(payload, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}.")
            events.append(payload)
    return events
