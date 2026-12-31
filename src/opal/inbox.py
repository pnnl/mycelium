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
    secondary_summary: str
    alternative_summary: str
    reason: str
    target_advanced: str
    evidence_entry_ids: tuple[str, ...]
    utility: float
    prepared_at: str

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
        secondary_summary: str | None = None,
        alternative_summary: str = "",
    ) -> "InboxItem":
        identity = ":".join((
            "opal-inbox",
            workspace_id,
            recipient_user_id,
            thread_id,
            material_version,
        ))
        return cls(
            delivery_id=str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
            recipient_user_id=recipient_user_id,
            thread_id=thread_id,
            source_entry_id=source_entry_id,
            material_version=material_version,
            message=message,
            secondary_summary=(
                " ".join(secondary_summary.split())[:240]
                if secondary_summary and secondary_summary.strip()
                else _secondary_summary(message)
            ),
            alternative_summary=" ".join(alternative_summary.split())[:240],
            reason=reason,
            target_advanced=target_advanced,
            evidence_entry_ids=evidence_entry_ids,
            utility=utility,
            prepared_at=datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["evidence_entry_ids"] = list(self.evidence_entry_ids)
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "InboxItem":
        return cls(
            delivery_id=payload["delivery_id"],
            recipient_user_id=payload["recipient_user_id"],
            thread_id=payload["thread_id"],
            source_entry_id=payload["source_entry_id"],
            material_version=payload["material_version"],
            message=payload["message"],
            secondary_summary=payload.get("secondary_summary") or _secondary_summary(payload["message"]),
            alternative_summary=payload["alternative_summary"],
            reason=payload["reason"],
            target_advanced=payload["target_advanced"],
            evidence_entry_ids=tuple(payload["evidence_entry_ids"]),
            utility=float(payload["utility"]),
            prepared_at=payload["prepared_at"],
        )


def _secondary_summary(message: str) -> str:
    """Derive one compact mention from a prepared primary message without inference."""
    normalized = " ".join(str(message).split())
    first_sentence = normalized.split(". ", 1)[0].rstrip(".")
    return first_sentence[:240] + "."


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
            existing = {
                existing_item.delivery_id
                for existing_item in self._read_items(path)
            }
            if item.delivery_id in existing:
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
        limit: int = 3,
    ) -> tuple[InboxItem, ...]:
        """Return prepared items without changing their delivery state."""
        with self._lock:
            items = self._read_items(self._user_path(user_id))
            surfaced = self.surfaced_delivery_ids(user_id)
        unread = [
            item
            for item in items
            if item.delivery_id not in surfaced
        ]
        unread.sort(key=lambda item: (-item.utility, item.prepared_at, item.delivery_id))
        return tuple(unread[: max(0, limit)])

    def prepared_material_versions(self, user_id: str) -> set[str]:
        """Return all versions already admitted to this user's durable inbox."""
        return {
            item.material_version
            for item in self._read_items(self._user_path(user_id))
        }

    def surfaced_evidence_entry_ids(self, user_id: str) -> set[str]:
        """Return evidence contained in inbox items actually shown to this user."""
        surfaced = self.surfaced_delivery_ids(user_id)
        return {
            entry_id
            for item in self._read_items(self._user_path(user_id))
            if item.delivery_id in surfaced
            for entry_id in item.evidence_entry_ids
        }

    def surfaced_delivery_ids(self, user_id: str) -> set[str]:
        """Scan the user's unified logs for explicit user-visible receipts."""
        user_dir = self._sessions_dir / user_id
        if not user_dir.exists():
            return set()
        surfaced = set()
        for session_path in sorted(user_dir.glob("*.jsonl")):
            for event in _read_jsonl(session_path):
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
