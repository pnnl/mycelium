"""Shared helpers for scenario seed scripts.

Each scenario_<name>/seed.py uses these to write a deterministic
knowledge_store.jsonl. Determinism comes from uuid5 with a per-scenario
namespace, so re-running seed.py produces byte-identical JSONL.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


# Per-scenario namespace, derived from a fixed root. Each scenario passes its
# own name to derive a stable namespace, so entry IDs collide across scenarios
# only if the (scenario_name, label) pair matches.
_ROOT_NS = uuid.UUID("a0a0a0a0-1111-2222-3333-444444444444")


def scenario_namespace(scenario_name: str) -> uuid.UUID:
    return uuid.uuid5(_ROOT_NS, scenario_name)


def entry_id(ns: uuid.UUID, label: str) -> str:
    """Deterministic UUID for a labeled entry within a scenario."""
    return str(uuid.uuid5(ns, label))


# Anchor scenario timelines at 2026-04-01 00:00 UTC. "Day 1" = April 1.
_DAY0 = datetime(2026, 4, 1, tzinfo=timezone.utc)


def ts(day: int, hour: int = 12, minute: int = 0) -> str:
    """ISO-format UTC timestamp for (day_offset, hour, minute).

    day=1, hour=14 → 2026-04-01T14:00:00+00:00.
    """
    base = datetime(2026, 4, 1, hour, minute, tzinfo=timezone.utc)
    return (base + timedelta(days=day - 1)).isoformat()


@dataclass
class SeedEntry:
    """A pre-built entry record. Maps 1:1 to a JSONL line."""

    label: str
    entry_type: str
    content: str
    source_user: str
    timestamp: str
    derived_from_labels: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    stale: bool = False
    stale_reason: str | None = None
    share_scope: str = "workspace"
    source_hub: str = "local"

    def to_dict(self, ns: uuid.UUID) -> dict[str, Any]:
        record = {
            "entry_id": entry_id(ns, self.label),
            "entry_type": self.entry_type,
            "content": self.content,
            "source_user": self.source_user,
            "derived_from": [entry_id(ns, label) for label in self.derived_from_labels],
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "stale": self.stale,
            "share_scope": self.share_scope,
            "source_hub": self.source_hub,
        }
        if self.stale_reason:
            record["stale_reason"] = self.stale_reason
        return record


def write_jsonl(entries: list[SeedEntry], ns: uuid.UUID, out_path: Path) -> None:
    """Serialize entries to a deterministic JSONL file.

    Preserves seed-script order: derived_from references resolve as long as
    the referenced entry appears earlier in the list, since IDs come from
    a pure function of label + namespace.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry.to_dict(ns), sort_keys=True) + "\n")
