"""Define and materialize synthetic Pollinate recipient-routing cases.

Cases describe frozen evidence, one changed Pollinate thread, bounded user state,
and human-authored recipient labels. ``materialize_case`` writes a standalone
workspace without running Mycelium sessions, investigators, or model calls.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SyntheticEntry:
    """One stable Knowledge Store row used as evidence or active user state."""

    entry_id: str
    entry_type: str
    content: str
    source_user: str
    timestamp: str
    derived_from: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    share_scope: str = "workspace"
    stale: bool = False
    stale_reason: str | None = None

    def to_store_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["derived_from"] = list(self.derived_from)
        payload["source_hub"] = "synthetic"
        if self.stale_reason is None:
            payload.pop("stale_reason")
        return payload


@dataclass(frozen=True)
class SyntheticUserState:
    """Production-shaped user state plus fixture-only authorship audit IDs.

    The runner derives authorship from entries, passes awareness as surfaced
    evidence, and passes prepared versions through the durable-inbox gate.
    """

    user_id: str
    role: str
    active_targets: tuple[str, ...]
    authored_entry_ids: tuple[str, ...] = ()
    aware_entry_ids: tuple[str, ...] = ()
    prepared_material_versions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThreadCandidate:
    """One frozen changed Pollinate thread presented to the routing policy."""

    thread_id: str
    named_question: str
    evidence_entry_ids: tuple[str, ...]
    material_version: str


@dataclass(frozen=True)
class RecipientLabel:
    """A human decision for one candidate user, including its rationale."""

    user_id: str
    should_receive: bool
    rationale: str


@dataclass(frozen=True)
class RoutingCase:
    """A complete frozen input and gold recipient set for one routing decision."""

    case_id: str
    title: str
    project_objectives: tuple[str, ...]
    entries: tuple[SyntheticEntry, ...]
    users: tuple[SyntheticUserState, ...]
    thread: ThreadCandidate
    labels: tuple[RecipientLabel, ...]
    tags: tuple[str, ...]

    @property
    def expected_recipient_ids(self) -> tuple[str, ...]:
        return tuple(
            label.user_id
            for label in self.labels
            if label.should_receive
        )

    @property
    def configured_user_ids(self) -> tuple[str, ...]:
        return tuple(user.user_id for user in self.users)

    def validate(self) -> None:
        """Reject ambiguous cases so deterministic scores remain trustworthy."""
        if not self.case_id or not self.title:
            raise ValueError("Routing cases require a stable id and title.")

        entry_ids = [entry.entry_id for entry in self.entries]
        if len(entry_ids) != len(set(entry_ids)):
            raise ValueError(f"{self.case_id}: entry IDs must be unique.")

        user_ids = list(self.configured_user_ids)
        if len(user_ids) != len(set(user_ids)):
            raise ValueError(f"{self.case_id}: user IDs must be unique.")

        label_ids = [label.user_id for label in self.labels]
        if sorted(label_ids) != sorted(user_ids):
            raise ValueError(
                f"{self.case_id}: labels must cover every configured user exactly once."
            )

        unknown_evidence = set(self.thread.evidence_entry_ids) - set(entry_ids)
        if unknown_evidence:
            raise ValueError(
                f"{self.case_id}: thread references unknown evidence "
                f"{sorted(unknown_evidence)}."
            )

        known_ids = set(entry_ids)
        for user in self.users:
            unknown_state_ids = (
                set(user.authored_entry_ids) | set(user.aware_entry_ids)
            ) - known_ids
            if unknown_state_ids:
                raise ValueError(
                    f"{self.case_id}: {user.user_id} state references unknown entries "
                    f"{sorted(unknown_state_ids)}."
                )

        for label in self.labels:
            if not label.rationale.strip():
                raise ValueError(
                    f"{self.case_id}: {label.user_id} requires a gold rationale."
                )


@dataclass(frozen=True)
class MaterializedRoutingCase:
    """Paths written for a standalone, model-free synthetic workspace."""

    root: Path
    project_config_path: Path
    knowledge_store_path: Path
    routing_input_path: Path


def materialize_case(case: RoutingCase, root: Path) -> MaterializedRoutingCase:
    """Write one deterministic workspace without invoking any production agent."""
    case.validate()
    root.mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "schemas").mkdir(exist_ok=True)

    project_config_path = root / "project.yaml"
    project_config_path.write_text(
        yaml.safe_dump(_project_config(case), sort_keys=False),
        encoding="utf-8",
    )

    knowledge_store_path = root / "knowledge_store.jsonl"
    store_lines = [
        json.dumps(entry.to_store_dict(), sort_keys=True)
        for entry in case.entries
    ]
    knowledge_store_path.write_text(
        "\n".join(store_lines) + "\n",
        encoding="utf-8",
    )

    routing_input_path = root / "routing_case.json"
    routing_input_path.write_text(
        json.dumps(_routing_payload(case), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return MaterializedRoutingCase(
        root=root,
        project_config_path=project_config_path,
        knowledge_store_path=knowledge_store_path,
        routing_input_path=routing_input_path,
    )


def _project_config(case: RoutingCase) -> dict[str, Any]:
    return {
        "project": {
            "name": f"Synthetic routing case: {case.title}",
            "workspace_id": case.case_id,
            "hub_id": "synthetic",
            "description": " ".join(case.project_objectives),
            "objectives": [
                {
                    "id": f"objective-{index}",
                    "outcome": outcome,
                    "priority": "high",
                }
                for index, outcome in enumerate(case.project_objectives, start=1)
            ],
        },
        "paths": {
            "data": "./data",
            "schemas": "./schemas",
            "data_root": "./store",
        },
        "users": {
            user.user_id: {
                "role": user.role,
                "current_goals": list(user.active_targets),
            }
            for user in case.users
        },
        "pollinate": {"enabled": False},
    }


def _routing_payload(case: RoutingCase) -> dict[str, Any]:
    return {
        "fixture_version": 1,
        "case_id": case.case_id,
        "title": case.title,
        "project_objectives": list(case.project_objectives),
        "thread": asdict(case.thread),
        "users": [asdict(user) for user in case.users],
        "gold": {
            "recipient_user_ids": list(case.expected_recipient_ids),
            "labels": [asdict(label) for label in case.labels],
        },
        "tags": list(case.tags),
    }
