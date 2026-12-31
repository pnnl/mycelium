"""
Project Config — loads project.yaml.

Single import for any module that needs project-level context.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


class ProjectConfig:
    """
    Loads and exposes project configuration.

    Parameters
    ----------
    project_dir : str
        Root directory containing project.yaml.
    """

    def __init__(self, project_dir: str):
        self._root = Path(project_dir)
        config_path = self._root / "project.yaml"
        if not config_path.exists():
            raise FileNotFoundError(
                f"project.yaml not found in {project_dir}. "
                f"Expected at {config_path}."
            )
        with open(config_path) as f:
            self._config = yaml.safe_load(f)

    # -- Raw access --

    @property
    def raw(self) -> dict:
        return self._config

    # -- Paths --

    def path(self, key: str) -> Path:
        """Resolve a path from config relative to project root."""
        raw_path = self._config["paths"][key]
        return (self._root / raw_path).resolve()

    @property
    def data_dir(self) -> Path:
        return self.path("data")

    @property
    def schemas_dir(self) -> Path:
        return self.path("schemas")

    @property
    def data_root(self) -> Path:
        """Root directory for per-workspace storage.

        Each workspace_id becomes a subdirectory under this root. The server
        uses this via WorkspaceRegistry to route stateful tool calls.
        """
        p = self.path("data_root")
        p.mkdir(parents=True, exist_ok=True)
        return p

    # -- Project metadata --

    @property
    def project_name(self) -> str:
        return self._config["project"]["name"]

    @property
    def hub_id(self) -> str:
        """OPAL hub identifier; stamped onto every entry's source_hub field.

        Defaults to "local" if not set. Federation work will use this to
        track which hub authored each entry once entries flow between hubs.
        """
        return self._config.get("project", {}).get("hub_id", "local")

    @property
    def datasets(self) -> dict:
        return self._config.get("datasets", {})

    @property
    def project_description(self) -> str:
        return self._config.get("project", {}).get("description", "") or ""

    @property
    def project_objectives(self) -> tuple[dict[str, Any], ...]:
        """Return the structured objectives that steer thread ranking."""
        project = self._config.get("project", {}) or {}
        configured = project.get("objectives", [])
        if not isinstance(configured, list):
            raise ValueError("project.objectives must be a list")
        normalized = []
        seen = set()
        for raw in configured:
            if not isinstance(raw, dict):
                raise ValueError("Each project objective must be a mapping")
            objective_id = str(raw.get("id") or "").strip()
            outcome = str(raw.get("outcome") or "").strip()
            if not objective_id or not outcome:
                raise ValueError("Each project objective requires id and outcome")
            if objective_id in seen:
                raise ValueError(f"Duplicate project objective id: {objective_id}")
            seen.add(objective_id)
            criteria = raw.get("success_criteria", []) or []
            if not isinstance(criteria, list):
                raise ValueError(f"Objective {objective_id} success_criteria must be a list")
            normalized.append({
                "id": objective_id,
                "outcome": outcome,
                "priority": str(raw.get("priority") or "medium"),
                "success_criteria": [str(item) for item in criteria if str(item).strip()],
            })
        return tuple(normalized)

    @property
    def pollinate(self) -> dict:
        """Pollinate config block.

        Returns the `pollinate:` section verbatim, or an empty dict if absent.
        BackgroundWorker re-reads this on every tick via `ProjectConfig`'s
        construction in `WorkspaceRegistry._resolve_project_config`, so
        editing the source YAML moves the next scheduled fire without a
        server restart.
        """
        return self._config.get("pollinate", {}) or {}

    @property
    def llm(self) -> Any:
        """Return the workspace's own `llm` declaration as written, or None for the shared credential.

        Read from disk on every access, unlike the other properties, so a
        changed declaration applies to the next call even through a config
        cached when the workspace was first opened. opal.llm_credentials
        validates it.
        """
        config_path = self._root / "project.yaml"
        if not config_path.exists():
            return self._config.get("llm")
        with open(config_path) as f:
            return (yaml.safe_load(f) or {}).get("llm")

    @property
    def background_worker(self) -> dict:
        """Return global worker controls used when the MCP server starts."""
        return self._config.get("background_worker", {}) or {}

    @property
    def background_investigator(self) -> dict:
        """Return workspace-specific constraints for background investigations."""
        return self._config.get("background_investigator", {}) or {}

    @property
    def specialist_capability_packs(self) -> tuple[str, ...] | None:
        """Return an explicit investigator pack allowlist, or None for legacy defaults.

        Workspaces created before capability packs were introduced omit the
        section and retain the legacy specialist selection. New opt-in packs
        such as genome-scale modeling are not added implicitly. A present empty
        list intentionally gives the investigator only shared primitives.
        """
        capabilities = self._config.get("capabilities")
        if capabilities is None:
            return None
        if not isinstance(capabilities, dict):
            raise ValueError("project.yaml capabilities must be a mapping")
        specialist = capabilities.get("specialist", [])
        if not isinstance(specialist, list) or not all(
            isinstance(pack, str) and pack.strip()
            for pack in specialist
        ):
            raise ValueError("project.yaml capabilities.specialist must be a list of names")
        return tuple(dict.fromkeys(pack.strip() for pack in specialist))

    # -- Users --

    @property
    def users(self) -> dict:
        return self._config.get("users", {})

    @property
    def pollinate_user_profiles(self) -> dict[str, dict[str, Any]]:
        """Return normalized stable roles and current targets for recipient routing."""
        profiles = {}
        for user_id, raw in self.users.items():
            if not isinstance(raw, dict):
                raise ValueError(f"User profile for {user_id!r} must be a mapping")
            profiles[user_id] = {
                "role": str(raw.get("role") or "researcher"),
                "expertise": _string_list(raw.get("expertise")),
                "interests": _string_list(raw.get("interests")),
                "research_background": _string_list(raw.get("research_background")),
                "datasets": _string_list(raw.get("datasets")),
                "current_goals": _string_list(raw.get("current_goals") or raw.get("goals")),
                "owns_objectives": _string_list(raw.get("owns_objectives")),
            }
        return profiles

    def user_info(self, user_id: str) -> dict:
        users = self.users
        if user_id not in users:
            raise KeyError(
                f"User '{user_id}' not in project config. "
                f"Known users: {list(users.keys())}"
            )
        return users[user_id]

    def user_persona(self, user_id: str) -> dict:
        """Return the full persona for a user, with defaults for optional fields.

        Persona is intentionally minimal: declared up-front in project.yaml are
        only stable labels (role). Everything else — expertise, dataset focus,
        goals — emerges from the user's interactions captured in the knowledge
        store and session logs.
        """
        info = self.user_info(user_id)
        return {
            "role": info.get("role", "researcher"),
        }


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    raise ValueError(f"Expected a string or list of strings, got {type(value).__name__}")
