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
        """Return locally authorized objectives for consumers that have no viewer or source context."""
        return self.objectives_for_editions(())

    def objectives_for_editions(self, editions) -> tuple[dict[str, Any], ...]:
        """Include explicit workspace adoptions only when the caller can use the reviewed source edition."""
        visible = {tuple(edition) for edition in editions}
        project = self._config.get("project", {}) or {}
        configured = project.get("objectives", [])
        normalized = normalize_objectives(configured)
        selected = []
        for raw, objective in zip(configured, normalized):
            objective_id = objective['id']
            if 'adopted_from' in raw:
                adoption = raw['adopted_from']
                if (not isinstance(adoption, dict) or set(adoption) != {'edition', 'scope', 'approved_by'}
                        or adoption['scope'] != 'workspace' or adoption['approved_by'] not in self.users
                        or raw.get('owner') != adoption['approved_by']):
                    raise ValueError(f"Objective {objective_id} requires an explicit local owner and workspace scope")
                edition = adoption['edition']
                if not isinstance(edition, list) or len(edition) != 5 or not all(isinstance(part, str) and part for part in edition):
                    raise ValueError(f"Objective {objective_id} requires an exact source edition")
                if tuple(edition) not in visible:
                    continue
            selected.append(objective)
        return tuple(selected)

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
    def mycelium_model(self) -> dict[str, Any]:
        """Scientific-model settings with defaults; disabled unless exactly true.

        Raises ValueError for a malformed section rather than guessing.
        """
        section = self._config.get("mycelium_model", {}) or {}
        if not isinstance(section, dict):
            raise ValueError("mycelium_model must be a mapping")
        unknown = set(section) - {"enabled", "max_threads_per_run", "max_prompt_bytes"}
        if unknown:
            raise ValueError(f"Unknown mycelium_model setting(s): {sorted(unknown)}")
        enabled = section.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("mycelium_model.enabled must be true or false")
        settings = {
            "enabled": enabled,
            "max_threads_per_run": section.get("max_threads_per_run", 8),
            "max_prompt_bytes": section.get("max_prompt_bytes", 200_000),
        }
        for key in ("max_threads_per_run", "max_prompt_bytes"):
            value = settings[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"mycelium_model.{key} must be a positive integer")
        return settings

    @property
    def germinate(self) -> dict[str, Any]:
        """Require Pollinate for Germinate. Retain second_look_days for older files without scheduling work."""
        section = self._config.get("germinate")
        if section is None:
            section = {}
        if not isinstance(section, dict):
            raise ValueError("germinate must be a mapping")
        unknown = set(section) - {"enabled", "second_look_days"}
        if unknown:
            raise ValueError(f"Unknown germinate setting(s): {sorted(unknown)}")
        enabled = section.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("germinate.enabled must be true or false")
        second_look_days = section.get("second_look_days", 7)
        if isinstance(second_look_days, bool) or not isinstance(second_look_days, int) or second_look_days < 1:
            raise ValueError("germinate.second_look_days must be a positive integer")
        if enabled and (not isinstance(self.pollinate, dict) or self.pollinate.get("enabled") is not True):
            raise ValueError("germinate.enabled requires pollinate.enabled: Germinate would have nothing to read")
        return {"enabled": enabled, "second_look_days": second_look_days}

    def reload(self) -> "ProjectConfig":
        """Return a fresh instance read from the same project directory."""
        return ProjectConfig(str(self._root))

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

def normalize_objectives(configured: list) -> tuple[dict[str, Any], ...]:
    """Validate the complete objective list before publishing or ranking its records."""
    if not isinstance(configured, list):
        raise ValueError("project.objectives must be a list")
    normalized = []
    seen = set()
    for raw in configured:
        if not isinstance(raw, dict):
            raise ValueError("Each project objective must be a mapping")
        objective_id, outcome = raw.get("id"), raw.get("outcome")
        if not all(isinstance(value, str) and value.strip() for value in (objective_id, outcome)):
            raise ValueError("Each project objective requires id and outcome")
        objective_id = objective_id.strip()
        if objective_id in seen:
            raise ValueError(f"Duplicate project objective id: {objective_id}")
        seen.add(objective_id)
        priority = raw.get("priority", "medium")
        if not isinstance(priority, str) or not priority.strip():
            raise ValueError(f"Objective {objective_id} priority must be text")
        criteria = raw.get("success_criteria", [])
        if not isinstance(criteria, list) or any(not isinstance(item, str) or not item.strip() for item in criteria):
            raise ValueError(f"Objective {objective_id} success_criteria must be a list of text")
        normalized.append(dict(id=objective_id, outcome=outcome.strip(), priority=priority.strip(),
                               success_criteria=[item.strip() for item in criteria]))
    return tuple(normalized)
