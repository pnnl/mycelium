"""Open isolated browser workspaces containing permitted Yarrowia evidence.

The catalog stages a reviewed scientific projection in two writable demo copies
and limits membership to two demo researchers. The source is used only by the
projection reader. Start with ScienceDemoCatalog.
"""

from dataclasses import replace
from pathlib import Path

import yaml

from opal.knowledge.browser_basis import atomic_write
from opal.optimization.demo_server import private_directory
from opal.project_config import ProjectConfig
from opal.workspace import RETIRED_WORKSPACE_MARKER, WorkspaceRegistry

WORKSPACES = ("yarrowia-science-demo", "yarrowia-science-alternate")
STUDY_OBJECTIVE = dict(id="sampling-time-comparisons", priority="high",
                       outcome="Assess how sampling time affects interpretation of treatment comparisons.")
USERS = {
    "demo-jeff": {"name": "Demo Jeff", "role": "Proteomics researcher"},
    "demo-lummy": {"name": "Demo Lummy", "role": "Metabolomics and lipidomics researcher"},
}


def _write_configuration(directory, workspace, *, operator_review=False):
    path = directory / "project.yaml"
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError(f"Expected an independent demo project file at {path}")
    name = "Yarrowia study" if workspace == WORKSPACES[0] else "Yarrowia study · second run"
    config = {
        "project": {"name": name,
                    "description": "Y. lipolytica bioreactor study with proteomics and lipidomics evidence."},
        "paths": {"data_root": "../../store", "data": f"../../data/{workspace}",
                  "schemas": f"../../schemas/{workspace}"},
        "users": USERS,
        "capabilities": {"specialist": []},
        "science_demo": True,
        "session_decisions": {"enabled": True, "roles": [user["role"] for user in USERS.values()]},
    }
    if path.exists():
        existing = yaml.safe_load(path.read_text())
        if existing != config:
            return
    # Upgrade only the exact previously generated demo manifest. An explicitly
    # edited local declaration (including an empty list) remains authoritative.
    config["project"]["workspace_id"] = workspace
    config["project"]["objectives"] = [STUDY_OBJECTIVE] if workspace == WORKSPACES[0] else []
    if operator_review and workspace == WORKSPACES[0]:
        from opal.optimization.science_workspace import OWNER

        config["pollinate"] = {"enabled": True}
        config["germinate"] = {"enabled": True}
        config["planning"] = dict(mode="active", signal=True, contacts={OWNER: ["review"]})
    atomic_write(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode("utf-8"))


class ScienceDemoCatalog:
    def __init__(self, root: Path, source: Path, *, operator_review=False):
        from opal.optimization.science_demo_source import stage_science_evidence
        from opal.optimization.science_workspace import seed_study_decision
        from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors

        self.root = private_directory(root)
        if source.resolve(strict=True).is_relative_to(self.root):
            raise ValueError("Stage scientific evidence from outside the writable demo workspaces.")
        for area in ("store", "data", "schemas", "distros"):
            directory = private_directory(self.root / area)
            for workspace in WORKSPACES:
                private_directory(directory / workspace)
        for workspace in WORKSPACES:
            _write_configuration(self.root / "distros" / workspace, workspace, operator_review=operator_review)
            self._configuration(workspace)
            stage_science_evidence(source, self._store_path(workspace))
        self._registry = WorkspaceRegistry(
            self.root / "store",
            build_tool_executors=build_tool_executors,
            tool_definitions=BACKGROUND_TOOL_DEFS,
            project_config=self._configuration(WORKSPACES[0]),
            distros_dir=self.root / "distros",
            data_inputs_root=self.root / "data",
            schema_inputs_root=self.root / "schemas",
        )
        from opal.knowledge.workspace_objectives import publish_configured_objectives
        for workspace in WORKSPACES:
            ctx = self.context(workspace)
            if "objectives" in ctx.project_config.raw["project"]:
                publish_configured_objectives(ctx.store, workspace, ctx.project_config, origin="demo_manifest")
            seed_study_decision(ctx)

    def _store_path(self, workspace):
        return self.root / "store" / workspace / "knowledge_store.jsonl"

    def _configuration(self, workspace):
        if workspace not in WORKSPACES:
            raise KeyError(workspace)
        directory = self.root / "distros" / workspace
        if (directory / RETIRED_WORKSPACE_MARKER).exists():
            raise FileNotFoundError(workspace)
        config = ProjectConfig(str(directory))
        paths = {"data_root": self.root / "store", "data": self.root / "data" / workspace,
                 "schemas": self.root / "schemas" / workspace}
        if any(config.path(key) != expected or not expected.is_dir() for key, expected in paths.items()):
            raise ValueError("The scientific workspace paths must stay inside demo state.")
        if config.raw.get("science_demo") is not True or set(config.users) - set(USERS):
            raise ValueError("The scientific workspace requires its isolated demo identities.")
        store = self._store_path(workspace)
        if store.is_symlink() or (store.exists() and store.stat().st_nlink != 1):
            raise ValueError("The scientific demo store must be independently writable.")
        return config

    def member(self, workspace, viewer):
        if workspace not in WORKSPACES or viewer not in USERS:
            return False
        try:
            return viewer in self._configuration(workspace).users
        except FileNotFoundError:
            return False

    def context(self, workspace):
        config = self._configuration(workspace)
        return replace(self._registry.get(workspace), project_config=config)
