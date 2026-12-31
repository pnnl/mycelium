"""Resolve browser workspaces exclusively from explicitly supplied evaluation copies.

The replay manifest names the original snapshot and its workspace. Each local
copy must supply independent files and remapped paths. Membership is read from
the copy's current distro on every request. LocalCatalog builds normal contexts.
"""
from dataclasses import replace
import json
import os
from pathlib import Path

from opal.project_config import ProjectConfig
from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors
from opal.workspace import RETIRED_WORKSPACE_MARKER, WorkspaceRegistry, validate_workspace_id


def _configuration(root, workspace):
    distro = root / "distros" / workspace
    if (distro / RETIRED_WORKSPACE_MARKER).exists():
        raise KeyError(workspace)
    store = root / "store" / workspace / "knowledge_store.jsonl"
    if not store.is_file() or store.resolve() != store or store.stat().st_nlink != 1:
        raise ValueError("Evaluation copy requires an existing independent knowledge store.")
    config = ProjectConfig(str(distro))
    paths = {"data_root": root / "store", "data": root / "data" / workspace,
             "schemas": root / "schemas" / workspace}
    for key, expected in paths.items():
        if config.path(key) != expected or not expected.is_dir():
            raise ValueError("Evaluation paths must resolve to the supplied local copy.")
    return config


def _inspect_copy(directory):
    root = directory.resolve(strict=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Use a private writable evaluation copy.")
    manifest = json.loads((root / "replay-manifest.json").read_text())
    source = Path(manifest["source"]).resolve()
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("The evaluation root must be distinct from the snapshot.")
    workspace = manifest["workspace"]
    validate_workspace_id(workspace)
    for area in ("store", "data", "distros", "schemas"):
        area_root = root / area
        tenant_root = area_root / workspace
        if tenant_root.resolve(strict=True) != tenant_root:
            raise ValueError("Evaluation roots must be independent directories.")
        for entry in tenant_root.rglob("*"):
            if entry.is_symlink() or entry.is_file() and entry.stat().st_nlink != 1:
                raise ValueError("Linked files are not independent evaluation inputs.")
    return root, workspace


class LocalCatalog:
    def __init__(self, roots):
        self.roots = {}
        self.registries = {}
        for directory in roots:
            root, workspace = _inspect_copy(directory)
            if workspace in self.roots:
                raise ValueError("Duplicate workspace in evaluation copies.")
            self.roots[workspace] = root
            self.registries[workspace] = WorkspaceRegistry(root / "store",
                build_tool_executors=build_tool_executors, tool_definitions=BACKGROUND_TOOL_DEFS,
                project_config=_configuration(root, workspace), distros_dir=root / "distros",
                data_inputs_root=root / "data", schema_inputs_root=root / "schemas")

    def member(self, workspace, viewer):
        root = self.roots.get(workspace)
        if root is None:
            return False
        try:
            return viewer in _configuration(root, workspace).users
        except (KeyError, FileNotFoundError):
            return False

    def context(self, workspace):
        config = _configuration(self.roots[workspace], workspace)
        return replace(self.registries[workspace].get(workspace), project_config=config)
