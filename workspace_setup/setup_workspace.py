#!/usr/bin/env python3
"""
Bootstrap a new workspace from the root project.yaml or a template distro.

Creates:
  - distros/<ws>/project.yaml          (copy of the template, workspace_id set)
  - distros/<ws>/project_instructions_<user>.md   (one per user in project.yaml,
                                       once the project has users)
  - store/<ws>/knowledge_store.jsonl   (empty)
  - store/<ws>/sessions/
  - data/<ws>/
  - schemas/<ws>/

Without --template, the template is the repository's root project.yaml minus
its server-wide sections (paths, auth, background_worker). It has no users, so
no instruction files are written until users are added. With --template, the
template is distros/<distro>/project.yaml, which must name its workspace_id;
this clones an existing workspace's configuration.

The user still has to: hand-edit distros/<ws>/project.yaml (project name,
description, users, datasets), drop input files into data/<ws>/, run
data_sensemaker to populate schemas/<ws>/, and pre-seed entries.

Usage:
    python workspace_setup/setup_workspace.py <workspace_id> [--template <distro>] [--force]

For a workspace built from a reviewed definition, use prepare_workspace.py instead.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from opal.workspace import validate_workspace_id            # noqa: E402
from render_project_instructions import render_for_distro   # noqa: E402

DISTROS_DIR = REPO_ROOT / "distros"
STORE_DIR = REPO_ROOT / "store"
DATA_DIR = REPO_ROOT / "data"
SCHEMAS_DIR = REPO_ROOT / "schemas"

_WORKSPACE_ID_LINE = re.compile(r'^(\s*workspace_id:\s*)"[^"]*"\s*$', re.MULTILINE)
SERVER_WIDE_SECTIONS = ("paths", "auth", "background_worker")


def _copy_template(template_yaml: Path, dest_yaml: Path, workspace_id: str) -> None:
    """Copy template project.yaml verbatim, rewriting the workspace_id line.

    Verbatim copy (rather than yaml.dump round-trip) preserves comments and
    key order. Fails loudly if no workspace_id line is present.
    """
    text = template_yaml.read_text()
    new_text, n = _WORKSPACE_ID_LINE.subn(rf'\1"{workspace_id}"', text, count=1)
    if n != 1:
        raise ValueError(
            f"{template_yaml} has no `workspace_id: \"...\"` line to rewrite."
        )
    dest_yaml.write_text(new_text)


def _copy_root_template(root_yaml: Path, dest_yaml: Path, workspace_id: str) -> None:
    """Write the root project.yaml as a workspace config: drop the server-wide
    sections a workspace cannot override, and set project.workspace_id. The
    YAML round trip drops the root file's comments."""
    config = yaml.safe_load(root_yaml.read_text()) or {}
    for section in SERVER_WIDE_SECTIONS:
        config.pop(section, None)
    config.setdefault("project", {})["workspace_id"] = workspace_id
    dest_yaml.write_text(yaml.safe_dump(config, sort_keys=False))


def _has_users(project_yaml: Path) -> bool:
    users = (yaml.safe_load(project_yaml.read_text()) or {}).get("users")
    return isinstance(users, dict) and bool(users)


def workspace_layout(workspace_id: str, repo_root: Path = REPO_ROOT) -> dict[str, Path]:
    """Return the canonical on-disk paths for a workspace, creating nothing.

    Single source of truth for the directory contract: distros, data, schemas,
    store, and tools. Both this script and workspace_setup/prepare_workspace.py
    resolve paths through here so the two entry points can never disagree.

    `tools_root` holds supplied tool bundles, which are code rather than data
    and so must not land under `data/` where the analysis tools would try to
    read them.
    """
    return {
        "distro_dir": repo_root / "distros" / workspace_id,
        "distro_yaml": repo_root / "distros" / workspace_id / "project.yaml",
        "data_root": repo_root / "data" / workspace_id,
        "schema_root": repo_root / "schemas" / workspace_id,
        "tools_root": repo_root / "tools" / workspace_id,
        "store_root": repo_root / "store" / workspace_id,
        "knowledge_store": repo_root / "store" / workspace_id / "knowledge_store.jsonl",
        "sessions_dir": repo_root / "store" / workspace_id / "sessions",
    }


def ensure_layout(workspace_id: str, repo_root: Path = REPO_ROOT) -> dict[str, Path]:
    """Create the workspace's directories and empty knowledge store, idempotently.

    Never truncates an existing knowledge_store.jsonl — `touch` only creates it
    when absent, so durable state survives re-runs.
    """
    paths = workspace_layout(workspace_id, repo_root)
    paths["distro_dir"].mkdir(parents=True, exist_ok=True)
    paths["store_root"].mkdir(parents=True, exist_ok=True)
    paths["sessions_dir"].mkdir(parents=True, exist_ok=True)
    paths["knowledge_store"].touch(exist_ok=True)
    paths["data_root"].mkdir(parents=True, exist_ok=True)
    paths["schema_root"].mkdir(parents=True, exist_ok=True)
    paths["tools_root"].mkdir(parents=True, exist_ok=True)
    return paths


def setup_workspace(
    workspace_id: str,
    template: str | None = None,
    force: bool = False,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Path]:
    """Bootstrap a workspace. Returns a dict of created paths.

    `template=None` starts from the root project.yaml; a name clones
    distros/<template>/project.yaml. Raises ValueError on bad workspace_id,
    missing template, or pre-existing layout when force=False.
    """
    validate_workspace_id(workspace_id)

    if template is None:
        template_yaml = repo_root / "project.yaml"
    else:
        template_yaml = repo_root / "distros" / template / "project.yaml"
    if not template_yaml.exists():
        raise ValueError(f"template not found: {template_yaml}")

    paths = workspace_layout(workspace_id, repo_root)
    distro_dir = paths["distro_dir"]
    distro_yaml = paths["distro_yaml"]
    store_root = paths["store_root"]
    ks_path = paths["knowledge_store"]
    sessions_dir = paths["sessions_dir"]
    data_root = paths["data_root"]
    schema_root = paths["schema_root"]

    # Validate before creating anything: a workspace_id mismatch must not leave
    # half a layout behind for the operator to clean up.
    #
    # Idempotent: if project.yaml already exists with the matching workspace_id
    # (e.g. checked in via git on a fresh EC2 pull), leave it untouched and
    # just provision the on-disk dirs + re-render instructions. --force still
    # forces a fresh copy from the template.
    reuse_existing_yaml = distro_yaml.exists() and not force
    if reuse_existing_yaml:
        existing_cfg = yaml.safe_load(distro_yaml.read_text()) or {}
        existing_ws = (existing_cfg.get("project") or {}).get("workspace_id")
        if existing_ws != workspace_id:
            raise ValueError(
                f"{distro_yaml.relative_to(repo_root)} exists but its "
                f"workspace_id is {existing_ws!r}, not {workspace_id!r}. "
                f"Re-run with --force to overwrite from template."
            )

    ensure_layout(workspace_id, repo_root)
    if not reuse_existing_yaml and template is None:
        _copy_root_template(template_yaml, distro_yaml, workspace_id)
    elif not reuse_existing_yaml:
        _copy_template(template_yaml, distro_yaml, workspace_id)

    instruction_files = render_for_distro(distro_dir) if _has_users(distro_yaml) else []

    return {
        "distro_yaml": distro_yaml,
        "store_root": store_root,
        "knowledge_store": ks_path,
        "sessions_dir": sessions_dir,
        "data_root": data_root,
        "schema_root": schema_root,
        "instructions": instruction_files,
    }


def _print_summary(workspace_id: str, paths: dict, repo_root: Path) -> None:
    def rel(p):
        return p.relative_to(repo_root) if isinstance(p, Path) else p

    print(f"Workspace '{workspace_id}' set up:")
    print(f"  {rel(paths['distro_yaml'])}")
    for f in paths["instructions"]:
        print(f"  {rel(f)}")
    print(f"  {rel(paths['knowledge_store'])} (empty)")
    print(f"  {rel(paths['sessions_dir'])}/")
    print(f"  {rel(paths['data_root'])}/")
    print(f"  {rel(paths['schema_root'])}/")
    print()
    print("Next steps (manual):")
    print(f"  1. Edit distros/{workspace_id}/project.yaml: project name, description, datasets, users.")
    if not paths["instructions"]:
        print("     Then write each user's instructions: venv/bin/python scripts/render_project_instructions.py")
    print(f"  2. Drop input data files into data/{workspace_id}/.")
    print(f"  3. Run data_sensemaker to populate schemas/{workspace_id}/.")
    print(f"  4. Pre-seed entries via KnowledgeStore.write_entry if needed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workspace_id", help="New workspace id (e.g. 'lab-staging').")
    parser.add_argument(
        "--template",
        default=None,
        help="Existing distro under distros/ to clone. Default: the root project.yaml.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing distros/<ws>/project.yaml. Never truncates store/<ws>/.",
    )
    args = parser.parse_args()
    try:
        paths = setup_workspace(args.workspace_id, args.template, args.force)
    except ValueError as e:
        print(f"setup_workspace: {e}", file=sys.stderr)
        return 1
    _print_summary(args.workspace_id, paths, REPO_ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
