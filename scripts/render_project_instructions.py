#!/usr/bin/env python3
"""Render project_instructions.md from the .j2 template.

Two outputs:
  1. src/project_instructions.md — runtime template with FILL_IN_* placeholders.
     SessionRunner substitutes both at runtime (see evals/session_runner.py).
  2. For each distros/<workspace_id>/project.yaml, paste-ready per-user files at
     distros/<workspace_id>/project_instructions_<user>.md with both ids baked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = REPO_ROOT / "src"
TEMPLATE_NAME = "project_instructions.md.j2"
RUNTIME_OUT = REPO_ROOT / "src" / "project_instructions.md"
DISTROS_DIR = REPO_ROOT / "distros"


def _users(distro_yaml_path: Path) -> list[str]:
    cfg = yaml.safe_load(distro_yaml_path.read_text())
    users = cfg.get("users") or {}
    if not isinstance(users, dict) or not users:
        raise ValueError(f"{distro_yaml_path}: users must be a non-empty mapping")
    return list(users.keys())


def _template():
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
    )
    return env.get_template(TEMPLATE_NAME)


def render_instruction_text(workspace_id: str, user_id: str) -> str:
    """Render one user's paste-ready instructions without writing anything.

    Callers that need to compare against an existing file before overwriting it
    (workspace_setup/prepare_workspace.py) go through here, so preflight and write can
    never diverge on template or substitution.
    """
    return _template().render(workspace_id=workspace_id, user_id=user_id)


def instruction_path(distro_dir: Path, user_id: str) -> Path:
    return distro_dir / f"project_instructions_{user_id}.md"


def render_for_distro(distro_dir: Path) -> list[Path]:
    """Write `project_instructions_<user>.md` for every user in this distro's
    project.yaml. Returns the list of files written. Distro folder name is the
    workspace_id by convention.

    Raises ValueError if the distro lacks a project.yaml or has no users.
    """
    distro_yaml = distro_dir / "project.yaml"
    if not distro_yaml.exists():
        raise ValueError(f"{distro_dir}: no project.yaml")
    workspace_id = distro_dir.name
    written: list[Path] = []
    for user_id in _users(distro_yaml):
        out = instruction_path(distro_dir, user_id)
        out.write_text(render_instruction_text(workspace_id, user_id))
        written.append(out)
    return written


def main() -> None:
    # 1. Runtime template — SessionRunner substitutes both placeholders at runtime.
    RUNTIME_OUT.write_text(_template().render(
        workspace_id="FILL_IN_YOUR_WORKSPACE_ID",
        user_id="FILL_IN_YOUR_USER_ID",
    ))
    print(f"Wrote {RUNTIME_OUT.relative_to(REPO_ROOT)} (runtime template)")

    # 2. Per-distro paste-ready files. Distro folder name == workspace_id.
    if not DISTROS_DIR.exists():
        return
    for distro_dir in sorted(p for p in DISTROS_DIR.iterdir() if p.is_dir()):
        if not (distro_dir / "project.yaml").exists():
            continue
        for out in render_for_distro(distro_dir):
            print(f"Wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError) as e:
        print(f"render_project_instructions: {e}", file=sys.stderr)
        sys.exit(1)
