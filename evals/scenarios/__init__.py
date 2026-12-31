"""Shared scenario fixtures for evals.

Two flavors live here:

1. **Workspace snapshots** — `scenario_<name>/` directories that contain a
   pre-seeded `knowledge_store.jsonl`, `workspace.yaml`, `junctions.yaml`,
   and (optionally) `sessions/`, `notebooks/`. Loaded via
   `load_scenario_workspace(name, dest_root)`. These are the primary form:
   they let an eval run against realistic project state with the same code
   path that production uses (real `KnowledgeStore`, real session lifecycle).

2. **Python fixtures** — `scenario_1.py` and the JSON conversation scripts
   under `regression/`, `multi_user/`, `multi_session/`. Used by
   component-level tests that operate on in-memory `Entry` objects or
   user-says-X-system-asserts-Y conversation scripts. Not loaded through
   `load_scenario_workspace`.

Workspace-snapshot layout:
    scenario_<name>/
      workspace.yaml          minimal project.yaml: users, datasets, paths
      knowledge_store.jsonl   seeded entries (committed)
      seed.py                 deterministic regenerator for the JSONL
      junctions.yaml          per-junction expected behavior + fail modes
      README.md               story summary
      sessions/<user>/...     optional: pre-recorded session logs
      notebooks/...           optional: pre-existing investigation notebooks
      data/                   optional: data file symlinks if scenario uses them
      sequence.yaml           optional: a sequence case's steps (evals/cycle_sequences)
      withheld.yaml           optional: records kept out of the store until a step appends them
      history.yaml            optional: a sequence case's starting history, which
                              evals/cycle_sequences/seed.py writes the JSONL and sessions/ from
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SCENARIOS_DIR = Path(__file__).resolve().parent


@dataclass
class LoadedScenario:
    """A scenario snapshot copied into a working directory."""

    name: str
    workspace_root: Path
    manifest: dict[str, Any]
    junctions: dict[str, Any]

    @property
    def store_path(self) -> Path:
        return self.workspace_root / "knowledge_store.jsonl"

    @property
    def sessions_dir(self) -> Path:
        return self.workspace_root / "sessions"


def load_scenario_workspace(
    name: str,
    dest_root: Path,
    *,
    scenarios_dir: Path = SCENARIOS_DIR,
) -> LoadedScenario:
    """Copy scenario snapshot into dest_root/<name>/ and return a handle.

    Caller is responsible for dest_root being writable (typically pytest's
    tmp_path). The copy is one-shot: the scenario's committed JSONL becomes
    the *starting* state for the test, and the test mutates the copy freely.
    scenarios_dir defaults to this directory; a gate test that owns a tiny
    snapshot outside the eval corpus passes its own.

    Raises:
        ValueError: if no scenario with that name exists.
    """
    src = Path(scenarios_dir) / name
    if not (src / "workspace.yaml").is_file():
        raise ValueError(
            f"Scenario {name!r} not found or missing workspace.yaml at {src}"
        )

    dst = Path(dest_root) / name
    shutil.copytree(src, dst, dirs_exist_ok=True)

    manifest = yaml.safe_load((dst / "workspace.yaml").read_text())
    junctions_path = dst / "junctions.yaml"
    junctions = yaml.safe_load(junctions_path.read_text()) if junctions_path.exists() else {}

    return LoadedScenario(
        name=name,
        workspace_root=dst,
        manifest=manifest,
        junctions=junctions,
    )


__all__ = ["SCENARIOS_DIR", "LoadedScenario", "load_scenario_workspace"]
