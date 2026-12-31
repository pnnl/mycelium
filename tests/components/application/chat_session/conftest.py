"""
Fixtures for the chat-session regression suite.

Drives `SessionRunner` against real data files (read-only inputs from the
repo's `data/`) and an isolated tmp_path workspace for everything stateful
(knowledge_store, sessions, schemas).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opal.project_config import ProjectConfig
from evals.session_runner import SessionRunner
from opal.tool_executors import TOOL_DEFINITIONS, build_tool_executors
from opal.workspace import WorkspaceRegistry, WorkspaceContext


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_INPUTS_ROOT = PROJECT_ROOT / "data"
DISTROS_DIR = PROJECT_ROOT / "distros"
INSTRUCTIONS_PATH = PROJECT_ROOT / "src" / "project_instructions.md"
# Schemas land at the repo's persistent schemas/ dir so a test run leaves
# them on disk for inspection (and matches the production layout). The
# rest of the workspace state (knowledge_store, sessions, notebooks)
# stays in tmp_path so each test starts clean.
SCHEMA_INPUTS_ROOT = PROJECT_ROOT / "schemas"


def _build_registry(tmp_path: Path) -> WorkspaceRegistry:
    cfg = ProjectConfig(str(PROJECT_ROOT))
    return WorkspaceRegistry(
        data_root=tmp_path,
        build_tool_executors=build_tool_executors,
        tool_definitions=TOOL_DEFINITIONS,
        project_config=cfg,
        distros_dir=DISTROS_DIR,
        data_inputs_root=DATA_INPUTS_ROOT,
        schema_inputs_root=SCHEMA_INPUTS_ROOT,
    )


@pytest.fixture
def registry(tmp_path):
    return _build_registry(tmp_path)


@pytest.fixture
def runner_factory(registry):
    """Returns a function (workspace_id, user_id) -> (workspace, runner)."""

    def _make(workspace_id: str, user_id: str) -> tuple[WorkspaceContext, SessionRunner]:
        ws = registry.get(workspace_id)
        runner = SessionRunner(
            ws,
            user_id=user_id,
            data_dir=str(ws.data_dir),
            schema_dir=str(ws.schema_dir),
            instructions_path=INSTRUCTIONS_PATH,
            verbose=True,
            max_iterations=20,
        )
        return ws, runner

    return _make
