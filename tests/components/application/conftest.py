"""Provide isolated workflow workspaces over the Yarrowia pilot input files.

The production registry builds executors with their resolved input and schema
paths. SessionRunner shares that context while each test keeps its own writable
store, sessions, and schemas. Start with workspace and runner_factory.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import pandas as pd
import pytest

from opal.project_config import ProjectConfig
from evals.session_runner import SessionRunner
from opal.tool_executors import (
    TOOL_DEFINITIONS,
    build_tool_executors,
)
from opal.workspace import WorkspaceRegistry

from evals.conftest import skip_no_llm  # re-export for tests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data"
DATA_DIR = DATA_ROOT / "yarrowia"
INSTRUCTIONS_PATH = PROJECT_ROOT / "src" / "project_instructions.md"


# ---------------------------------------------------------------------------
# Workspace + SessionRunner
# ---------------------------------------------------------------------------

def _build_registry(tmp_path: Path) -> WorkspaceRegistry:
    """Isolate writable state while using the pilot's actual workspace input paths."""
    cfg = ProjectConfig(str(PROJECT_ROOT))
    return WorkspaceRegistry(
        data_root=tmp_path,
        data_inputs_root=DATA_ROOT,
        schema_inputs_root=tmp_path / "_schemas",
        build_tool_executors=build_tool_executors,
        tool_definitions=TOOL_DEFINITIONS,
        project_config=cfg,
        distros_dir=PROJECT_ROOT / "distros",
    )


@pytest.fixture
def workspace(tmp_path):
    """Use Yarrowia input files with a fresh store and schemas under this test's directory."""
    reg = _build_registry(tmp_path)
    return reg.get("yarrowia")


@pytest.fixture
def runner_factory(tmp_path, workspace):
    """Build a SessionRunner for a given user_id. Each call yields a fresh
    runner against the same workspace — tests with multiple users do
    `runner_factory("jeff")` then `runner_factory("lummy")`."""
    schema_dir = workspace.schema_dir
    schema_dir.mkdir(exist_ok=True)

    def _make(user_id: str) -> SessionRunner:
        return SessionRunner(
            workspace,
            user_id=user_id,
            data_dir=str(workspace.data_dir),
            schema_dir=str(schema_dir),
            instructions_path=INSTRUCTIONS_PATH,
            verbose=False,
            max_iterations=10,
        )

    return _make


# ---------------------------------------------------------------------------
# Data-grounding helpers — used to detect fabricated IDs
# ---------------------------------------------------------------------------

def assert_persisted_source_schema(workspace, path: Path | str) -> None:
    """Require a readable schema bound to the actual source bytes after ingestion."""
    path = Path(path)
    schema_path = workspace.schema_dir / f"schema__{path.stem}.json"
    assert schema_path.is_file(), f"No persisted schema for {path.name}"
    schema = json.loads(schema_path.read_text())
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert schema["source_sha256"] == source_hash
    assert schema["sheets"], f"No sheet descriptions for {path.name}"

def feature_ids_in_file(path: Path | str) -> set[str]:
    """Return the row-index values (feature IDs) of a CSV/XLSX matrix.

    Used by tests to assert the model only references IDs that actually
    exist in the file — no hallucinated YALI0_FAKE001 protein names.
    """
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, index_col=0)
    else:
        df = pd.read_excel(p, sheet_name=0, index_col=0)
    return {str(x) for x in df.index}


def assert_no_fabricated_ids(text: str, valid_ids: set[str], id_pattern: str) -> None:
    """Fail if the response text contains IDs matching id_pattern that are
    not in valid_ids.

    id_pattern is a regex; matched substrings are checked against valid_ids.
    """
    import re
    candidates = set(re.findall(id_pattern, text))
    fabricated = candidates - valid_ids
    if fabricated:
        pytest.fail(
            f"Response contains {len(fabricated)} fabricated IDs not in source file: "
            f"{sorted(fabricated)[:10]}"
        )
