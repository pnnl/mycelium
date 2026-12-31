"""Test contract: the workspace-setup skill reads the same wherever an agent finds it.

How: compare the two copies that ship.
Out of scope: whether a model chooses the skill (evals/skill_discovery) and live
pilot deployment.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.gate


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DISCOVERED_SKILL = REPO_ROOT / ".claude" / "skills" / "workspace-setup" / "SKILL.md"
SETUP_FOLDER_SKILL = REPO_ROOT / "workspace_setup" / "SKILL.md"


def test_both_workspace_setup_copies_are_identical():
    """The copy agents discover and the copy beside the setup scripts have the
    same bytes, so an edit to one that misses the other fails here.
    """
    assert DISCOVERED_SKILL.read_bytes() == SETUP_FOLDER_SKILL.read_bytes()
