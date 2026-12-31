"""Shared fixtures for opal.agentic_analysis.file_profiles tests: a real file to hash and a
minimal, structurally-valid envelope to build test cases from."""

from pathlib import Path
from typing import Any, Dict

import pytest


@pytest.fixture
def schema_dir(tmp_path: Path) -> str:
    return str(tmp_path / "schemas")


@pytest.fixture
def source_file(tmp_path: Path) -> str:
    path = tmp_path / "source.csv"
    path.write_text("a,b\n1,2\n")
    return str(path)


def valid_profile(**overrides: Any) -> Dict[str, Any]:
    profile = {
        "profile_version": 1,
        "observed_structure": {"columns": ["a", "b"]},
        "semantic_summary": "Two-column numeric table.",
        "semantic_details": {"units": "unspecified"},
        "read_guidance": {
            "method": "structured_tool",
            "requirements": [],
            "instructions": "Read with pandas.read_csv.",
        },
        "uncertainties": [],
        "validation": {"task": "", "evidence": "", "result": ""},
    }
    profile.update(overrides)
    return profile
