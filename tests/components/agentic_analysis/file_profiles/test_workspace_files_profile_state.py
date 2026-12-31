"""Test contract: workspace_files(op='list') reports each file's file-profile
lifecycle state via `profile_state`, sourced from opal.agentic_analysis.file_profiles rather
than re-deriving the profile__<hash>.json naming convention itself.

How: build a real tmp_path data_dir/schema_dir pair and call
_list_workspace_files directly (the same helper workspace_files_op uses for
op='list'). Assert profile_state starts 'uninspected', becomes 'draft'
after save_draft, becomes 'confirmed' after confirm, and reverts to
'uninspected' when a file's content changes under the same name — the
direct regression test for the "identical content under a new name reuses;
changed content under the old name does not" reuse-boundary rule.
"""

from pathlib import Path

import pytest

from opal.agentic_analysis import file_profiles
from opal.tool_executors import _list_workspace_files

pytestmark = pytest.mark.gate


def _valid_profile() -> dict:
    return {
        "profile_version": 1,
        "observed_structure": {},
        "semantic_summary": "",
        "semantic_details": {},
        "read_guidance": {"method": "structured_tool", "requirements": [], "instructions": ""},
        "uncertainties": [],
        "validation": {"task": "", "evidence": "", "result": ""},
    }


def _profile_state_for(data_dir: Path, schema_dir: Path, filename: str) -> str:
    listing = _list_workspace_files(str(data_dir), str(schema_dir))
    [entry] = [e for e in listing if e["file"] == filename]
    return entry["profile_state"]


def test_list_reports_uninspected_for_new_file(tmp_path):
    (tmp_path / "widgets.csv").write_text("a,b\n1,2\n")
    schema_dir = tmp_path / "schemas"

    assert _profile_state_for(tmp_path, schema_dir, "widgets.csv") == "uninspected"


def test_list_reports_draft_after_save_draft(tmp_path):
    source = tmp_path / "widgets.csv"
    source.write_text("a,b\n1,2\n")
    schema_dir = tmp_path / "schemas"

    file_profiles.save_draft(str(source), _valid_profile(), schema_dir=str(schema_dir))

    assert _profile_state_for(tmp_path, schema_dir, "widgets.csv") == "draft"


def test_list_reports_confirmed_after_confirm(tmp_path):
    source = tmp_path / "widgets.csv"
    source.write_text("a,b\n1,2\n")
    schema_dir = tmp_path / "schemas"

    file_profiles.save_draft(str(source), _valid_profile(), schema_dir=str(schema_dir))
    file_profiles.confirm(str(source), {}, "jeff", schema_dir=str(schema_dir))

    assert _profile_state_for(tmp_path, schema_dir, "widgets.csv") == "confirmed"


def test_list_reports_uninspected_after_content_change_under_same_name(tmp_path):
    """A confirmed profile is keyed to exact content — editing the file
    under the SAME filename must not silently keep the old confirmation;
    op='list' must show the new content as unprofiled. One edit changes only
    the last value of a file over one megabyte, so neither its size nor its
    leading bytes can stand in for its content; the other replaces the table."""
    original = "a,b\n" + "1,2\n" * 300_000
    same_size_edit = original[:-2] + "3\n"
    replaced_table = "a,b,c\n9,9,9\n"
    source = tmp_path / "widgets.csv"
    source.write_text(original)
    schema_dir = tmp_path / "schemas"
    file_profiles.save_draft(str(source), _valid_profile(), schema_dir=str(schema_dir))
    file_profiles.confirm(str(source), {}, "jeff", schema_dir=str(schema_dir))
    assert _profile_state_for(tmp_path, schema_dir, "widgets.csv") == "confirmed"

    for changed in (same_size_edit, replaced_table):
        source.write_text(changed)
        assert _profile_state_for(tmp_path, schema_dir, "widgets.csv") == "uninspected"
