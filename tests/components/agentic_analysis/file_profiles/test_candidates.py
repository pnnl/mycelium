"""Test contract: opal.agentic_analysis.file_profiles.candidates surfaces confirmed profiles
from similarly-typed files as suggestions only, never as a stand-in for
confirmation of the file actually being inspected.

How: confirm profiles for a few files of matching and differing container
types, then assert candidates() for a new file of the same type returns
only the matching confirmed ones — excluding drafts, excluding the file's
own exact-hash match, and excluding a different container type — and that
each returned item is a trimmed projection carrying an explicit
"not confirmed for this file" note rather than a bare state field.
"""

from pathlib import Path

import pytest

from opal.agentic_analysis import file_profiles

from .conftest import valid_profile

pytestmark = pytest.mark.gate


def _write_source(tmp_path: Path, name: str, content: str) -> str:
    path = tmp_path / name
    path.write_text(content)
    return str(path)


def test_candidates_only_returns_confirmed_profiles(tmp_path, schema_dir):
    """A profile that's still a draft is not yet trustworthy enough to
    suggest to a different file — only confirmed profiles qualify."""
    drafted = _write_source(tmp_path, "draft_only.csv", "x,y\n1,2\n")
    confirmed_file = _write_source(tmp_path, "confirmed.csv", "x,y\n3,4\n")
    subject = _write_source(tmp_path, "subject.csv", "x,y\n5,6\n")

    file_profiles.save_draft(drafted, valid_profile(), schema_dir=schema_dir)
    file_profiles.save_draft(confirmed_file, valid_profile(), schema_dir=schema_dir)
    file_profiles.confirm(confirmed_file, {}, "jeff", schema_dir=schema_dir)

    results = file_profiles.candidates(subject, schema_dir=schema_dir)

    assert {r["relative_path"] for r in results} == {confirmed_file}


def test_candidates_excludes_exact_hash_self_match(tmp_path, schema_dir):
    """A byte-identical copy under a new name would already get the
    confirmed profile directly via get() — candidates() must not also list
    it as a mere suggestion for itself."""
    same_content = "x,y\n1,2\n"
    original = _write_source(tmp_path, "original.csv", same_content)
    renamed_copy = _write_source(tmp_path, "renamed_copy.csv", same_content)

    file_profiles.save_draft(original, valid_profile(), schema_dir=schema_dir)
    file_profiles.confirm(original, {}, "jeff", schema_dir=schema_dir)

    assert file_profiles.candidates(renamed_copy, schema_dir=schema_dir) == []


def test_candidates_excludes_different_container_type(tmp_path, schema_dir):
    confirmed_json = _write_source(tmp_path, "graph.json", '{"nodes": []}')
    subject_csv = _write_source(tmp_path, "subject.csv", "x,y\n1,2\n")

    file_profiles.save_draft(confirmed_json, valid_profile(), schema_dir=schema_dir)
    file_profiles.confirm(confirmed_json, {}, "jeff", schema_dir=schema_dir)

    assert file_profiles.candidates(subject_csv, schema_dir=schema_dir) == []


def test_candidates_projection_has_no_bare_state_field(tmp_path, schema_dir):
    confirmed_file = _write_source(tmp_path, "confirmed.csv", "x,y\n1,2\n")
    subject = _write_source(tmp_path, "subject.csv", "x,y\n9,9\n")
    file_profiles.save_draft(confirmed_file, valid_profile(), schema_dir=schema_dir)
    file_profiles.confirm(confirmed_file, {}, "jeff", schema_dir=schema_dir)

    [result] = file_profiles.candidates(subject, schema_dir=schema_dir)

    assert "state" not in result
    assert "not confirmed for this file" in result["note"]
