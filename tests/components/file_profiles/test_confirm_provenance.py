"""Test contract: opal.file_profiles.confirm records who confirmed a
profile and when, refuses to promote a hash with no draft, and keeps
confirmation-owned fields (source identity, state, provenance) out of
reach of the corrections a caller can submit.

How: draft a profile, confirm it, and assert confirmed_by/confirmed_at are
stamped. Separately assert confirm() raises on a hash with no draft, that
corrections targeting any function-owned field are rejected, and that a
fresh save_draft() over an already-confirmed profile is refused rather than
silently resetting it back to draft and erasing provenance.
"""

import pytest

from opal import file_profiles

from .conftest import valid_profile

pytestmark = pytest.mark.gate


def test_confirm_sets_confirmed_by_and_confirmed_at(source_file, schema_dir):
    file_profiles.save_draft(source_file, valid_profile(), schema_dir=schema_dir)

    confirmed = file_profiles.confirm(source_file, {}, "lummy", schema_dir=schema_dir)

    assert confirmed["state"] == "confirmed"
    assert confirmed["confirmed_by"] == "lummy"
    assert confirmed["confirmed_at"]


@pytest.mark.parametrize(
    "forbidden_field",
    ["source", "profile_version", "state", "confirmed_by", "confirmed_at"],
)
def test_confirm_rejects_correction_to_function_owned_field(source_file, schema_dir, forbidden_field):
    """source identity, profile_version, state, and confirmation provenance
    are function-owned — a caller must never overwrite them via
    corrections, since that would let an agent fabricate its own
    confirmation provenance."""
    file_profiles.save_draft(source_file, valid_profile(), schema_dir=schema_dir)

    with pytest.raises(ValueError, match=forbidden_field):
        file_profiles.confirm(
            source_file, {forbidden_field: "anything"}, "jeff", schema_dir=schema_dir
        )


def test_confirm_raises_if_no_draft_exists(source_file, schema_dir):
    with pytest.raises(ValueError, match="no draft profile"):
        file_profiles.confirm(source_file, {}, "jeff", schema_dir=schema_dir)


def test_save_draft_refuses_to_overwrite_confirmed_profile(source_file, schema_dir):
    """Once a profile is confirmed, a fresh save_draft() call for the same
    content hash must be refused rather than silently resetting it back to
    draft and erasing confirmed_by/confirmed_at."""
    file_profiles.save_draft(source_file, valid_profile(), schema_dir=schema_dir)
    file_profiles.confirm(source_file, {}, "jeff", schema_dir=schema_dir)

    with pytest.raises(ValueError, match="confirmed"):
        file_profiles.save_draft(source_file, valid_profile(), schema_dir=schema_dir)


def test_effective_read_plan_requires_confirmation_and_current_hash(
    source_file,
    schema_dir,
):
    """The bounded header map is advisory while draft, becomes effective
    after confirmation, and stops applying as soon as the source bytes change."""
    profile = valid_profile()
    profile["read_guidance"]["sheet_header_rows"] = {"measurements": 2}
    file_profiles.save_draft(source_file, profile, schema_dir=schema_dir)
    assert file_profiles.confirmed_tabular_read_plan(
        source_file,
        schema_dir=schema_dir,
    ) is None

    file_profiles.confirm(source_file, {}, "jeff", schema_dir=schema_dir)
    assert file_profiles.confirmed_tabular_read_plan(
        source_file,
        schema_dir=schema_dir,
    ) == {"sheet_header_rows": {"default": 2}}

    with open(source_file, "a", encoding="utf-8") as source:
        source.write("3,4\n")
    assert file_profiles.confirmed_tabular_read_plan(
        source_file,
        schema_dir=schema_dir,
    ) is None
