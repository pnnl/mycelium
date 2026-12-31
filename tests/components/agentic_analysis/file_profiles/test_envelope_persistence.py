"""Test contract: opal.agentic_analysis.file_profiles.save_draft/confirm persist arbitrary
agent-authored JSON in observed_structure/semantic_details without this
module interpreting or restricting its shape, while still enforcing the
structural envelope contract (which top-level fields must exist and what
type or value a constrained field must have).

How: build profiles with unusual, domain-agnostic nested JSON payloads,
save and confirm them, and assert the payload round-trips unchanged.
Separately, assert that omitting a required field or supplying an invalid
value for a constrained field raises ValueError instead of being silently
accepted, defaulted, or coerced. The optional deterministic spreadsheet plan
is deliberately narrow: sheet names map only to bounded one-based rows.
"""

import pytest

from opal.agentic_analysis import file_profiles

from .conftest import valid_profile

pytestmark = pytest.mark.gate


def test_save_draft_round_trips_arbitrary_observed_structure(source_file, schema_dir):
    """observed_structure is agent-interpreted JSON; save_draft must persist
    it verbatim, including nested structures unrelated to any known domain,
    and both the returned dict and a fresh get() must contain those exact
    contents."""
    arbitrary = {
        "sheets": [{"name": "flux_results", "nested": {"units": "mmol/gDW/h", "rows": [1, 2, 3]}}],
        "unusual_domain_key": "catalysis_simulation_artifact",
    }
    saved = file_profiles.save_draft(
        source_file, valid_profile(observed_structure=arbitrary), schema_dir=schema_dir
    )
    assert saved["observed_structure"] == arbitrary

    reloaded = file_profiles.get(source_file, schema_dir=schema_dir)
    assert reloaded["observed_structure"] == arbitrary


def test_confirm_round_trips_arbitrary_semantic_details(source_file, schema_dir):
    """confirm() corrections to semantic_details must also survive
    untouched, in both the returned dict and a fresh get(), proving the
    merge path doesn't interpret or trim JSON either."""
    file_profiles.save_draft(source_file, valid_profile(), schema_dir=schema_dir)
    arbitrary_details = {"custom_domain": {"assay": "SRM", "instrument": "unlisted-vendor-format"}}

    confirmed = file_profiles.confirm(
        source_file, {"semantic_details": arbitrary_details}, "jeff", schema_dir=schema_dir
    )
    assert confirmed["semantic_details"] == arbitrary_details

    reloaded = file_profiles.get(source_file, schema_dir=schema_dir)
    assert reloaded["semantic_details"] == arbitrary_details


def test_save_draft_rejects_missing_required_envelope_field(source_file, schema_dir):
    """A profile missing a required top-level field (here: read_guidance)
    must be rejected outright rather than saved with a silently-defaulted
    value, since a missing reading strategy is exactly the kind of gap the
    lifecycle exists to surface, not paper over."""
    incomplete = valid_profile()
    del incomplete["read_guidance"]

    with pytest.raises(ValueError, match="read_guidance"):
        file_profiles.save_draft(source_file, incomplete, schema_dir=schema_dir)


def test_save_draft_rejects_invalid_read_guidance_method(source_file, schema_dir):
    """read_guidance.method is a constrained enum (structured_tool /
    generated_python / team_tool) because it's what a downstream reader
    relies on to know HOW to open the file; an unrecognized value must be
    rejected rather than persisted."""
    invalid = valid_profile(read_guidance={
        "method": "telepathy", "requirements": [], "instructions": "",
    })

    with pytest.raises(ValueError, match="method"):
        file_profiles.save_draft(source_file, invalid, schema_dir=schema_dir)


@pytest.mark.parametrize("invalid_row", [0, -1, True, 1.5, "2", 1001])
def test_save_draft_rejects_invalid_physical_header_row(
    source_file,
    schema_dir,
    invalid_row,
):
    """A deterministic sheet header must be a one-based integer from 1 to
    1000; invalid or unbounded offsets are rejected before persistence."""
    profile = valid_profile()
    profile["read_guidance"]["sheet_header_rows"] = {"measurements": invalid_row}

    with pytest.raises(ValueError, match="sheet_header_rows|physical rows"):
        file_profiles.save_draft(source_file, profile, schema_dir=schema_dir)
