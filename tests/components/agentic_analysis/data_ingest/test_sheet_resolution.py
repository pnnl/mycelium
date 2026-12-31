"""Test contract: when an analysis tool is called against a multi-sheet
xlsx, _resolve_sheet picks the one sheet that satisfies the caller's
constraints (sheet name, conditions, timepoints_required, require_samples),
or raises SheetResolutionError with enough context for the agent to either
correct itself or ask the user. Also covers that `purpose` written by the
sensemaker is surfaced through the analyze_schema / get_schema projections
so the agent can pick by intent rather than bare name matching.

How: build in-memory schema fixtures shaped like the real OPAL_Pp64 file
(three near-duplicate "Comp *" sheets with identical conditions, one
"Normalized Data" sheet with distinct conditions, one metadata-only sheet).
Call _resolve_sheet with realistic calling patterns and assert on either
the returned sheet or the error's reason and candidate_details.

Out of scope: the LLM-driven sheet-purpose inference itself (this file
only checks that the purpose field, once present, surfaces through the
projections).
"""

import pytest

pytestmark = pytest.mark.gate

from opal.agentic_analysis.task_executor import _resolve_sheet, SheetResolutionError
from opal.tool_executors import _project_sheet_summary, _project_sheet_detail


# ── Fixtures matching the real OPAL_Pp64 shape ──

STRAIN_CONDITIONS = [
    "KT 2440_Glucose", "KT 2440_Gluconate",
    "KT 3 x Sage LPs_Glucose", "KT 3 x Sage LPs_Gluconate",
]


def _comp_sheet(name, n_samples, purpose=""):
    """Build one of the three near-duplicate proteomics aggregation sheets
    from the OPAL_Pp64 fixture. All three share the same four-condition
    list and two-timepoint list — only the sample count and the sheet name
    (and `purpose`) differ, which is what makes condition-based
    auto-resolution ambiguous across them.
    """
    return {
        "sheet":      name,
        "purpose":    purpose,
        "status":     "ok",
        "data_type":  "proteomics",
        "conditions": list(STRAIN_CONDITIONS),
        "timepoints": ["12 hr", "24 hr"],
        "n_samples":  n_samples,
        "feature_index_name": "protein_id",
    }


def _normalized_sheet(purpose=""):
    return {
        "sheet":      "Normalized Data",
        "purpose":    purpose,
        "status":     "ok",
        "data_type":  "proteomics",
        "conditions": ["Gluconate", "Glucose"],
        "timepoints": ["12h", "24h"],
        "n_samples":  62,
        "feature_index_name": "protein_id",
    }


def _metadata_sheet():
    return {"sheet": "Sheet1", "purpose": "", "status": "no_recognizable_samples"}


@pytest.fixture
def opal_pp64_schema():
    """Five-sheet schema mirroring the real OPAL_Pp64 proteomics xlsx:
    three near-duplicate Comp sheets, one Normalized Data sheet with
    distinct (Glucose / Gluconate) conditions, and one metadata-only sheet.
    """
    return {
        "file": "example_results_protein_adjusted_pvalues.xlsx",
        "sheets": [
            _comp_sheet("Comp Strain", 104),
            _comp_sheet("Comp Time",   72),
            _comp_sheet("Comp Carbon", 56),
            _normalized_sheet(),
            _metadata_sheet(),
        ],
    }


# What an error should tell the agent about each Comp sheet, in name order.
COMP_SHEET_DESCRIPTIONS = [
    ("Comp Carbon", sorted(STRAIN_CONDITIONS), ["12 hr", "24 hr"]),
    ("Comp Strain", sorted(STRAIN_CONDITIONS), ["12 hr", "24 hr"]),
    ("Comp Time", sorted(STRAIN_CONDITIONS), ["12 hr", "24 hr"]),
]


def _described_candidates(error):
    """Name, conditions and timepoints of every candidate the error details, in name order."""
    return sorted(
        (detail["sheet"], sorted(detail["conditions"]), sorted(detail["timepoints"]))
        for detail in error.candidate_details
    )


# ── Calling patterns from real differential-abundance and clustering flows ──

def test_strain_conditions_without_sheet_are_ambiguous(opal_pp64_schema):
    """Call _resolve_sheet with strain conditions but no sheet= argument.
    All three Comp sheets contain those conditions, so the resolver must
    raise SheetResolutionError naming all three as candidates and including
    each candidate's full conditions and timepoints — that is what gives the
    agent enough to either pick a sheet by name or ask the user.
    """
    with pytest.raises(SheetResolutionError) as exc:
        _resolve_sheet(
            opal_pp64_schema,
            conditions=("KT 2440_Glucose", "KT 3 x Sage LPs_Glucose"),
        )
    assert sorted(exc.value.candidates) == ["Comp Carbon", "Comp Strain", "Comp Time"]
    assert _described_candidates(exc.value) == COMP_SHEET_DESCRIPTIONS


def test_named_sheet_with_matching_conditions_resolves(opal_pp64_schema):
    """Call _resolve_sheet with both sheet="Comp Strain" and strain conditions
    that are present in Comp Strain. The resolver returns that exact sheet,
    proving the happy path for the disambiguation in the previous test.
    """
    sheet = _resolve_sheet(
        opal_pp64_schema,
        sheet="Comp Strain",
        conditions=("KT 2440_Glucose", "KT 3 x Sage LPs_Glucose"),
    )
    assert sheet["sheet"] == "Comp Strain"
    assert sheet["n_samples"] == 104


def test_unique_conditions_auto_resolve_without_sheet(opal_pp64_schema):
    """Call _resolve_sheet with bare Glucose / Gluconate conditions and no
    sheet= argument. Those conditions exist only in Normalized Data, so the
    constraint alone disambiguates and the resolver picks Normalized Data
    without needing the agent to name it.
    """
    sheet = _resolve_sheet(opal_pp64_schema, conditions=("Glucose", "Gluconate"))
    assert sheet["sheet"] == "Normalized Data"


def test_named_sheet_with_conditions_and_timepoints_required_resolves(opal_pp64_schema):
    """Temporal-clustering-style call: sheet="Normalized Data", a single
    condition that exists there, and timepoints_required=True (which filters
    out sheets with empty timepoints). Either constraint alone would resolve
    Normalized Data; this test confirms that combining them still resolves
    it rather than over-constraining and raising.
    """
    sheet = _resolve_sheet(
        opal_pp64_schema,
        sheet="Normalized Data",
        conditions=("Glucose",),
        timepoints_required=True,
    )
    assert sheet["sheet"] == "Normalized Data"


# ── Validate that a named sheet actually satisfies its constraints ──

def test_named_sheet_missing_requested_conditions_fails_fast(opal_pp64_schema):
    """Call _resolve_sheet with sheet="Normalized Data" but pass KT 2440
    strain conditions, which do not exist in Normalized Data. The resolver
    must raise SheetResolutionError before any analysis tool gets the wrong
    sheet, and the error must include the conditions the sheet does have so
    the agent can self-correct.
    """
    with pytest.raises(SheetResolutionError) as exc:
        _resolve_sheet(
            opal_pp64_schema,
            sheet="Normalized Data",
            conditions=("KT 2440_Glucose", "KT 2440_Gluconate"),
        )
    assert "Normalized Data" in exc.value.reason
    assert "does not contain" in exc.value.reason
    assert exc.value.candidate_details[0]["conditions"] == ["Gluconate", "Glucose"]


def test_named_sheet_missing_one_of_two_conditions_names_only_the_missing(opal_pp64_schema):
    """Pass sheet="Normalized Data" with one condition that is present
    (Glucose) and one that is not (KT 2440_Gluconate). The error's reason
    must name only the missing condition, not the whole pair, so the agent
    sees exactly which name is wrong. The full message also repeats the
    request, so only the reason can show this.
    """
    with pytest.raises(SheetResolutionError) as exc:
        _resolve_sheet(
            opal_pp64_schema,
            sheet="Normalized Data",
            conditions=("Glucose", "KT 2440_Gluconate"),
        )
    assert "KT 2440_Gluconate" in exc.value.reason
    assert "Glucose" not in exc.value.reason


def test_named_sheet_with_no_timepoints_fails_when_timepoints_required():
    """Build a one-sheet schema where the sheet has conditions but an empty
    timepoints list. Call _resolve_sheet with timepoints_required=True and
    confirm the resolver raises rather than handing temporal_clustering a
    sheet it cannot process.
    """
    schema = {
        "file": "fixture.xlsx",
        "sheets": [
            {"sheet": "Snapshot", "status": "ok", "purpose": "",
             "conditions": ["A", "B"], "timepoints": []},
        ],
    }
    with pytest.raises(SheetResolutionError) as exc:
        _resolve_sheet(schema, sheet="Snapshot", timepoints_required=True)
    assert "no timepoints" in exc.value.reason


def test_named_sheet_with_satisfied_constraints_returns_cleanly(opal_pp64_schema):
    """Positive control for the validation tests above: when the sheet name,
    the conditions, and timepoints_required are all consistent with what the
    sheet actually carries, the resolver returns the sheet without raising.
    """
    sheet = _resolve_sheet(
        opal_pp64_schema,
        sheet="Comp Strain",
        conditions=("KT 2440_Glucose",),
        timepoints_required=True,
    )
    assert sheet["sheet"] == "Comp Strain"


# ── Other resolver branches ──

def test_unknown_sheet_name_lists_existing_candidates(opal_pp64_schema):
    """Call _resolve_sheet with a typo'd sheet name ("Comp Strrain"). The
    resolver must raise, naming the unknown sheet in the reason and listing
    all four sheets that actually contain samples — the metadata-only
    Sheet1 must not appear in candidates because require_samples defaults
    to True.
    """
    with pytest.raises(SheetResolutionError) as exc:
        _resolve_sheet(opal_pp64_schema, sheet="Comp Strrain")
    assert "No usable sheet named 'Comp Strrain'" in exc.value.reason
    assert sorted(exc.value.candidates) == [
        "Comp Carbon", "Comp Strain", "Comp Time", "Normalized Data",
    ]


def test_require_samples_false_makes_annotation_only_sheets_resolvable(opal_pp64_schema):
    """Enrichment-style analyses call _resolve_sheet with
    require_samples=False because they read annotation columns only. When
    the agent names the annotation-only Sheet1 explicitly under that flag,
    the resolver must return it instead of rejecting it as sample-less.
    """
    sheet = _resolve_sheet(opal_pp64_schema, sheet="Sheet1", require_samples=False)
    assert sheet["sheet"] == "Sheet1"


def test_conditions_matching_nothing_raise_with_full_candidate_list(opal_pp64_schema):
    """Call _resolve_sheet with a condition no sheet contains. The error
    must list every sample-bearing sheet, and describe each one's conditions
    and timepoints in candidate_details, so the agent can see the full menu
    and either correct a typo or pick a different condition.
    """
    with pytest.raises(SheetResolutionError) as exc:
        _resolve_sheet(opal_pp64_schema, conditions=("Nonexistent",))
    assert "No sheet matches" in exc.value.reason
    assert sorted(exc.value.candidates) == [
        "Comp Carbon", "Comp Strain", "Comp Time", "Normalized Data",
    ]
    assert _described_candidates(exc.value) == COMP_SHEET_DESCRIPTIONS + [
        ("Normalized Data", ["Gluconate", "Glucose"], ["12h", "24h"]),
    ]


# ── `purpose` surfacing through schema projections ──

def test_purpose_field_surfaces_through_analyze_schema_projection():
    """Build a Comp sheet whose `purpose` field is set, run it through
    _project_sheet_summary (the projection analyze_schema uses), and assert
    the whole purpose appears in the projection, including the closing
    advice that separates this sheet from its near-duplicates. Without this,
    the agent's name-by-intent picking has no semantic backing.
    """
    purpose = (
        "Per-strain aggregation; samples grouped along the strain axis with carbon "
        "source and timepoint held mixed. Use it to contrast strains, not to "
        "compare carbon sources or follow a time course."
    )
    out = _project_sheet_summary(_comp_sheet("Comp Strain", 104, purpose=purpose))
    assert out["purpose"] == purpose


def test_purpose_field_surfaces_through_get_schema_projection():
    """Same surfacing requirement, but through _project_sheet_detail (the
    projection get_schema uses). Build a Normalized Data sheet with a
    purpose set and assert the detail projection carries it verbatim.
    """
    sheet = _normalized_sheet(purpose="Canonical normalized expression matrix.")
    out = _project_sheet_detail(sheet)
    assert out["purpose"] == "Canonical normalized expression matrix."


def test_projections_return_empty_purpose_when_field_is_absent():
    """Build a sheet dict with no `purpose` key — the shape produced by any
    schema written before sheet-purpose inference existed. Both projections
    must return an empty string for `purpose` rather than raising KeyError,
    so legacy schemas continue to work.
    """
    legacy_sheet = {
        "sheet": "old", "status": "ok",
        "conditions": ["A"], "timepoints": [],
    }
    assert _project_sheet_summary(legacy_sheet)["purpose"] == ""
    assert _project_sheet_detail(legacy_sheet)["purpose"] == ""
