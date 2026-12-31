"""Test contract: data_sensemaker canonicalizes sample metadata that can be
read directly from known Yarrowia and Putida sample-column naming patterns.

How: pass representative column names to the post-LLM metadata parser and
assert the canonical condition, timepoint, and replicate fields it returns.
These tests protect deterministic cleanup after the LLM chooses feature and
annotation roles.

Out of scope: deciding which columns are sample values. That remains part
of ingest_file's LLM-backed schema inference contract.
"""

import pytest

from opal.agentic_analysis.data_sensemaker import _metadata_from_column_name


pytestmark = pytest.mark.gate


@pytest.mark.parametrize(
    ("column_name", "expected"),
    [
        (
            "Biostat2L_32_Low_24",
            {"condition": "Low_nitrogen", "timepoint": "24", "replicate": "32"},
        ),
        (
            "PPI_Ylip_Ctrl_3hr_07",
            {"condition": "Control", "timepoint": "3", "replicate": "07"},
        ),
        (
            "PPI_Ylip_Osc_48hr_16",
            {"condition": "Oscillation", "timepoint": "48", "replicate": "16"},
        ),
        (
            "OPAL_02_Gluconate_12_h_B_85",
            {"condition": "Gluconate", "timepoint": "12", "replicate": "B"},
        ),
        (
            "Mean_KT 3 x Sage LPs_Glucose_24 hr",
            {"condition": "KT 3 x Sage LPs_Glucose", "timepoint": "24"},
        ),
    ],
)
def test_column_name_metadata_parser_returns_canonical_fields(column_name, expected):
    """Parse one representative Yarrowia or Putida sample column name and
    assert the result uses OPAL's canonical condition labels plus numeric
    timepoint strings. The test fails if an alias such as Ctrl, Low, or Osc
    leaks through instead of the project vocabulary.
    """
    assert _metadata_from_column_name(column_name) == expected
