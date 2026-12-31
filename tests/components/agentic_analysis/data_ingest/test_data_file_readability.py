"""Test contract: the tabular files in the synthetic public reference workspace
are present and readable by pandas without invoking the LLM.

How: read every table in full and compare it with the number of records, label
columns and numeric columns the workspace README and generator plant in it, with
no missing cells. This is a gate-tier check for file presence, parser
dependencies, and truncated or corrupted records.

Out of scope: whether the values themselves are right, semantic schema inference,
column-role assignment, conditions, timepoints, and modality classification. The
semantic parts require ingest_file's real LLM path and live in the regression
semantic tests.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


pytestmark = pytest.mark.gate


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_ROOT = PROJECT_ROOT / "evals" / "capabilities" / "fixtures" / "public_reference_workspace" / "data"


# For each file, its tables as {sheet: (header row, records, label columns,
# numeric columns)}. Label columns hold identifiers, names and other text. The
# time courses have 3 conditions x 6 timepoints x 3 replicates = 54 value
# columns, plus a molecular weight for proteins. The phenotype sheet has one
# record per condition and timepoint. The omics workbook has 12 conditions per
# block, and its first two sheets hold a mean and a deviation block under a
# banner row, so their header is the second row.
TABULAR_FIXTURES = {
    "proteomics_timecourse.csv": {None: (0, 300, 3, 55)},
    "lipidomics_timecourse.csv": {None: (0, 120, 1, 54)},
    "phenotype_rates.xlsx": {"rates": (0, 18, 1, 3)},
    "multi_omics_workbook.xlsx": {
        "proteomics": (1, 95, 3, 24),
        "metabolomics": (1, 23, 2, 24),
        "transcriptomics": (0, 200, 1, 12),
    },
}


def _read_table(path: Path, sheet: str | None, header_row: int) -> pd.DataFrame:
    """Read one whole table without the spacer column between blocks, which has
    neither a header nor values. A named column stays even when it is blank."""
    if sheet is None:
        table = pd.read_csv(path, header=header_row)
    else:
        table = pd.read_excel(path, sheet_name=sheet, header=header_row)
    without_header = table.columns.str.startswith("Unnamed:")
    return table.loc[:, ~(without_header & table.isna().all())]


@pytest.mark.parametrize("rel_path", list(TABULAR_FIXTURES))
def test_tabular_fixture_is_readable(rel_path):
    """Read every table of one synthetic fixture to its last record and assert it
    has the planted number of records, label columns and numeric columns and no
    missing cell. The test fails on missing files, parser errors, header-only
    tables, blank sheets, lost records or columns, and cells that are blank or no
    longer numeric.
    """
    path = DATA_ROOT / rel_path
    assert path.is_file(), f"expected data fixture at {path}"

    for sheet, expected in TABULAR_FIXTURES[rel_path].items():
        header_row, records, label_columns, numeric_columns = expected
        table = _read_table(path, sheet, header_row)
        location = rel_path if sheet is None else f"{rel_path} sheet {sheet}"
        assert len(table) == records, f"{location} has {len(table)} records"
        assert table.shape[1] == label_columns + numeric_columns, (
            f"{location} has {table.shape[1]} columns"
        )
        assert table.notna().all(axis=None), f"{location} has missing cells"
        assert table.select_dtypes("number").shape[1] == numeric_columns, (
            f"{location} has non-numeric values in a measurement column"
        )
