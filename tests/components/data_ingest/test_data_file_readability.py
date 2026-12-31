"""Test contract: the tabular files in the synthetic public reference workspace
are present and readable by pandas without invoking the LLM.

How: open each CSV or spreadsheet fixture, assert the file has at least one
column, and assert spreadsheets expose at least one non-empty sheet. This is
a gate-tier smoke test for file presence, parser dependencies, and obvious
corruption only.

Out of scope: semantic schema inference, column-role assignment, conditions,
timepoints, and modality classification. Those require ingest_file's real
LLM path and live in the regression semantic tests.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


pytestmark = pytest.mark.gate


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "evals" / "capabilities" / "fixtures" / "public_reference_workspace" / "data"


TABULAR_FIXTURES = [
    "proteomics_timecourse.csv",
    "lipidomics_timecourse.csv",
    "phenotype_rates.xlsx",
    "multi_omics_workbook.xlsx",
]


def _read_csv_header(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, nrows=5)


def _read_non_empty_excel_sheets(path: Path) -> list[str]:
    workbook = pd.ExcelFile(path)
    non_empty_sheets = []
    for sheet_name in workbook.sheet_names:
        preview = pd.read_excel(path, sheet_name=sheet_name, nrows=5)
        if preview.shape[0] > 0 and preview.shape[1] > 0:
            non_empty_sheets.append(sheet_name)
    return non_empty_sheets


@pytest.mark.parametrize("rel_path", TABULAR_FIXTURES)
def test_tabular_fixture_is_readable(rel_path):
    """Open one synthetic tabular fixture with pandas and assert it is structurally
    readable: CSV files must expose columns, and spreadsheets must have at
    least one non-empty sheet. The test fails on missing files, parser errors,
    empty files, or corrupted workbooks.
    """
    path = DATA_ROOT / rel_path
    assert path.is_file(), f"expected data fixture at {path}"

    if path.suffix.lower() == ".csv":
        preview = _read_csv_header(path)
        assert preview.shape[1] > 0, f"{rel_path} has no columns"
        return

    non_empty_sheets = _read_non_empty_excel_sheets(path)
    assert non_empty_sheets, f"{rel_path} has no non-empty sheets"
