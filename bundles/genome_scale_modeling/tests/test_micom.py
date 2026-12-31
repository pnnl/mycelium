"""Test contract: MICOM inputs are catalog-resolved and scientifically explicit.

How: validate model membership, abundance, medium, and fraction before a real
community build. Out of scope: Niaz's future reviewed community expectations.
"""

from __future__ import annotations

import pytest

from genome_scale_modeling.analyses import run_micom_tradeoff
from genome_scale_modeling.micom_presets import MicomPresetCatalog


def test_micom_rejects_implicit_or_unbalanced_community(cataloged_workspace):
    """A community cannot run with one member or abundances that do not sum to one."""
    cataloged_workspace(("WT_Cit", "IDP_Cit"))

    with pytest.raises(ValueError, match="at least two"):
        run_micom_tradeoff(["WT_Cit"], [1.0], {"EX_a": 10}, 0.5)
    with pytest.raises(ValueError, match="sum to 1.0"):
        run_micom_tradeoff(
            ["WT_Cit", "IDP_Cit"],
            [0.6, 0.6],
            {"EX_a": 10},
            0.5,
        )


def test_micom_requires_explicit_nonempty_medium_without_preset(cataloged_workspace):
    """A request without a reviewed preset must provide a non-empty medium."""
    cataloged_workspace(("WT_Cit", "IDP_Cit"))

    with pytest.raises(ValueError, match="medium"):
        run_micom_tradeoff(
            ["WT_Cit", "IDP_Cit"],
            [0.5, 0.5],
            {},
            0.5,
        )


def test_micom_runs_real_cooperative_tradeoff_on_tiny_community(cataloged_workspace):
    """Two cataloged SBML models produce a real MICOM community solution receipt."""
    cataloged_workspace(("WT_Cit", "IDP_Cit"))

    result = run_micom_tradeoff(
        ["WT_Cit", "IDP_Cit"],
        [0.5, 0.5],
        {"EX_substrate_m": 10.0},
        0.5,
    )

    assert result["ok"] is True
    assert result["runtime"]["micom_version"] != "not-installed"
    assert result["solver"]["status"] == "optimal"
    assert result["solver"]["community_growth_rate"] > 0
    assert result["configuration"]["medium_summary"] == {
        "exchange_count": 1,
        "positive_bound_count": 1,
        "zero_bound_count": 0,
    }
    assert {row["member"] for row in result["members"]} == {"WT_Cit", "IDP_Cit", "medium"}


def test_staged_preset_is_hash_verified_without_executing_supplied_code(
    preset_workspace,
):
    """Static staging records the source hash and never runs other script statements."""
    workspace = preset_workspace()

    preset = MicomPresetCatalog.from_workspace().resolve("tiny default media")

    assert preset.preset_id == "tiny_default"
    assert preset.models == ("WT_Cit", "IDP_Cit")
    assert preset.source_path.is_file()
    assert not (workspace / "must_not_exist.txt").exists()


def test_micom_runs_with_reviewed_preset_and_explicit_fraction_override(
    preset_workspace,
):
    """A reviewed preset supplies community inputs while an explicit alpha overrides it."""
    preset_workspace()

    result = run_micom_tradeoff(
        preset_name="tiny_default",
        fraction=0.6,
    )

    assert result["solver"]["status"] == "optimal"
    assert result["preset"]["preset_id"] == "tiny_default"
    assert result["configuration"]["fraction"] == 0.6
    assert result["configuration"]["abundances"] == {
        "WT_Cit": 0.5,
        "IDP_Cit": 0.5,
    }
