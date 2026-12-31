"""Build tiny cataloged SBML workspaces for isolated provider tests.

The fixtures create real COBRApy models with parallel pathways so FBA, pFBA,
and FVA can be checked without network access or private research data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cobra import Metabolite, Model, Reaction
from cobra.io import write_sbml_model

from genome_scale_modeling.catalog import sha256_file
from genome_scale_modeling.stage_micom_preset import stage_micom_preset


@pytest.fixture
def cataloged_workspace(tmp_path, monkeypatch):
    """Return a factory that writes one or more tiny models into a valid catalog."""

    def build(model_ids=("WT_Cit",)):
        model_root = tmp_path / "genome_scale_metabolic_models"
        model_root.mkdir(exist_ok=True)
        records = []
        for model_id in model_ids:
            model = _tiny_model(model_id)
            path = model_root / f"{model_id}.xml"
            write_sbml_model(model, path)
            records.append(
                {
                    "model_id": model_id,
                    "file": path.name,
                    "aliases": _aliases(model_id),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
        catalog = {"schema_version": 1, "models": records}
        (model_root / "model_catalog.json").write_text(json.dumps(catalog))
        monkeypatch.setenv("OPAL_WORKSPACE_DATA_DIR", str(tmp_path))
        return tmp_path

    return build


@pytest.fixture
def preset_workspace(cataloged_workspace, tmp_path):
    """Return a factory that statically stages a tiny reviewed MICOM script."""

    def build():
        workspace = cataloged_workspace(("WT_Cit", "IDP_Cit"))
        script = tmp_path / "MICOM_script.py"
        script.write_text(
            """
import pandas as pd
from pathlib import Path

Path('must_not_exist.txt').write_text('supplied code was executed')
taxonomy = pd.DataFrame({
    "id": ["WT_Cit", "IDP_Cit"],
    "file": ["WT_Cit.xml", "IDP_Cit.xml"],
    "abundance": [0.5, 0.5],
})
medium = {"EX_substrate_m": 10.0}
""".strip()
            + "\n"
        )
        stage_micom_preset(
            script,
            workspace,
            "tiny_default",
            ["tiny default media"],
            0.5,
        )
        return workspace

    return build


def _tiny_model(model_id: str) -> Model:
    model = Model(model_id)
    external_substrate = Metabolite(
        "substrate_e",
        compartment="e",
        formula="C6H12O6",
    )
    substrate = Metabolite("substrate_c", compartment="c")
    precursor = Metabolite("precursor_c", compartment="c")
    unavailable = Metabolite("unavailable_c", compartment="c")

    exchange = Reaction("EX_substrate_e")
    exchange.name = "substrate exchange"
    exchange.bounds = (-10, 1000)
    exchange.add_metabolites({external_substrate: -1})

    transport = Reaction("TRANSPORT")
    transport.name = "bounded substrate transport"
    transport.bounds = (0, 1000)
    transport.add_metabolites({external_substrate: -1, substrate: 1})

    primary = Reaction("PRIMARY")
    primary.name = "6-phosphogluconate dehydrogenase"
    primary.annotation = {"bigg.reaction": "GND"}
    primary.bounds = (0, 1000)
    primary.add_metabolites({substrate: -1, precursor: 1})

    alternative = Reaction("ALTERNATIVE")
    alternative.name = "parallel optimal pathway"
    alternative.bounds = (0, 1000)
    alternative.add_metabolites({substrate: -1, precursor: 1})

    biomass = Reaction("BIOMASS")
    biomass.name = "biomass production"
    biomass.bounds = (0, 1000)
    biomass.add_metabolites({precursor: -1})

    blocked = Reaction("BLOCKED")
    blocked.name = "blocked reaction"
    blocked.bounds = (0, 1000)
    blocked.add_metabolites({unavailable: -1})

    model.add_reactions(
        [exchange, transport, primary, alternative, biomass, blocked]
    )
    model.objective = biomass
    return model


def _aliases(model_id: str) -> list[str]:
    if model_id == "WT_Cit":
        return ["Cit_WT", "WT citrate", "wild type citrate"]
    return [model_id.replace("_", " ")]
