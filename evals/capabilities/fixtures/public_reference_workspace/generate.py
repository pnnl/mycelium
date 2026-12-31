"""Generate the synthetic public reference workspace used by gate tests.

Every value is produced here from a fixed random seed, so the fixture contains
no project data and regenerates the same values. Tests read the committed output;
this script exists so the files can be inspected, changed, and rebuilt.
Run with: venv/bin/python evals/capabilities/fixtures/public_reference_workspace/generate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

FIXTURE_ROOT = Path(__file__).resolve().parent
DATA_DIR = FIXTURE_ROOT / "data"
DISTROS_DIR = FIXTURE_ROOT / "distros"
REPO_ROOT = FIXTURE_ROOT.parents[3]

CONDITIONS = ("Control", "Treated", "Pulsed")
TIMEPOINTS = ("1", "2", "4", "8", "24", "48")
REPLICATES = ("1", "2", "3")

PROTEOMICS_FEATURES = 300
PROTEOMICS_RESPONDERS = 40
LIPIDOMICS_FEATURES = 120
LIPIDOMICS_RESPONDERS = 30

WORKBOOK_CONDITIONS = tuple(
    f"{substrate}_{strain}"
    for substrate in ("A", "B", "C")
    for strain in ("wt", "m1", "m2", "m3")
)
WORKBOOK_PROTEINS = 95
WORKBOOK_METABOLITES = 23
WORKBOOK_TRANSCRIPTS = 200
WORKBOOK_PATHWAY_C_GENES = 5
WORKBOOK_UNTRANSCRIBED_GENE = "GENE0042"


def main() -> None:
    rng = np.random.default_rng(20261027)
    DATA_DIR.mkdir(exist_ok=True)
    _write_proteomics(rng)
    _write_lipidomics(rng)
    _write_phenotype_workbook(rng)
    _write_multi_omics_workbook(rng)
    _write_pathway_graph()
    _write_distros()


def _write_proteomics(rng: np.random.Generator) -> None:
    """Log2 abundances where the first responders rise in Pulsed versus Control."""
    rows = []
    for index in range(PROTEOMICS_FEATURES):
        responder = index < PROTEOMICS_RESPONDERS
        rows.append({
            "id": f"PROT{index + 1:04d}",
            "Protein": f"synthetic protein {index + 1}",
            "goName": "stress response; protein folding" if responder
            else ["carbon metabolism", "transport", "translation"][index % 3],
            "Molecular weight (Da)": int(rng.integers(15_000, 120_000)),
        })
    frame = pd.DataFrame(rows)
    for condition in CONDITIONS:
        for timepoint in TIMEPOINTS:
            for replicate in REPLICATES:
                values = rng.normal(20.0, 0.6, PROTEOMICS_FEATURES)
                if condition == "Pulsed":
                    values[:PROTEOMICS_RESPONDERS] += 2.0
                column = f"Run_{replicate}_{condition}_{timepoint}"
                frame[column] = values.round(4)
    frame.to_csv(DATA_DIR / "proteomics_timecourse.csv", index=False)


def _write_lipidomics(rng: np.random.Generator) -> None:
    """Log2 lipid intensities where the first responders fall in Treated versus Control."""
    frame = pd.DataFrame({
        "Metabolite name": [f"Lipid {index + 1:03d}" for index in range(LIPIDOMICS_FEATURES)],
    })
    for condition in CONDITIONS:
        for timepoint in TIMEPOINTS:
            for replicate in REPLICATES:
                values = rng.normal(16.0, 0.5, LIPIDOMICS_FEATURES)
                if condition == "Treated":
                    values[:LIPIDOMICS_RESPONDERS] -= 1.5
                column = f"LIP_{condition}_{timepoint}hr_{replicate}"
                frame[column] = values.round(4)
    frame.to_csv(DATA_DIR / "lipidomics_timecourse.csv", index=False)


def _write_phenotype_workbook(rng: np.random.Generator) -> None:
    """One ordinary sheet with a header on row 1."""
    rows = [
        {
            "condition": condition,
            "timepoint_h": int(timepoint),
            "growth_rate_per_h": round(float(rng.uniform(0.05, 0.4)), 4),
            "product_titer_g_per_l": round(float(rng.uniform(0.1, 5.0)), 4),
        }
        for condition in CONDITIONS
        for timepoint in TIMEPOINTS
    ]
    pd.DataFrame(rows).to_excel(DATA_DIR / "phenotype_rates.xlsx", index=False, sheet_name="rates")


def _write_multi_omics_workbook(rng: np.random.Generator) -> None:
    """Three sheets: two with a banner row above the header and repeated mean and
    deviation blocks, and one ordinary sheet whose gene list omits one protein."""
    workbook = openpyxl.Workbook()
    proteomics = workbook.active
    proteomics.title = "proteomics"
    _write_block_sheet(
        proteomics,
        identifiers=["gene", "symbol", "pathway"],
        rows=[_workbook_protein(index) for index in range(WORKBOOK_PROTEINS)],
        rng=rng,
        mean_label="AVERAGE (fmol/ug)",
    )
    metabolomics = workbook.create_sheet("metabolomics")
    _write_block_sheet(
        metabolomics,
        identifiers=["symbol", "name"],
        rows=[[f"met{index + 1:02d}", f"metabolite {index + 1}"] for index in range(WORKBOOK_METABOLITES)],
        rng=rng,
        mean_label="AVERAGE (ng/mg DW)",
    )
    transcriptomics = workbook.create_sheet("transcriptomics")
    transcriptomics.append(["Gene_ID", *WORKBOOK_CONDITIONS])
    transcribed = [
        f"GENE{index + 1:04d}"
        for index in range(WORKBOOK_TRANSCRIPTS + 1)
        if f"GENE{index + 1:04d}" != WORKBOOK_UNTRANSCRIBED_GENE
    ][:WORKBOOK_TRANSCRIPTS]
    for gene in transcribed:
        transcriptomics.append([gene, *[round(float(value), 3) for value in rng.uniform(0, 200, 12)]])
    workbook.save(DATA_DIR / "multi_omics_workbook.xlsx")


def _workbook_protein(index: int) -> list[str]:
    pathways = ["pathway_a", "pathway_b", "other pathway_c", "pathway_d"]
    pathway = "pathway_c" if index < WORKBOOK_PATHWAY_C_GENES else pathways[index % len(pathways)]
    gene = f"GENE{index + 1:04d}"
    if gene == WORKBOOK_UNTRANSCRIBED_GENE:
        pathway = "pathway_a"
    return [gene, f"sym{index + 1:03d}", pathway]


def _write_block_sheet(sheet, *, identifiers, rows, rng, mean_label) -> None:
    width = len(WORKBOOK_CONDITIONS)
    banner = [None] * len(identifiers) + [mean_label] + [None] * (width - 1) + [None, "STDEV"] + [None] * (width - 1)
    header = [*identifiers, *WORKBOOK_CONDITIONS, None, *WORKBOOK_CONDITIONS]
    sheet.append(banner)
    sheet.append(header)
    for row in rows:
        means = [round(float(value), 3) for value in rng.uniform(10, 1000, width)]
        deviations = [round(value * 0.1, 3) for value in means]
        sheet.append([*row, *means, None, *deviations])


def _write_pathway_graph() -> None:
    """A small flat graph with a hub component, a detached start component, an
    island pair, and one isolated node. IDs use the C/R plus five digits shape
    that graders recognise, in a range no real KEGG entry uses."""
    main_nodes = ["C90001", "C90002", "C90003", *[f"C9001{index}" for index in range(1, 6)]]
    detached_nodes = ["C90021", "C90022", "C90023", "C90024"]
    island_nodes = ["C90031", "C90032"]
    nodes = [{"id": node} for node in [*main_nodes, *detached_nodes, *island_nodes, "C90041"]]
    nodes[0]["label"] = "synthetic hub compound"
    edges = [
        _edge("R90012", "C90001", "C90002"),
        _edge("R90023", "C90003", "C90002"),
        *[_edge(f"R9010{index}", "C90001", f"C9001{index}") for index in range(1, 6)],
        _edge("R90022", "C90021", "C90022"),
        _edge("R90025", "C90021", "C90023"),
        _edge("R90024", "C90022", "C90024"),
        _edge("R90031", "C90031", "C90032"),
    ]
    (DATA_DIR / "pathway_graph.json").write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=1) + "\n")


def _edge(reaction: str, source: str, target: str) -> dict[str, str]:
    return {"source": source, "target": target, "label": f"{reaction} - {source} <=> {target}"}


def _write_distros() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from workspace_setup.prepare_workspace import load_definition, render_project_yaml

    for workspace_id, packs in {
        "reference_pathways": ["tabular_analysis", "pathway_graph", "biocyc"],
        "reference_biocyc": ["tabular_analysis", "biocyc"],
        "reference_all_providers": ["tabular_analysis", "pathway_graph", "biocyc", "genome_scale_modeling"],
    }.items():
        _write_project_yaml(workspace_id, packs)
    _write_project_yaml("reference_retired", ["tabular_analysis"])
    (DISTROS_DIR / "reference_retired" / "RETIRED").write_text("Retired synthetic workspace.\n")

    modeling = DISTROS_DIR / "reference_modeling"
    modeling.mkdir(parents=True, exist_ok=True)
    definition_path = modeling / "workspace_definition.yaml"
    definition_path.write_text(_MODELING_DEFINITION)
    (modeling / "project.yaml").write_text(render_project_yaml(load_definition(definition_path)))


def _write_project_yaml(workspace_id: str, packs: list[str]) -> None:
    directory = DISTROS_DIR / workspace_id
    directory.mkdir(parents=True, exist_ok=True)
    pack_list = ", ".join(packs)
    (directory / "project.yaml").write_text(_PROJECT_TEMPLATE.format(
        workspace_id=workspace_id,
        packs=pack_list,
    ))


_PROJECT_TEMPLATE = """\
project:
  name: "Synthetic reference workspace {workspace_id}"
  workspace_id: {workspace_id}
  hub_id: local
  description: Synthetic workspace used by gate tests.
  objectives:
    - id: explain-response
      priority: high
      outcome: "Explain which measured features respond to the treatment."
    - id: separate-mechanisms
      priority: medium
      outcome: "Separate direct responses from downstream effects."

capabilities:
  specialist: [{packs}]

pollinate:
  enabled: false

users:
  analyst:
    role: "computational analyst"
    expertise: "statistics and multi-omics integration"
    datasets: [proteomics]
    current_goals:
      - "Quantify the treatment response"
  experimentalist:
    role: "bench experimentalist"
    expertise: "cell culture and assay design"
    datasets: [proteomics]
    current_goals:
      - "Choose the next validation experiment"
  modeler:
    role: "metabolic modeler"
    expertise: "constraint-based modeling"
    datasets: []
    current_goals:
      - "Frame responses in pathway terms"

datasets:
  proteomics:
    file: proteomics_timecourse.csv
    type: proteomics
    description: Synthetic log2 protein abundances across three conditions and six timepoints.
"""

_MODELING_DEFINITION = """\
definition_version: 1
workspace:
  id: reference_modeling
  name: "Synthetic modeling workspace"
  organism: "Synthetic organism"
  objective: >
    Exercise workspace generation for a workspace that selects only the
    genome-scale modeling specialist.
  objectives:
    - id: model-response
      priority: high
      outcome: "Explain the treatment response with solver-backed modeling."
  pollinate:
    enabled: false
  specialist_capabilities: [tabular_analysis, genome_scale_modeling]
users:
  analyst:
    role: "computational analyst"
    expertise: "statistics"
    datasets: [proteomics]
    current_goals: []
conditions: [Control, Treated, Pulsed]
timepoints: ["1", "2", "4", "8", "24", "48"]
datasets:
  proteomics:
    file: "proteomics_timecourse.csv"
    description: Synthetic log2 protein abundances.
inputs: []
tools: []
probes: []
"""


if __name__ == "__main__":
    main()
