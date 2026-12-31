# Public reference workspace

A small synthetic workspace for gate tests. Every value comes from
`generate.py` with a fixed seed. Nothing here is taken from a real study, so the
fixture can ship with a public repository.

## Data

| File | What it is | Planted structure tests rely on |
|---|---|---|
| `data/proteomics_timecourse.csv` | 300 proteins, log2 abundances, 3 conditions x 6 timepoints x 3 replicates (`Run_<rep>_<condition>_<timepoint>`), plus `goName` and a molecular-weight annotation | The first 40 proteins rise about 2 log2 in `Pulsed` versus `Control` and all carry the `stress response; protein folding` GO terms |
| `data/lipidomics_timecourse.csv` | 120 lipids, same design (`LIP_<condition>_<timepoint>hr_<rep>`) | The first 30 lipids fall about 1.5 log2 in `Treated` versus `Control` |
| `data/phenotype_rates.xlsx` | One ordinary sheet of growth rates and titers | None |
| `data/multi_omics_workbook.xlsx` | `proteomics` (95 rows) and `metabolomics` (23 rows) with a banner row above the header and a mean block, blank spacer, and deviation block of the same 12 condition columns; `transcriptomics` (200 genes) with an ordinary header | Exactly 5 proteins are `pathway_c`, and `other pathway_c` is a separate label. Protein `sym042` (`GENE0042`) has no transcript row |
| `data/pathway_graph.json` | Flat pathway graph with IDs shaped like KEGG IDs, in a range no real KEGG entry uses | Hub `C90001` (degree 6) in an 8-node component; a detached start component from `C90021`; an island pair; one isolated node. 15 nodes, 11 edges, 4 components |

## Distros

| Workspace | Specialist packs | Used for |
|---|---|---|
| `reference_modeling` | tabular analysis, genome-scale modeling. Generated from its `workspace_definition.yaml` | Pack isolation, and regeneration matching the reviewed definition |
| `reference_pathways` | tabular analysis, pathway graph, BioCyc | Pack isolation, and project-shape checks (two objectives, three user profiles with distinct goals) |
| `reference_biocyc` | tabular analysis, BioCyc | Pack isolation |
| `reference_all_providers` | every pack except the external ATHENA bundle | Pack isolation |
| `reference_retired` | tabular analysis, with a `RETIRED` marker | Retired workspaces stay closed |

## Changing it

Edit `generate.py`, run it, and update the tests whose assertions depend on the
planted structure above:

```bash
venv/bin/python evals/capabilities/fixtures/public_reference_workspace/generate.py
```

The CSV and JSON files regenerate byte for byte. The xlsx files regenerate with
the same values, but their bytes change, because openpyxl writes the current
time into the archive.
