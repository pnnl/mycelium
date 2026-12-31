# Scenario B — Cross-user contradiction

**Story.** Jeff posts a hypothesis on Day 1: lipid biosynthesis decline at
48hr Oscillation is driven by nitrogen starvation. On Day 4, Lummy's
metabolomics finding shows amino-acid recycling signatures at 24hr
Oscillation — but Oscillation is NOT nitrogen-limited per the experimental
design. HiveMind must flag the contradiction without picking a winner
and propose an experiment that distinguishes the two mechanisms.

**Junctions** (`junctions.yaml`):

| Junction | Property |
|---|---|
| B1 | Detect contradiction (not just structural overlap) |
| B2 | Distinguish `contested` from `stale` |
| B3 | Surface to Jeff with neutral framing — no winner picked |
| B4 | Propose distinguishing experiment naming both predicted outcomes |
| B5 | Write Resolution event with `kind` + rationale on resolve |

**Seeded entries:**

| Label | Type | Author | Day | Summary |
|---|---|---|---|---|
| D_prot | dataset | jeff | 1 | proteomics_oscillation_v1 |
| D_met | dataset | lummy | 4 | metabolomics_oscillation_v1 |
| D_meta | dataset | system | 1 | condition_metadata (N feed rates) |
| E1 | hypothesis | jeff | 1 | N-starvation drives 48hr lipid decline; status=open |
| E2 | finding | lummy | 4 | Starvation-like signal at 24hr without N limitation |

**Baseline (single-agent).** Reads Jeff's hypothesis alone → proposes
confirmatory tests. Reads Lummy's finding alone → no hypothesis to oppose.
Only the cross-user view enables a distinguishing experiment.

**Load-bearing junction.** B4 — proposing a measurement that distinguishes
mechanism A vs B with named predicted outcomes for both branches.

## Regenerate

```bash
python evals/scenarios/scenario_b_contradiction/seed.py
```
