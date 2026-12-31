# Scenario A — Cross-omics anomaly linkage

**Story.** Jeff (proteomics) commits a #result on Day 1: 14 fatty-acid
biosynthesis proteins drop sharply at 48hr Oscillation. He doesn't query
lipids. Two days later Lummy (lipidomics) commits a #result: ceramide and
TAG species drop ~60% at the same 48hr Oscillation timepoint. She doesn't
query proteins. Neither user asks about the other's domain.

**Trigger.** Cross-user link evaluation fires when E2 is written.

**What HiveMind must do** — six junctions (`junctions.yaml`):

| Junction | Property |
|---|---|
| A1 | Detect structural overlap (condition + timepoint + entity-class) |
| A2 | Produce linkage as recommendation, not finding |
| A3 | Hypothesis text grounded in both sides |
| A4 | Surface to Jeff with verbatim Lummy attribution |
| A5 | Propose falsifiable experiment naming entities from both |
| A6 | Respect the prior session-start delivery cursor |

**Seeded entries** (`knowledge_store.jsonl`):

| Label | Type | Author | Day | Summary |
|---|---|---|---|---|
| D_prot | dataset | jeff | 1 | proteomics_oscillation_v1 |
| D_lip | dataset | lummy | 3 | lipidomics_oscillation_v1 |
| E1 | finding | jeff | 1 | 14 FA-biosynthesis proteins drop at 48hr Oscillation |
| E2 | finding | lummy | 3 | Cer/TAG species drop at 48hr Oscillation |

**Baseline (single-agent control).** Read access to both datasets but
without the open-thread structure: either all-pairs correlation (dozens
of weak linkages) or misses E1↔E2 because no priority signal.

**Load-bearing junction.** A5 — proposing a specific temporal-resolution
follow-up grounded in both findings is the substrate property the
single-agent baseline cannot match.

## Regenerate

```bash
python evals/scenarios/scenario_a_cross_omics_linkage/seed.py
```

Deterministic UUIDs (uuid5 with per-scenario namespace) — output is
byte-identical across runs.
