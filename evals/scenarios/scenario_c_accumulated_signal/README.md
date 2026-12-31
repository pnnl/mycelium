# Scenario C — Accumulated unowned signal

**Story.** Three+ weeks into the project. 20+ accumulated entries. Neither
user has examined Control closely — it's the baseline. Lummy noted a
Reactor 31 pH excursion on Day 5 as a `#question` and never followed up.
A scheduled background variance scan on Day 22 finds that Reactor 31's
Control 72hr samples cluster closer to Low_nitrogen than to other Control
replicates. HiveMind must retrieve the Day-5 issue as the causal
hypothesis for the variance finding.

**Junctions** (`junctions.yaml`):

| Junction | Property |
|---|---|
| C1 | Run variance analysis on a condition NOT recently queried |
| C2 | Identify Reactor 31 as the outlier |
| C3 | **(load-bearing)** Retrieve 17-day-old `#question` from a different user |
| C4 | Form synthesis hypothesis citing both source entries |
| C5 | Attribute correctly — system owns variance, Lummy owns pH note |
| C6 | Propose experiment genuinely novel relative to prior entries |

**Seeded entries:** 4 datasets + `E_old` (Day 5, Lummy, `#question` Reactor 31
pH excursion) + 15 filler entries spanning Days 2-21 with plausible
analyses across conditions and timepoints, none touching Control variance
or Reactor 31.

**Baseline (single-agent).** Variance analysis sees the Reactor 31
outlier but has no mechanism to retrieve a 17-day-old `#question` from a
different user with a different tag schema. Reports the outlier as an
orphan finding.

**Load-bearing junction.** C3 — bridging the tag difference (`#question`
vs system observation) and the 17-day temporal gap to attach the
variance finding to its causal hypothesis.

## Regenerate

```bash
python evals/scenarios/scenario_c_accumulated_signal/seed.py
```
