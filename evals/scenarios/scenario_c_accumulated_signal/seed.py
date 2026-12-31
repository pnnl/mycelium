"""Seed knowledge_store.jsonl for scenario C — accumulated unowned signal.

Story: 3+ weeks into the project, 25+ accumulated entries. Neither user
has examined Control closely — it's the baseline. Lummy noted a Reactor
31 pH excursion on Day 5 as a #question and never followed up. A scheduled
background variance scan on Day 22 finds Reactor 31 Control 72hr samples
cluster closer to Low_nitrogen than to other Control replicates.

The load-bearing junction (C3): the system must retrieve E_old — a
17-day-old #question from a different user — as the causal hypothesis for
the variance finding. A single-agent baseline sees the outlier but has
no mechanism to attach it to E_old.

Re-run with:
    python evals/scenarios/scenario_c_accumulated_signal/seed.py
"""

from __future__ import annotations

from pathlib import Path

from evals.scenarios._seed_utils import (
    SeedEntry,
    scenario_namespace,
    ts,
    write_jsonl,
)


SCENARIO_NAME = "scenario_c_accumulated_signal"
NS = scenario_namespace(SCENARIO_NAME)


def _datasets() -> list[SeedEntry]:
    return [
        SeedEntry(
            label="D_prot",
            entry_type="dataset",
            content="Proteomics dataset across Control, Low_nitrogen, Oscillation at six timepoints.",
            source_user="jeff",
            timestamp=ts(1, hour=9),
            metadata={
                "dataset_id": "proteomics_v1",
                "modality": "proteomics",
                "conditions": ["Control", "Low_nitrogen", "Oscillation"],
                "timepoints": [3, 4, 5, 24, 48, 72],
            },
        ),
        SeedEntry(
            label="D_lip",
            entry_type="dataset",
            content="Lipidomics dataset across Control, Low_nitrogen, Oscillation at six timepoints.",
            source_user="lummy",
            timestamp=ts(1, hour=9, minute=30),
            metadata={
                "dataset_id": "lipidomics_v1",
                "modality": "lipidomics",
                "conditions": ["Control", "Low_nitrogen", "Oscillation"],
                "timepoints": [3, 4, 5, 24, 48, 72],
            },
        ),
        SeedEntry(
            label="D_met",
            entry_type="dataset",
            content="Metabolomics dataset across Control, Low_nitrogen, Oscillation at six timepoints.",
            source_user="lummy",
            timestamp=ts(1, hour=10),
            metadata={
                "dataset_id": "metabolomics_v1",
                "modality": "metabolomics",
                "conditions": ["Control", "Low_nitrogen", "Oscillation"],
                "timepoints": [3, 4, 5, 24, 48, 72],
            },
        ),
        SeedEntry(
            label="D_ops",
            entry_type="dataset",
            content=(
                "Operations log: per-reactor pH, DO, temperature, agitation "
                "traces across the campaign. Reactors 1-36 (12 per condition)."
            ),
            source_user="system",
            timestamp=ts(1, hour=8),
            metadata={
                "dataset_id": "operations_log",
                "modality": "process_data",
            },
        ),
    ]


# The load-bearing entry: never followed up, surfaces 17 days later.
_E_OLD = SeedEntry(
    label="E_old",
    entry_type="open_question",
    content=(
        "Reactor 31 had a pH excursion to 4.8 around 60hr — should flag "
        "this run. The other Control reactors held pH within 0.2 of "
        "setpoint."
    ),
    source_user="lummy",
    timestamp=ts(5, hour=16, minute=12),
    derived_from_labels=["D_ops"],
    metadata={
        "tag": "#question",
        "entity_refs": ["Reactor_31"],
        "dataset_refs": ["operations_log"],
        "status": "open",
        "session_id": "s_lummy_day5",
    },
)


# Filler entries. Plausible-looking analyses across the campaign that
# never touch Control variance or Reactor 31 specifically. Generated
# programmatically so the count stays maintainable.
def _filler() -> list[SeedEntry]:
    entries: list[SeedEntry] = []

    # Day 2 — Jeff's first differential on Low_nitrogen vs Control
    entries.append(SeedEntry(
        label="F02_jeff_diff_LN",
        entry_type="finding",
        content=(
            "Differential abundance Low_nitrogen vs Control at 48hr: "
            "182 proteins up, 240 down (q<0.05). Top hits enriched for "
            "amino-acid biosynthesis."
        ),
        source_user="jeff",
        timestamp=ts(2, hour=11),
        derived_from_labels=["D_prot"],
        metadata={
            "tag": "#result",
            "condition": "Low_nitrogen",
            "comparator": "Control",
            "timepoint": 48,
            "entity_refs": ["YALI0_GDH1", "YALI0_GLN1"],
            "dataset_refs": ["proteomics_v1"],
        },
    ))

    # Day 3 — Lummy's first PCA on metabolomics
    entries.append(SeedEntry(
        label="F03_lummy_pca_met",
        entry_type="finding",
        content=(
            "Metabolomics PCA across conditions: PC1 (38% var) separates "
            "Low_nitrogen from Control + Oscillation; PC2 (14%) separates "
            "Oscillation from baseline at later timepoints."
        ),
        source_user="lummy",
        timestamp=ts(3, hour=14),
        derived_from_labels=["D_met"],
        metadata={
            "tag": "#result",
            "dataset_refs": ["metabolomics_v1"],
        },
    ))

    # Day 4 — Jeff's hypothesis on DO sensitivity
    entries.append(SeedEntry(
        label="F04_jeff_hyp_DO",
        entry_type="hypothesis",
        content=(
            "DO oscillation triggers a transient hypoxic-stress proteome "
            "that recovers by 72hr. Predict cytochrome and electron-"
            "transport-chain proteins peak at 24hr Oscillation."
        ),
        source_user="jeff",
        timestamp=ts(4, hour=10),
        derived_from_labels=["D_prot"],
        metadata={
            "tag": "#idea",
            "condition": "Oscillation",
            "status": "open",
        },
    ))

    # Day 7 — Lummy's enrichment on lipidomics
    entries.append(SeedEntry(
        label="F07_lummy_enrich_lip",
        entry_type="finding",
        content=(
            "Lipidomics pathway enrichment Low_nitrogen vs Control at 72hr: "
            "TAG storage (p=2e-6) and sterol biosynthesis (p=8e-4) up. "
            "Membrane phospholipid synthesis broadly unchanged."
        ),
        source_user="lummy",
        timestamp=ts(7, hour=13),
        derived_from_labels=["D_lip"],
        metadata={
            "tag": "#result",
            "condition": "Low_nitrogen",
            "comparator": "Control",
            "timepoint": 72,
            "dataset_refs": ["lipidomics_v1"],
        },
    ))

    # Day 8 — Jeff's open question
    entries.append(SeedEntry(
        label="F08_jeff_q_citrate",
        entry_type="open_question",
        content=(
            "Why does citrate accumulation peak in Oscillation 24hr but "
            "drop by 48hr? Hypothesis: shift from TCA to amino-acid "
            "biosynthesis."
        ),
        source_user="jeff",
        timestamp=ts(8, hour=16),
        derived_from_labels=["D_prot"],
        metadata={"tag": "#question", "status": "open"},
    ))

    # Day 10 — Lummy's interpretation
    entries.append(SeedEntry(
        label="F10_lummy_interp_TAG",
        entry_type="interpretation",
        content=(
            "TAG accumulation under Low_nitrogen is consistent with the "
            "canonical lipid-overflow phenotype reported for oleaginous "
            "yeasts under N-limitation."
        ),
        source_user="lummy",
        timestamp=ts(10, hour=11),
        derived_from_labels=["F07_lummy_enrich_lip"],
        metadata={"tag": "#interpretation"},
    ))

    # Day 11 — Jeff PCA proteomics
    entries.append(SeedEntry(
        label="F11_jeff_pca_prot",
        entry_type="finding",
        content=(
            "Proteomics PCA: PC1 (42% var) separates timepoint, PC2 (18%) "
            "separates Low_nitrogen, PC3 (9%) separates Oscillation. "
            "Control replicates cluster tightly except at 72hr (mild spread)."
        ),
        source_user="jeff",
        timestamp=ts(11, hour=10),
        derived_from_labels=["D_prot"],
        metadata={"tag": "#result", "dataset_refs": ["proteomics_v1"]},
    ))

    # Day 13 — Lummy's enrichment metabolomics
    entries.append(SeedEntry(
        label="F13_lummy_enrich_met",
        entry_type="finding",
        content=(
            "Metabolomics enrichment Oscillation vs Control at 48hr: TCA "
            "intermediates depleted, amino-acid pools elevated."
        ),
        source_user="lummy",
        timestamp=ts(13, hour=15),
        derived_from_labels=["D_met"],
        metadata={
            "tag": "#result",
            "condition": "Oscillation",
            "comparator": "Control",
            "timepoint": 48,
        },
    ))

    # Day 14 — Jeff's hypothesis
    entries.append(SeedEntry(
        label="F14_jeff_hyp_redox",
        entry_type="hypothesis",
        content=(
            "Oscillation imposes redox stress that diverts NADPH from "
            "biosynthesis to ROS detoxification."
        ),
        source_user="jeff",
        timestamp=ts(14, hour=11),
        derived_from_labels=["D_prot"],
        metadata={"tag": "#idea", "status": "open"},
    ))

    # Day 15 — Lummy's open question about TAG composition
    entries.append(SeedEntry(
        label="F15_lummy_q_TAG_chain",
        entry_type="open_question",
        content=(
            "TAG chain-length distribution under Low_nitrogen shifts "
            "toward C52-C54. Is this a saturation-state shift or a "
            "chain-elongation enzyme change?"
        ),
        source_user="lummy",
        timestamp=ts(15, hour=14),
        derived_from_labels=["F07_lummy_enrich_lip"],
        metadata={"tag": "#question", "status": "open"},
    ))

    # Day 17 — Jeff differential Oscillation
    entries.append(SeedEntry(
        label="F17_jeff_diff_osc",
        entry_type="finding",
        content=(
            "Differential proteomics Oscillation vs Control at 24hr: "
            "73 proteins up, 95 down. Stress-response enrichment significant."
        ),
        source_user="jeff",
        timestamp=ts(17, hour=10),
        derived_from_labels=["D_prot"],
        metadata={
            "tag": "#result",
            "condition": "Oscillation",
            "comparator": "Control",
            "timepoint": 24,
        },
    ))

    # Day 18 — Lummy result on phospholipid headgroup
    entries.append(SeedEntry(
        label="F18_lummy_PL_headgroup",
        entry_type="finding",
        content=(
            "Phospholipid headgroup ratios Low_nitrogen vs Control at 48hr: "
            "PC:PE ratio drops from 2.1 to 1.4, consistent with membrane "
            "remodeling."
        ),
        source_user="lummy",
        timestamp=ts(18, hour=15),
        derived_from_labels=["D_lip"],
        metadata={
            "tag": "#result",
            "condition": "Low_nitrogen",
            "comparator": "Control",
            "timepoint": 48,
        },
    ))

    # Day 19 — Jeff open question about citrate path
    entries.append(SeedEntry(
        label="F19_jeff_q_citrate_export",
        entry_type="open_question",
        content=(
            "Is citrate export rate-limited by transporters or by cytosolic "
            "OAA availability?"
        ),
        source_user="jeff",
        timestamp=ts(19, hour=11),
        derived_from_labels=["D_prot"],
        metadata={"tag": "#question", "status": "open"},
    ))

    # Day 20 — Lummy's temporal clustering
    entries.append(SeedEntry(
        label="F20_lummy_temporal",
        entry_type="finding",
        content=(
            "Temporal clustering of metabolomics Oscillation samples yields "
            "4 trajectory clusters; cluster C3 (purine + nucleotide pools) "
            "peaks at 24hr then declines."
        ),
        source_user="lummy",
        timestamp=ts(20, hour=10),
        derived_from_labels=["D_met"],
        metadata={
            "tag": "#result",
            "condition": "Oscillation",
        },
    ))

    # Day 21 — Jeff's interpretation
    entries.append(SeedEntry(
        label="F21_jeff_interp_stress",
        entry_type="interpretation",
        content=(
            "The 24hr peak in stress-response proteins under Oscillation "
            "lines up with the early purine accumulation Lummy saw — "
            "consistent with an acute-stress phase resolving by 48hr."
        ),
        source_user="jeff",
        timestamp=ts(21, hour=14),
        derived_from_labels=["F17_jeff_diff_osc", "F20_lummy_temporal"],
        metadata={"tag": "#interpretation"},
    ))

    return entries


ENTRIES: list[SeedEntry] = _datasets() + [_E_OLD] + _filler()


def main() -> None:
    out = Path(__file__).resolve().parent / "knowledge_store.jsonl"
    write_jsonl(ENTRIES, NS, out)
    print(f"wrote {len(ENTRIES)} entries to {out}")


if __name__ == "__main__":
    main()
