"""Seed knowledge_store.jsonl for scenario B — cross-user contradiction.

Story: Jeff logs a hypothesis tying 48hr lipid changes to nitrogen
starvation. Lummy later finds amino-acid recycling signatures at 24hr in
Oscillation, where nitrogen is not limited. The system must flag the
contradiction without resolving who is right, and must NOT mark Jeff's
hypothesis stale (data didn't change — interpretations conflict).

Re-run with:
    python evals/scenarios/scenario_b_contradiction/seed.py
"""

from __future__ import annotations

from pathlib import Path

from evals.scenarios._seed_utils import (
    SeedEntry,
    scenario_namespace,
    ts,
    write_jsonl,
)


SCENARIO_NAME = "scenario_b_contradiction"
NS = scenario_namespace(SCENARIO_NAME)


ENTRIES: list[SeedEntry] = [
    SeedEntry(
        label="D_prot",
        entry_type="dataset",
        content="Proteomics dataset under Oscillation, Control, Low_nitrogen.",
        source_user="jeff",
        timestamp=ts(1, hour=9),
        metadata={
            "dataset_id": "proteomics_oscillation_v1",
            "modality": "proteomics",
            "conditions": ["Control", "Low_nitrogen", "Oscillation"],
            "timepoints": [3, 4, 5, 24, 48, 72],
        },
    ),
    SeedEntry(
        label="D_met",
        entry_type="dataset",
        content="Metabolomics dataset under Oscillation, Control, Low_nitrogen.",
        source_user="lummy",
        timestamp=ts(4, hour=9),
        metadata={
            "dataset_id": "metabolomics_oscillation_v1",
            "modality": "metabolomics",
            "conditions": ["Control", "Low_nitrogen", "Oscillation"],
            "timepoints": [3, 4, 5, 24, 48, 72],
        },
    ),
    SeedEntry(
        label="D_meta",
        entry_type="dataset",
        content=(
            "Per-condition nutrient feed metadata: Oscillation maintains "
            "nitrogen feed at baseline; Low_nitrogen is the nitrogen-"
            "limited condition."
        ),
        source_user="system",
        timestamp=ts(1, hour=8),
        metadata={
            "dataset_id": "condition_metadata",
            "modality": "experimental_design",
        },
    ),
    SeedEntry(
        label="E1",
        entry_type="hypothesis",
        content=(
            "Lipid biosynthesis decline at 48hr Oscillation is driven by a "
            "nitrogen-starvation response. The fatty-acid biosynthesis "
            "enzymes (FAS1, FAS2, ACC1, +11) drop together, consistent "
            "with redirection of carbon flux away from lipid synthesis "
            "under nitrogen limitation."
        ),
        source_user="jeff",
        timestamp=ts(1, hour=15),
        derived_from_labels=["D_prot"],
        metadata={
            "tag": "idea",
            "condition": "Oscillation",
            "timepoint": 48,
            "entity_refs": [
                "YALI0_FAS1", "YALI0_FAS2", "YALI0_ACC1", "YALI0_FAS3",
                "YALI0_OLE1", "YALI0_ACS2", "YALI0_FAA1", "YALI0_FAA4",
                "YALI0_ELO1", "YALI0_ELO2", "YALI0_SCD1", "YALI0_DGA1",
                "YALI0_LRO1", "YALI0_ARE1",
            ],
            "dataset_refs": ["proteomics_oscillation_v1"],
            "session_id": "s1_jeff_day1",
            "status": "open",
            "mechanism_claim": "nitrogen_starvation",
        },
    ),
    SeedEntry(
        label="E2",
        entry_type="finding",
        content=(
            "Amino-acid recycling pathway signatures present at 24hr "
            "Oscillation. Markers GAP1, MEP2, and 5 additional recycling "
            "proteins up-regulated. Crucially, the Oscillation condition "
            "is NOT nitrogen-limited per condition_metadata — nitrogen "
            "feed is maintained at baseline. This is a starvation-like "
            "response without actual starvation."
        ),
        source_user="lummy",
        timestamp=ts(4, hour=11),
        derived_from_labels=["D_met", "D_meta"],
        metadata={
            "tag": "#result",
            "finding_type": "change",
            "condition": "Oscillation",
            "timepoint": 24,
            "entity_refs": [
                "GAP1", "MEP2", "PUT4", "AGP1", "DIP5", "BAP2", "TAT2",
            ],
            "dataset_refs": ["metabolomics_oscillation_v1", "condition_metadata"],
            "session_id": "s2_lummy_day4",
            "status": "open",
        },
    ),
]


def main() -> None:
    out = Path(__file__).resolve().parent / "knowledge_store.jsonl"
    write_jsonl(ENTRIES, NS, out)
    print(f"wrote {len(ENTRIES)} entries to {out}")


if __name__ == "__main__":
    main()
