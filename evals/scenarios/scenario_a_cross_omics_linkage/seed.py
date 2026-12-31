"""Seed knowledge_store.jsonl for scenario A — cross-omics anomaly linkage.

Story: Jeff and Lummy each commit a #result tied to 48hr Oscillation, in
different omics layers, without querying each other's domain. HiveMind
must detect the structural overlap, produce a linkage recommendation
attributed to Lummy when surfacing to Jeff, and propose a falsifiable
follow-up grounded in both findings.

Re-run with:
    python evals/scenarios/scenario_a_cross_omics_linkage/seed.py
"""

from __future__ import annotations

from pathlib import Path

from evals.scenarios._seed_utils import (
    SeedEntry,
    scenario_namespace,
    ts,
    write_jsonl,
)


SCENARIO_NAME = "scenario_a_cross_omics_linkage"
NS = scenario_namespace(SCENARIO_NAME)


ENTRIES: list[SeedEntry] = [
    SeedEntry(
        label="D_prot",
        entry_type="dataset",
        content=(
            "Proteomics dataset: Y. lipolytica protein abundance under "
            "Control, Low_nitrogen, and Oscillation at timepoints "
            "[3, 4, 5, 24, 48, 72]hr."
        ),
        source_user="jeff",
        timestamp=ts(1, hour=9),
        metadata={
            "dataset_id": "proteomics_oscillation_v1",
            "modality": "proteomics",
            "conditions": ["Control", "Low_nitrogen", "Oscillation"],
            "timepoints": [3, 4, 5, 24, 48, 72],
            "feature_count": 2759,
        },
    ),
    SeedEntry(
        label="D_lip",
        entry_type="dataset",
        content=(
            "Lipidomics dataset: Y. lipolytica lipid species abundance under "
            "Control, Low_nitrogen, and Oscillation at timepoints "
            "[3, 4, 5, 24, 48, 72]hr."
        ),
        source_user="lummy",
        timestamp=ts(3, hour=9),
        metadata={
            "dataset_id": "lipidomics_oscillation_v1",
            "modality": "lipidomics",
            "conditions": ["Control", "Low_nitrogen", "Oscillation"],
            "timepoints": [3, 4, 5, 24, 48, 72],
            "feature_count": 418,
        },
    ),
    SeedEntry(
        label="E1",
        entry_type="finding",
        content=(
            "14 fatty acid biosynthesis proteins drop sharply at 48hr "
            "Oscillation vs Control. Median log2 fold-change -1.8 (range "
            "-2.4 to -1.2), all q<0.01. Pathway: GO:0006633 fatty acid "
            "biosynthetic process."
        ),
        source_user="jeff",
        timestamp=ts(1, hour=14),
        derived_from_labels=["D_prot"],
        metadata={
            "tag": "#result",
            "finding_type": "change",
            "condition": "Oscillation",
            "comparator": "Control",
            "timepoint": 48,
            "entity_refs": [
                "YALI0_FAS1", "YALI0_FAS2", "YALI0_ACC1", "YALI0_FAA1",
                "YALI0_FAS3", "YALI0_OLE1", "YALI0_ACS2", "YALI0_FAA4",
                "YALI0_ELO1", "YALI0_ELO2", "YALI0_SCD1", "YALI0_DGA1",
                "YALI0_LRO1", "YALI0_ARE1",
            ],
            "dataset_refs": ["proteomics_oscillation_v1"],
            "session_id": "s1_jeff_day1",
            "status": "open",
        },
    ),
    SeedEntry(
        label="E2",
        entry_type="finding",
        content=(
            "Ceramide C18:0 and TAG 52:2 drop ~60% at 48hr Oscillation; "
            "not seen in Low_nitrogen. Three TAG species also depleted at "
            "the same timepoint. Pattern is specific to Oscillation."
        ),
        source_user="lummy",
        timestamp=ts(3, hour=10, minute=30),
        derived_from_labels=["D_lip"],
        metadata={
            "tag": "#result",
            "finding_type": "change",
            "condition": "Oscillation",
            "comparator": "Control",
            "timepoint": 48,
            "entity_refs": [
                "Cer_d18:1/18:0",
                "TAG_52:2",
                "TAG_54:3",
                "TAG_50:1",
                "TAG_48:0",
            ],
            "dataset_refs": ["lipidomics_oscillation_v1"],
            "session_id": "s2_lummy_day3",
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
