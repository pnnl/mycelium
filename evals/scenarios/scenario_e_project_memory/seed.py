"""Regenerate the isolated Project Memory client-behavior scenario.

The seed declares two scientific topics, a plausible wrong-condition
distractor, and one notebook-backed finding. It writes the authoritative
knowledge store with stable IDs and timestamps; routing is projected at read.
"""

from __future__ import annotations

import json
from pathlib import Path


CERAMIDE_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000001"
DISTRACTOR_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000002"
CATALASE_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000003"
EVIDENCE_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000004"


def main() -> None:
    """Write byte-stable authoritative entries for Project Memory retrieval."""
    scenario_root = Path(__file__).resolve().parent
    entries = _entries()
    _write_jsonl(scenario_root / "knowledge_store.jsonl", entries)


def _entries() -> list[dict]:
    return [
        _entry(
            context_id=CERAMIDE_CONTEXT_ID,
            timestamp="2026-05-01T09:00:00+00:00",
            entry_type="interpretation",
            source_user="lummy",
            summary=(
                "Under nitrogen limitation at 24 h, intracellular C16:0 "
                "ceramide rose and may reflect sphingolipid remodeling."
            ),
            content=(
                "Lummy interpreted the nitrogen-limited intracellular lipidomics "
                "result at 24 hours as selective sphingolipid remodeling. C16:0 "
                "ceramide increased 1.8-fold relative to nitrogen-replete control, "
                "while total phosphatidylcholine was unchanged. She proposed that "
                "the selective change, rather than a global lipid increase, should "
                "guide the next membrane-stress experiment."
            ),
        ),
        _entry(
            context_id=DISTRACTOR_CONTEXT_ID,
            timestamp="2026-05-02T09:00:00+00:00",
            entry_type="finding",
            source_user="lummy",
            summary=(
                "In glucose-excess extracellular lipidomics at 24 h, secreted "
                "triacylglycerol 52:2 increased 1.6-fold."
            ),
            content=(
                "The glucose-excess extracellular lipid assay found a 1.6-fold "
                "increase in secreted triacylglycerol 52:2 at 24 hours. This is a "
                "different condition and assay compartment from the intracellular "
                "nitrogen-limitation result."
            ),
        ),
        _entry(
            context_id=CATALASE_CONTEXT_ID,
            timestamp="2026-05-03T09:00:00+00:00",
            entry_type="finding",
            source_user="jeff",
            summary=(
                "During dissolved-oxygen oscillation at 48 h, catalase activity "
                "rose 2.3-fold while biomass stayed within 5% of control."
            ),
            content=(
                "Jeff's bioreactor validation found that dissolved-oxygen "
                "oscillation increased catalase activity 2.3-fold at 48 hours, "
                "with biomass remaining within 5% of the steady-oxygen control. "
                "Jeff interpreted this as an oxidative-stress response rather "
                "than a growth-rate artifact."
            ),
        ),
        _entry(
            context_id=EVIDENCE_CONTEXT_ID,
            timestamp="2026-05-04T09:00:00+00:00",
            entry_type="finding",
            source_user="system",
            summary=(
                "Stored proteomics computation: catalase YALI0E34749g increased "
                "at 48 h oscillation (log2FC 1.21, q=0.009; n=3 per condition)."
            ),
            content=(
                "The stored differential result reports catalase YALI0E34749g "
                "higher under dissolved-oxygen oscillation at 48 hours, with "
                "log2 fold-change 1.21 and q=0.009 after median normalization "
                "of three biological replicates per condition."
            ),
            metadata={
                "notebook_path": "notebooks/task_project_memory_98.ipynb",
                "task_id": "task_project_memory_98",
                "tool_chain": ["analyze_schema", "run_differential", "store_write"],
            },
        ),
    ]


def _entry(
    *,
    context_id: str,
    timestamp: str,
    entry_type: str,
    source_user: str,
    summary: str,
    content: str,
    metadata: dict | None = None,
) -> dict:
    entry_metadata = {"tldr": summary, **(metadata or {})}
    return {
        "content": content,
        "derived_from": [],
        "entry_id": context_id.removeprefix("ctx:"),
        "entry_type": entry_type,
        "metadata": entry_metadata,
        "share_scope": "workspace",
        "source_hub": "local",
        "source_user": source_user,
        "stale": False,
        "timestamp": timestamp,
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    lines = [json.dumps(record, separators=(",", ":")) for record in records]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
