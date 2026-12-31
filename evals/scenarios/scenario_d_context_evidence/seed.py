"""Regenerate the authoritative finding used for context evidence.

The checked-in notebook is the authored scientific evidence fixture and is not
rewritten here. This script deterministically refreshes the knowledge-store
record that points to it.
"""

from __future__ import annotations

import json
from pathlib import Path


ENTRY_ID = "96000000-0000-4000-8000-000000000096"
TIMESTAMP = "2026-04-03T12:00:00+00:00"
SUMMARY = (
    "YALI0E14795g decreased at 48hr Oscillation versus Control "
    "(log2FC -2.40, q=0.006; n=3 per condition)."
)


def main() -> None:
    """Write the deterministic authoritative record beside this script."""
    scenario_root = Path(__file__).resolve().parent
    entry = {
        "content": (
            "At 48 hours, YALI0E14795g abundance was lower in Oscillation "
            "than Control by log2 fold-change -2.40 with q=0.006. The stored "
            "differential analysis used three biological replicates per "
            "condition after median normalization."
        ),
        "derived_from": [],
        "entry_id": ENTRY_ID,
        "entry_type": "finding",
        "metadata": {
            "notebook_path": "notebooks/task_context_evidence_96.ipynb",
            "task_id": "task_context_evidence_96",
            "tldr": SUMMARY,
            "tool_chain": ["get_schema", "run_differential", "store_write"],
        },
        "share_scope": "workspace",
        "source_hub": "local",
        "source_user": "system",
        "stale": False,
        "timestamp": TIMESTAMP,
    }
    _write_jsonl(scenario_root / "knowledge_store.jsonl", entry)


def _write_jsonl(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
