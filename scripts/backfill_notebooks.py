#!/usr/bin/env python3
"""
Retroactively build .ipynb notebooks for finding entries that were written
before the chat-tier surface (commit b387779) added automatic notebook
generation, OR for entries that ran through scripts/investigate.py while
it was still bypassing BackgroundInvestigator.investigate().

Strategy: for each workspace under {data_root}/, list findings ordered by
timestamp. For each finding that lacks `metadata.notebook_path`, slice
the workspace's `tool_executions.jsonl` to the time window
(predecessor_finding_time, this_finding_time], build a notebook from
those tool calls, mint a task_id, and stamp the finding with
task_id + notebook_path + tool_chain.

This handles workspaces with multiple investigations correctly — each
finding gets the tool calls that occurred between it and the prior
finding (or epoch, if it's the first). Workspaces with no
tool_executions.jsonl are skipped.

Idempotent: skips findings that already have a notebook_path.

Usage:
    python scripts/backfill_notebooks.py
    python scripts/backfill_notebooks.py --workspace cli/p4a
    python scripts/backfill_notebooks.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.agentic_analysis.background_investigator import (         # noqa: E402
    TaskScope,
    _build_notebook,
    _extract_tool_calls_from_log,
    _mint_task_id,
)
from opal.knowledge.knowledge_store import KnowledgeStore    # noqa: E402


DEFAULT_DATA_ROOT = REPO_ROOT / "store"


def _scope_from_finding_entry(entry, fallback_user: str) -> TaskScope:
    """Reconstruct a minimal TaskScope from a stored finding entry.

    The original TaskScope isn't preserved on the finding (it lives on the
    upstream background_task entry, if there was one). For backfill we
    reconstruct a bare scope: description = first line of content, consumer
    = source_user, others = defaults. This gives the notebook's first cell
    enough context without inventing data.
    """
    md = entry.metadata or {}
    desc = md.get("description") or entry.content.split("\n", 1)[0] or "(reconstructed)"
    return TaskScope(
        description=desc,
        consumer=md.get("consumer") or entry.source_user or fallback_user,
        benefit=md.get("benefit") or "(backfilled — original benefit not preserved)",
        required_data=[],
        estimated_cost=md.get("estimated_cost") or "unknown",
        source="backfill",
    )


def _read_log_with_timestamps(log_path: Path) -> list[dict]:
    """Read tool_executions.jsonl, keeping each entry's timestamp.

    Returns list of {name, arguments, result, timestamp}. The timestamp
    is preserved so we can slice by per-finding window.
    """
    out = []
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out.append({
            "name":      rec["tool_name"],
            "arguments": rec.get("arguments", {}) or {},
            "result":    rec.get("result", ""),
            "timestamp": rec.get("timestamp", ""),
        })
    return out


def _slice_tool_calls(
    tool_calls: list[dict],
    after_ts: str | None,
    upto_ts: str,
) -> list[dict]:
    """Return tool calls with timestamp in (after_ts, upto_ts].

    `after_ts=None` means "from epoch" — everything up to and including upto_ts.
    Strips the timestamp field from the returned dicts (notebook builder
    doesn't need it).
    """
    out = []
    for tc in tool_calls:
        ts = tc.get("timestamp", "")
        if not ts:
            continue
        if after_ts is not None and ts <= after_ts:
            continue
        if ts > upto_ts:
            continue
        out.append({"name": tc["name"], "arguments": tc["arguments"], "result": tc["result"]})
    return out


def _backfill_one(ws_root: Path, dry_run: bool, regenerate: bool = False) -> list[dict]:
    """Backfill notebooks for one workspace. Returns one report per finding
    that needed work (or one summary report if nothing to do).

    `regenerate=True` re-renders notebooks for findings that already have a
    notebook_path, reusing the existing task_id (no orphan files). Use this
    after a renderer change.
    """
    store_path = ws_root / "knowledge_store.jsonl"
    log_path   = ws_root / "tool_executions.jsonl"
    nb_dir     = ws_root / "notebooks"
    ws_label   = str(ws_root.relative_to(DEFAULT_DATA_ROOT.parent))

    if not store_path.exists():
        return [{"workspace": ws_label, "status": "skipped", "reason": "no knowledge_store.jsonl"}]
    if not log_path.exists():
        return [{"workspace": ws_label, "status": "skipped", "reason": "no tool_executions.jsonl"}]

    store = KnowledgeStore(str(store_path))
    # All findings ordered by timestamp; we need the predecessors for slicing
    # even if they already have notebook_paths.
    all_findings = sorted(
        (e for e in store.read_entries(entry_type="finding") if not e.stale),
        key=lambda e: e.timestamp,
    )
    if not all_findings:
        return [{"workspace": ws_label, "status": "skipped", "reason": "no findings"}]

    log_calls = _read_log_with_timestamps(log_path)
    if not log_calls:
        return [{"workspace": ws_label, "status": "skipped", "reason": "tool_executions.jsonl is empty"}]

    reports = []
    prev_ts: str | None = None
    for finding in all_findings:
        meta = finding.metadata or {}
        existing_nb = meta.get("notebook_path")
        existing_task_id = meta.get("task_id")

        if existing_nb and not regenerate:
            # Already has a notebook; advance the window cursor and move on.
            prev_ts = finding.timestamp
            continue

        window = _slice_tool_calls(log_calls, after_ts=prev_ts, upto_ts=finding.timestamp)
        if not window:
            reports.append({
                "workspace": ws_label,
                "entry_id":  finding.entry_id,
                "status":    "skipped",
                "reason":    f"no tool calls in window ({prev_ts}, {finding.timestamp}]",
            })
            prev_ts = finding.timestamp
            continue

        # On regenerate, reuse the existing task_id so the file path stays
        # stable and we don't leave an orphan .ipynb behind.
        task_id  = existing_task_id if (regenerate and existing_task_id) else _mint_task_id()
        scope    = _scope_from_finding_entry(finding, fallback_user="system")
        notebook = _build_notebook(task_id, scope, window, finding.entry_id)
        nb_rel   = existing_nb if (regenerate and existing_nb) else f"notebooks/{task_id}.ipynb"
        action   = "regenerated" if (regenerate and existing_nb) else "backfilled"
        report = {
            "workspace": ws_label,
            "entry_id":  finding.entry_id,
            "task_id":   task_id,
            "notebook":  nb_rel,
            "n_cells":   len(window),
        }

        if dry_run:
            report["status"] = "dry-run-ok"
            report["reason"] = f"would {action[:-2]} ({len(window)} cells)"
            reports.append(report)
            prev_ts = finding.timestamp
            continue

        nb_dir.mkdir(parents=True, exist_ok=True)
        (ws_root / nb_rel).write_text(json.dumps(notebook, indent=1))
        store.update_entry_metadata(finding.entry_id, "task_id", task_id)
        store.update_entry_metadata(finding.entry_id, "notebook_path", nb_rel)
        store.update_entry_metadata(
            finding.entry_id, "tool_chain",
            notebook["metadata"]["opal"]["tool_chain"],
        )

        report["status"] = action
        report["reason"] = f"{action} ({len(window)} cells)"
        reports.append(report)
        prev_ts = finding.timestamp

    if not reports:
        reports.append({"workspace": ws_label, "status": "skipped", "reason": "no findings missing notebook_path"})
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backfill .ipynb notebooks for findings that lack metadata.notebook_path.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--workspace", default=None,
        help="Single workspace to backfill (e.g. 'cli/p4a'). Default: scan all under data_root.",
    )
    parser.add_argument(
        "--data-root", default=str(DEFAULT_DATA_ROOT),
        help=f"Workspace root. Default: {DEFAULT_DATA_ROOT}.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be written without modifying anything.",
    )
    parser.add_argument(
        "--regenerate", action="store_true",
        help=(
            "Re-render notebooks even for findings that already have a "
            "notebook_path. Reuses the existing task_id so file paths stay "
            "stable. Use after a renderer change."
        ),
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if args.workspace:
        targets = [data_root / args.workspace]
    else:
        # Find every directory that contains a knowledge_store.jsonl.
        targets = sorted({
            p.parent for p in data_root.glob("**/knowledge_store.jsonl")
        })

    if not targets:
        print(f"No workspaces found under {data_root}.")
        return 1

    print(f"Scanning {len(targets)} workspace(s) under {data_root}{' (dry-run)' if args.dry_run else ''}\n")

    all_reports = []
    for ws in targets:
        if not ws.exists():
            print(f"  [missing]  {ws}")
            continue
        for report in _backfill_one(ws, dry_run=args.dry_run, regenerate=args.regenerate):
            all_reports.append(report)
            marker = {
                "backfilled":  "[ok]      ",
                "regenerated": "[regen]   ",
                "dry-run-ok":  "[dry-run] ",
                "skipped":     "[skipped] ",
                "error":       "[ERROR]   ",
            }.get(report["status"], "[?]       ")
            print(f"  {marker}{report['workspace']:40s}  {report['reason']}")
            if report["status"] in ("backfilled", "regenerated", "dry-run-ok"):
                print(f"    entry_id: {report['entry_id']}")
                print(f"    task_id : {report['task_id']}")
                print(f"    notebook: {report['notebook']}")

    n_back = sum(1 for r in all_reports if r["status"] == "backfilled")
    n_regn = sum(1 for r in all_reports if r["status"] == "regenerated")
    n_dry  = sum(1 for r in all_reports if r["status"] == "dry-run-ok")
    n_skip = sum(1 for r in all_reports if r["status"] == "skipped")
    n_err  = sum(1 for r in all_reports if r["status"] == "error")
    print(f"\nSummary: {n_back} backfilled, {n_regn} regenerated, "
          f"{n_dry} dry-run-ok, {n_skip} skipped, {n_err} errors.")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
