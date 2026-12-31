#!/usr/bin/env python3
"""
Report OPAL's server-side LLM API-call count and token usage from the
process-global usage ledger written by `core_utils._append_usage_ledger`.

Scope, stated loudly because it is easy to over-read: this counts only the
LLM calls OPAL makes itself — greeter, background investigator, intent
review, schema inference, pollination, and the evals/simulator/grader paths. The
ledger is one file for the whole process (see GitLab #84); calls made for a
workspace record its workspace_id and the name of the credential billed
(ADR-022), so --by-workspace splits the total by team. It does NOT include the
tokens researchers spend in their Claude Chat conversations, which are billed
outside this process. Treat the numbers as "what OPAL's own machinery cost,"
not "total campaign spend."

Read-only. No LLM credentials required.

Usage:
    # Everything in the ledger, broken down by reasoning effort + caller
    python scripts/usage_report.py

    # Since a sprint start, grouped by day
    python scripts/usage_report.py --since 2026-06-01 --by-day

    # Grouped by workspace and the credential each workspace's calls used
    python scripts/usage_report.py --by-workspace
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ledger_path() -> Path:
    """Resolve the ledger under the configured store root, anchored at project.yaml.

    Resolved independently of core_utils so this report runs without importing
    the LLM client (and thus without credentials).
    """
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "project.yaml").read_text()) or {}
    data_root = cfg.get("paths", {}).get("data_root", "./store")
    return (REPO_ROOT / data_root).resolve() / "usage" / "llm_usage.jsonl"


def _parse_since(raw: str) -> datetime:
    """Parse an ISO date or datetime; a bare date means midnight of that day."""
    return datetime.fromisoformat(raw)


def _load_rows(path: Path, since: datetime | None) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if since is not None and _row_before(row, since):
            continue
        rows.append(row)
    return rows


def _row_before(row: dict, since: datetime) -> bool:
    ts = datetime.fromisoformat(row["timestamp"])
    # A naive --since compares against the ledger's tz-aware stamps by dropping
    # the tz; the ledger is UTC, so a naive boundary is read as UTC.
    if since.tzinfo is None and ts.tzinfo is not None:
        ts = ts.replace(tzinfo=None)
    return ts < since


def _totals(rows: list[dict]) -> dict:
    return {
        "api_calls": len(rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in rows),
        "total_tokens": sum(r["total_tokens"] for r in rows),
    }


def _group(rows: list[dict], key_fn) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[key_fn(row)].append(row)
    return grouped


def _day_of(row: dict) -> str:
    return row["timestamp"][:10]


def _effort_and_caller(row: dict) -> str:
    return f"{row['reasoning_effort']:>6} / {row['caller']}"


def _workspace_and_credential(row: dict) -> str:
    """Calls recorded before ADR-022, or made outside any workspace, carry neither field."""
    workspace = row.get("workspace_id") or "(no workspace)"
    credential = row.get("credential") or "(unrecorded)"
    return f"{workspace} / {credential}"


def _print_scope_header(path: Path, since: datetime | None) -> None:
    print("Mycelium server-side LLM usage (process-global).")
    print("  Counts only LLM calls Mycelium makes itself (greeter, investigator,")
    print("  intent review, schema inference, pollination, sims). Does NOT include")
    print("  researchers' Claude Chat tokens — those are billed outside this process.")
    print(f"  Ledger: {path}")
    print(f"  Window: since {since.isoformat()}" if since else "  Window: all entries")
    print("=" * 78)


def _print_totals(totals: dict) -> None:
    print(f"API calls:        {totals['api_calls']:>12,}")
    print(f"Input tokens:     {totals['input_tokens']:>12,}")
    print(f"Output tokens:    {totals['output_tokens']:>12,}")
    print(f"Reasoning tokens: {totals['reasoning_tokens']:>12,}  (subset of output)")
    print(f"Total tokens:     {totals['total_tokens']:>12,}")


def _print_breakdown(label: str, grouped: dict[str, list[dict]]) -> None:
    print(f"\nBy {label}:")
    for key in sorted(grouped):
        t = _totals(grouped[key])
        print(
            f"  {key:<32} calls={t['api_calls']:>6,}  "
            f"in={t['input_tokens']:>10,}  out={t['output_tokens']:>10,}  "
            f"total={t['total_tokens']:>11,}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Report Mycelium server-side LLM usage.")
    parser.add_argument("--since", help="ISO date/datetime; report only calls at or after this (the 'reset' mechanism).")
    parser.add_argument("--by-day", action="store_true", help="Break down by calendar day instead of reasoning effort + caller.")
    parser.add_argument("--by-workspace", action="store_true", help="Break down by workspace and the credential it was billed to.")
    args = parser.parse_args()

    path = _ledger_path()
    since = _parse_since(args.since) if args.since else None

    if not path.exists():
        _print_scope_header(path, since)
        print("\nNo ledger yet — no Mycelium LLM calls have been recorded.")
        return 0

    rows = _load_rows(path, since)
    _print_scope_header(path, since)
    _print_totals(_totals(rows))

    if not rows:
        print("\nNo calls in this window.")
        return 0

    if args.by_day:
        _print_breakdown("day", _group(rows, _day_of))
    elif args.by_workspace:
        _print_breakdown("workspace / credential", _group(rows, _workspace_and_credential))
    else:
        _print_breakdown("reasoning effort / caller", _group(rows, _effort_and_caller))
    return 0


if __name__ == "__main__":
    sys.exit(main())
