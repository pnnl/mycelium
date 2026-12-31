#!/usr/bin/env python3
"""
Batch driver for the agentic tool-chain test queries.

Runs each query through `scripts/investigate.py` end-to-end and assembles a
single flat directory of <alias>.ipynb notebooks ready to zip and email:

    store/cli/agentic_toolchain_tests_<ts>/
        heatmap_kog.ipynb
        lipid_temporal.ipynb
        ...

The full per-run audit trail (knowledge_store.jsonl, tool_executions.jsonl,
run.log, summary.json) lives in a sibling directory:

    store/cli/agentic_toolchain_runs_<ts>/<alias>/...

Requires Bedrock credentials (`aws sso login`).

Usage:
    python scripts/agentic_tool_chain_queries.py                            # all 6
    python scripts/agentic_tool_chain_queries.py heatmap_kog lipid_temporal # subset
    python scripts/agentic_tool_chain_queries.py --dry-run                  # print only
    python scripts/agentic_tool_chain_queries.py --consumer lummy --reasoning high
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INVESTIGATE = REPO_ROOT / "scripts" / "investigate.py"
DATA_ROOT = REPO_ROOT / "store"


QUERIES: list[tuple[str, str]] = [
    (
        "heatmap_kog",
        "Make a heatmap of top variable proteins, annotated by KOG group.",
    ),
    (
        "metabolite_classes_temporal",
        "Make a metabolite class enrichment (amino acids, nucleotides, organic "
        "acids, etc.) and temporal trajectory plots for key metabolites across "
        "the 6 timepoints.",
    ),
    (
        "lipid_temporal",
        "Make temporal profiles for key lipid classes. TG and FA are "
        "particularly relevant for Yarrowia lipid production.",
    ),
    (
        "crosslayer_correlations",
        "Compute pairwise Spearman correlations between significant features "
        "across layers (protein-metabolite, protein-lipid, metabolite-lipid).",
    ),
    (
        "correlation_network",
        "Build a correlation network across the omics layers; identify "
        "multi-omics co-regulation modules.",
    ),
    (
        "oscillation_unique",
        "What is uniquely activated in the Oscillation condition vs Control?",
    ),
]


def _run_one(
    alias: str,
    question: str,
    runs_workspace: str,
    deliverable_dir: Path,
    args: argparse.Namespace,
) -> dict:
    """Run a single query and copy its notebook to deliverable_dir/<alias>.ipynb."""
    workspace_id = f"{runs_workspace}/{alias}"
    workspace_dir = DATA_ROOT / workspace_id
    log_path = workspace_dir / "run.log"

    cmd = [
        sys.executable, str(INVESTIGATE),
        question,
        "--workspace", workspace_id,
        "--consumer", args.consumer,
        "--reasoning", args.reasoning,
        "--max-iterations", str(args.max_iterations),
    ]
    if args.benefit:
        cmd += ["--benefit", args.benefit]

    print()
    print("=" * 78)
    print(f"[{alias}]")
    print(f"  question:  {question}")
    print(f"  workspace: store/{workspace_id}")
    print(f"  cmd:       {' '.join(repr(c) if ' ' in c else c for c in cmd)}")
    print("=" * 78)

    if args.dry_run:
        return {"alias": alias, "status": "DRY_RUN", "duration_s": 0,
                "notebook_path": None, "error": None}

    workspace_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    error = None
    status = "PASS"
    notebook_path = None

    try:
        with log_path.open("w") as logf:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                logf.write(line)
            rc = proc.wait()
        if rc != 0:
            status = "FAIL"
            error = f"investigate.py exited {rc}"
    except Exception as exc:
        status = "FAIL"
        error = f"{type(exc).__name__}: {exc}"

    duration_s = round(time.time() - t0, 1)

    # Copy any notebook that exists, regardless of rc — investigate.py can write
    # a notebook then exit non-zero (e.g. broken pipe on stdout), and we don't
    # want to lose those.
    nb_dir = workspace_dir / "notebooks"
    candidates = sorted(nb_dir.glob("*.ipynb"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        if len(candidates) > 1:
            print(f"[{alias}] WARN: {len(candidates)} notebooks found, "
                  f"using newest: {candidates[0].name}")
        dest = deliverable_dir / f"{alias}.ipynb"
        shutil.copy2(candidates[0], dest)
        notebook_path = str(dest.relative_to(REPO_ROOT))
        print(f"[{alias}] -> {notebook_path}")
    elif status == "PASS":
        status = "WARN"
        error = "no notebook produced"

    return {
        "alias": alias,
        "status": status,
        "duration_s": duration_s,
        "notebook_path": notebook_path,
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch-run Lummy's queries via investigate.py and "
                    "assemble notebooks for review.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "aliases", nargs="*",
        help="Aliases to run. Default: all. "
             f"Available: {', '.join(a for a, _ in QUERIES)}.",
    )
    parser.add_argument("--consumer", default="jeff",
                        help="user_id passed to investigate.py. Default: jeff.")
    parser.add_argument("--benefit", default="",
                        help="Optional 'why' framing passed to investigate.py.")
    parser.add_argument("--reasoning", default="high",
                        choices=["low", "medium", "high", "xhigh"],
                        help="Reasoning budget. Default: high.")
    parser.add_argument("--max-iterations", type=int, default=15,
                        help="agent_loop iteration cap. Default: 15.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands and dir layout, don't execute.")
    args = parser.parse_args()

    by_alias = dict(QUERIES)
    if args.aliases:
        unknown = [a for a in args.aliases if a not in by_alias]
        if unknown:
            print(f"[error] unknown aliases: {unknown}", file=sys.stderr)
            print(f"[error] available: {list(by_alias)}", file=sys.stderr)
            return 2
        selected = [(a, by_alias[a]) for a in args.aliases]
    else:
        selected = list(QUERIES)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d__%H-%M")
    deliverable_dir = DATA_ROOT / "cli" / f"agentic_toolchain_tests_{ts}"
    runs_workspace = f"cli/agentic_toolchain_runs_{ts}"
    runs_dir = DATA_ROOT / runs_workspace
    deliverable_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run]          {len(selected)} quer{'y' if len(selected)==1 else 'ies'}")
    print(f"[deliverable]  {deliverable_dir.relative_to(REPO_ROOT)}/")
    print(f"[runs]         store/{runs_workspace}/")

    results = []
    for alias, question in selected:
        results.append(_run_one(alias, question, runs_workspace, deliverable_dir, args))
        # Persist incrementally so a long run isn't lost on Ctrl-C.
        # Lives in the runs dir so the deliverable stays .ipynb-only.
        (runs_dir / "summary.json").write_text(json.dumps(results, indent=2))

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    width = max(len(r["alias"]) for r in results)
    for r in results:
        line = f"  {r['alias']:<{width}}  {r['status']:<7}  {r['duration_s']:>6}s"
        if r["notebook_path"]:
            line += f"  {r['notebook_path']}"
        if r["error"]:
            line += f"  [{r['error']}]"
        print(line)
    print()
    print(f"deliverable:  {deliverable_dir.relative_to(REPO_ROOT)}/   (.ipynb files only)")
    print(f"summary.json: {(runs_dir / 'summary.json').relative_to(REPO_ROOT)}")
    print()

    return 0 if all(r["status"] in ("PASS", "DRY_RUN") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
