#!/usr/bin/env python3
"""
Run a single BackgroundInvestigator dynamic workflow against a complex
question, end-to-end.

Mirrors the production path: real `BackgroundInvestigator` system prompt,
real tool executors over `data/` + `schemas/`, real `agent_loop` with the
adaptive multi-step chain. The agent picks each step at runtime — what to
look up, what to filter, what to broadcast across, what to compose into a
final finding — exactly as it does in production.

All artifacts are written under a fresh workspace at:

    {data_root}/{workspace_id}/
      knowledge_store.jsonl   ← entries written by store_write
      tool_executions.jsonl   ← full per-tool-call audit log

Requires Bedrock credentials.
    aws sso login

Usage:
    # Default: new timestamped workspace under store/cli/
    python scripts/investigate.py "Run differential between Low_nitrogen \\
        and Control on the proteomics dataset, take the top-10 features, and \\
        run pathway enrichment on just those."

    # Pin to an existing or named workspace.
    python scripts/investigate.py "..." --workspace cli/scratch

    # Quiet mode (no per-step agent_loop tracing; tool_executions.jsonl still
    # captures everything).
    python scripts/investigate.py "..." --quiet

    # Inspect what happened after the run.
    cat store/cli/investigate_<ts>/tool_executions.jsonl | jq .
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.agentic_analysis.background_investigator import TaskScope  # noqa: E402
from opal.core_utils import server_llm_scope        # noqa: E402
from opal.agentic_analysis.investigation_factory import make_investigator  # noqa: E402
from opal.knowledge.knowledge_store import KnowledgeStore    # noqa: E402
from opal.tool_executors import (                  # noqa: E402
    BACKGROUND_TOOL_DEFS,
    background_finding_normalizer,
    background_tool_instructions,
    build_tool_executors,
)


DEFAULT_DATA_DIR   = REPO_ROOT / "data"
DEFAULT_SCHEMA_DIR = REPO_ROOT / "schemas"
DEFAULT_DATA_ROOT  = REPO_ROOT / "store"


def _build_scope(args: argparse.Namespace) -> TaskScope:
    return TaskScope(
        description=args.question,
        consumer=args.consumer,
        benefit=args.benefit,
        required_data=[],   # forces workspace_files(op='list') discovery in the agent
        estimated_cost=args.cost,
        source="explicit",
    )


def _print_finding(store: KnowledgeStore, entry_id: str | None) -> None:
    if not entry_id:
        print("\n[no finding]  Investigator did not write a finding entry.")
        print("              Inspect tool_executions.jsonl to see why.\n")
        return
    entry = store.get_entry(entry_id)
    if entry is None:
        print(f"\n[broken]  store_write returned entry_id={entry_id!r} but "
              "the entry is not in the store. This should not happen.\n")
        return
    print()
    print("=" * 78)
    print(f"FINDING  {entry_id}")
    print(f"  source_user:  {entry.source_user}")
    print(f"  derived_from: {entry.derived_from}")
    print("-" * 78)
    print(entry.content)
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a BackgroundInvestigator dynamic workflow against a "
            "complex question. The agent decides each step at runtime."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "question",
        help="The investigation question. Quote it.",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Workspace id under {data_root}/. Default: cli/investigate_<utc-ts>.",
    )
    parser.add_argument(
        "--consumer",
        default="jeff",
        help='User_id of the person this investigation is for. Default: jeff.',
    )
    parser.add_argument(
        "--benefit",
        default="",
        help="Free-text 'why this matters' framing for the agent prompt.",
    )
    parser.add_argument(
        "--cost",
        default="heavy",
        choices=["light", "moderate", "heavy"],
        help="TaskScope estimated_cost label. Default: heavy.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=20,
        help="agent_loop iteration cap. Default: 20 (production default).",
    )
    parser.add_argument(
        "--reasoning",
        default="high",
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning-effort budget passed to agent_loop. Default: high.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"Path to data/ directory. Default: {DEFAULT_DATA_DIR}.",
    )
    parser.add_argument(
        "--schema-dir",
        default=str(DEFAULT_SCHEMA_DIR),
        help=f"Path to schemas/ directory. Default: {DEFAULT_SCHEMA_DIR}.",
    )
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help=f"Workspace root. Default: {DEFAULT_DATA_ROOT}.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress agent_loop's per-step trace. tool_executions.jsonl still captures everything.",
    )
    args = parser.parse_args()

    # ---------------------------------------------------------------- workspace
    workspace_id = args.workspace or (
        "cli/investigate_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    workspace_root = Path(args.data_root) / workspace_id
    workspace_root.mkdir(parents=True, exist_ok=True)

    store_path    = workspace_root / "knowledge_store.jsonl"
    tool_log_path = workspace_root / "tool_executions.jsonl"
    store_path.touch(exist_ok=True)

    print()
    print(f"[workspace]   {workspace_root}")
    print(f"[store]       {store_path}")
    print(f"[tool log]    {tool_log_path}")
    print(f"[reasoning]   {args.reasoning}")
    print(f"[max iters]   {args.max_iterations}")
    print()

    # -------------------------------------------------------------- investigator
    # Drive the production class directly so notebook write + metadata stamp
    # happen automatically. Bypassing the class (calling agent_loop directly)
    # is exactly the bug that caused the first round of CLI runs to skip
    # notebook generation.
    store = KnowledgeStore(str(store_path))
    executors = build_tool_executors(
        store, data_dir=args.data_dir, schema_dir=args.schema_dir,
    )
    investigator = make_investigator(
        tool_executors=executors,
        tool_definitions=BACKGROUND_TOOL_DEFS,
        knowledge_store=store,
        workspace_instructions=background_tool_instructions(),
        finding_content_normalizer=background_finding_normalizer(),
    )

    scope = _build_scope(args)

    t0 = time.time()
    try:
        entry_id = investigator.investigate(
            scope,
            max_iterations=args.max_iterations,
            verbose=not args.quiet,
            reasoning_effort=args.reasoning,
        )
    except KeyboardInterrupt:
        print(f"\n[interrupted after {time.time() - t0:.1f}s]")
        return 130
    elapsed = time.time() - t0

    # -------------------------------------------------------------- summarize
    # Read post-run metadata from the store — single source of truth.
    task_id       = None
    notebook_path = investigator.last_notebook_path
    tool_chain: list[str] = investigator.last_tool_chain
    if entry_id:
        entry         = store.get_entry(entry_id)
        task_id       = (entry.metadata or {}).get("task_id")
        notebook_path = (entry.metadata or {}).get("notebook_path")
        tool_chain    = (entry.metadata or {}).get("tool_chain") or []

    print()
    print(f"[elapsed]    {elapsed:.1f}s")
    print(f"[task_id]    {task_id or '(none)'}")
    print(f"[notebook]   {notebook_path or '(none)'}")
    print(f"[tools]      {len(tool_chain)} calls: {' → '.join(tool_chain) or '(none)'}")

    outcome = getattr(investigator, "last_outcome", None)
    if outcome is not None:
        print(f"[outcome]    {json.dumps(outcome)}")
    _print_finding(store, entry_id)
    return 0 if entry_id else 1


if __name__ == "__main__":
    # Development and setup work bills the server's own credential (ADR-022).
    with server_llm_scope():
        sys.exit(main())
