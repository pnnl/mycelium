#!/usr/bin/env python3
"""
Smoke test for `run_pollinate` (issue #9 Mode 1) via the agent_loop harness.

We treat agent_loop as our standing proxy for Claude Chat: real Bedrock LLM,
real tool_executors over a real KnowledgeStore, real tool dispatch. A
single-turn user message ("run pollinate") drives the agent to call the new
tool. We then verify the side effects on the store and print the ack.

Requires Bedrock credentials.
    aws sso login

Usage:
    python scripts/run_pollinate_smoke.py
    python scripts/run_pollinate_smoke.py --workspace cli/pollinate_scratch
    python scripts/run_pollinate_smoke.py --quiet
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.background_worker import BackgroundWorker  # noqa: E402
from opal.core_utils import agent_loop            # noqa: E402
from opal.knowledge.knowledge_store import KnowledgeStore   # noqa: E402
from opal.tool_executors import (                 # noqa: E402
    TOOL_DEFINITIONS,
    build_tool_executors,
)


DEFAULT_DATA_DIR   = REPO_ROOT / "data"
DEFAULT_SCHEMA_DIR = REPO_ROOT / "schemas"
DEFAULT_DATA_ROOT  = REPO_ROOT / "store"


# Minimal tool surface for the smoke. Includes the new run_pollinate plus a
# couple of read tools so the agent can confirm what it's about to enqueue.
_SMOKE_TOOL_NAMES = {"run_pollinate", "store_summary", "store_read"}


_SYSTEM_PROMPT = """\
You are OPAL, a data-science research assistant. The user is talking to
you through Claude Chat. You have a tool called `run_pollinate` that pushes
the user's accumulated thinking to the workspace pollinate engine.

When the user says any variant of "run pollinate" (or asks to push their
ideas to the network), call `run_pollinate` exactly once with
triggered_by=<the current user_id>. Then tell the user the result in one
or two short sentences using the `message` field from the tool's JSON ack.

Do not call run_pollinate more than once per user request. Do not call
other tools unless the user explicitly asks.
"""


def _seed_store(store: KnowledgeStore) -> list[str]:
    """Put a few pollinate-eligible entries in the workspace so the trigger
    has something to enqueue. Mix of types and authors mirrors a real
    workspace mid-session."""
    return [
        store.write_entry(
            "hypothesis",
            "ROS scavenger genes show coordinated upregulation under low-nitrogen.",
            source_user="jeff",
            metadata={"tag": "idea"},
        ),
        store.write_entry(
            "finding",
            "Differential analysis: 12 lipid species significantly elevated at 48h.",
            source_user="lummy",
            metadata={"tag": "result"},
        ),
        store.write_entry(
            "observation",
            "PCA separates timepoints cleanly along PC1 in proteomics.",
            source_user="jeff",
        ),
        store.write_entry(
            "open_question",
            "Is the lipid shift driven by oxidative-stress response or by carbon flux?",
            source_user="lummy",
            metadata={"tag": "question"},
        ),
    ]


def _make_executor(executors: dict):
    """agent_loop expects a (name, args) -> str callable. Dispatch into the
    raw executor dict and fail loudly on unknown names."""
    def _exec(name: str, args: dict) -> str:
        fn = executors.get(name)
        if fn is None:
            return json.dumps({
                "error": f"Unknown tool {name!r}. "
                         f"Smoke surface: {sorted(_SMOKE_TOOL_NAMES)}",
            })
        try:
            return fn(**args)
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
    return _exec


def _verify(store: KnowledgeStore, seeded_ids: list[str]) -> dict:
    """Read back what the tool did. Returns a small report dict that the
    main() prints for human eyeballing."""
    tasks = [
        e for e in store.read_entries(entry_type="background_task")
        if not e.stale
    ]
    report = {"task_count": len(tasks)}
    if not tasks:
        report["error"] = "No background_task entry written — tool did not run."
        return report

    if len(tasks) > 1:
        report["error"] = f"Expected 1 background_task; got {len(tasks)}."

    task = tasks[-1]
    content = json.loads(task.content)
    report.update({
        "task_entry_id":      task.entry_id,
        "task_type":          content.get("task_type"),
        "pending_pollination": content.get("pending_pollination"),
        "pending_investigation": content.get("pending_investigation"),
        "candidate_count":    len(content.get("candidate_entry_ids", [])),
        "candidate_ids_match_seed": (
            set(content.get("candidate_entry_ids", [])) == set(seeded_ids)
        ),
        "triggered_by":       content.get("triggered_by"),
        "session_id":         content.get("session_id"),
    })
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="agent_loop smoke for run_pollinate (issue #9 Mode 1).",
    )
    parser.add_argument(
        "--workspace", default=None,
        help="Workspace id under {data_root}/. Default: cli/run_pollinate_<utc-ts>.",
    )
    parser.add_argument(
        "--user", default="jeff",
        help="User id the agent calls run_pollinate as. Default: jeff.",
    )
    parser.add_argument(
        "--data-root", default=str(DEFAULT_DATA_ROOT),
        help=f"Workspace root. Default: {DEFAULT_DATA_ROOT}.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress agent_loop tracing; final report still prints.",
    )
    args = parser.parse_args()

    # -- workspace
    workspace_id = args.workspace or (
        "cli/run_pollinate_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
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
    print(f"[user]        {args.user}")
    print()

    # -- seed + tool surface
    store = KnowledgeStore(str(store_path))
    seeded = _seed_store(store)
    print(f"[seeded]      {len(seeded)} pollinate-eligible entries")

    executors = build_tool_executors(
        store,
        data_dir=str(DEFAULT_DATA_DIR),
        schema_dir=str(DEFAULT_SCHEMA_DIR),
    )
    smoke_tools = [
        t for t in TOOL_DEFINITIONS
        if t["function"]["name"] in _SMOKE_TOOL_NAMES
    ]
    print(f"[tools]       {sorted(t['function']['name'] for t in smoke_tools)}")
    print()

    # -- drive agent_loop
    messages = [{
        "role":    "user",
        "content": f"run pollinate (I am {args.user})",
    }]
    final = agent_loop(
        system_prompt    = _SYSTEM_PROMPT,
        messages         = messages,
        tools            = smoke_tools,
        tool_executor    = _make_executor(executors),
        max_iterations   = 4,
        verbose          = not args.quiet,
        reasoning_effort = "high",
        tool_log_path    = tool_log_path,
    )

    # -- verify
    print()
    print("=" * 72)
    print("REPORT")
    print("=" * 72)
    report = _verify(store, seeded)
    print(json.dumps(report, indent=2))
    print()
    print(f"[agent said] {final}")
    print()

    ok = (
        report.get("task_count")   == 1
        and report.get("task_type") == "pollinate"
        and report.get("pending_pollination") is True
        and report.get("pending_investigation") is not True
        and report.get("candidate_count") == len(seeded)
        and report.get("candidate_ids_match_seed") is True
        and report.get("triggered_by") == args.user
    )

    # -- now exercise the drainer: BackgroundWorker.tick() should pick up the
    # queued pollinate task and run dispatch_pollinate_task. Without lenses
    # in this fresh workspace, the drainer skips with reason="no lenses"; the
    # task entry must end up marked completed regardless.
    print()
    print("=" * 72)
    print("DRAIN")
    print("=" * 72)

    class _Ctx:
        def __init__(self, ws_id, root, store):
            self.workspace_id = ws_id
            self.root = root
            self.store = store

    class _Registry:
        def __init__(self, ctx):
            self._ctx = ctx
        def iter_contexts(self):
            yield self._ctx.workspace_id, self._ctx
        def reload_project_config(self, ws_id):
            # Minimal stub so the scheduled-enqueue path is inert (enabled=False)
            class _PC:
                project_description = "smoke test workspace"
                project_objectives = ()
                pollinate_user_profiles = {}
                pollinate = {"enabled": False}
            return _PC()

    worker = BackgroundWorker(
        _Registry(_Ctx(workspace_id, workspace_root, store)),
        build_investigator=lambda c: None,
    )
    worker.tick()

    task_after = store.get_entry(report["task_entry_id"])
    drain_report = {
        "pollination_status": task_after.metadata.get("pollination_status"),
        "pollination_skip_reason": task_after.metadata.get("pollination_skip_reason"),
        "pollination_candidates": task_after.metadata.get("pollination_candidates"),
        "task_stale": task_after.stale,
    }
    print(json.dumps(drain_report, indent=2))

    drain_ok = (
        drain_report["pollination_status"] == "completed"
        and drain_report["task_stale"] is True
        and drain_report["pollination_candidates"] == len(seeded)
    )
    print(f"[drain]      {'PASS' if drain_ok else 'FAIL'}")

    print(f"[smoke]      {'PASS' if (ok and drain_ok) else 'FAIL'}")
    return 0 if (ok and drain_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
