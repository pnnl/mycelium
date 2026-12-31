#!/usr/bin/env python3
"""
Run the OPAL chat-tier agent against an arbitrary question over an existing
workspace's findings + investigation notebooks.

Symmetric consumer of what `scripts/investigate.py` produces:
  investigate.py   → writes findings + notebooks
  ask.py           → searches + cites + drills into them

The agent has read-only access via the chat-tier tool surface
(`CHAT_TOOL_DEFS`): get_project_memory, search_findings, get_finding,
get_context, get_context_evidence, store_get, and store_summary. No
execution or side effects. If the user asks for fresh computation, the agent
will say so and direct them to investigate.py (for now).

Requires Bedrock credentials.
    aws sso login

Usage:
    # Search for prior work in a workspace
    python scripts/ask.py --workspace cli/p5b --user jeff "what did we find?"

    # Drill into a specific notebook step
    python scripts/ask.py --workspace cli/p5b --user jeff "show the correlation step"

    # Cross-finding synthesis (workspace contains multiple investigations)
    python scripts/ask.py --workspace cli/sweep --user jeff "summarize ceramide findings"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.core_utils import agent_loop, server_llm_scope              # noqa: E402
from opal.distributed.federation_readers import shared_work                       # noqa: E402
from opal.knowledge.knowledge_store import KnowledgeStore                       # noqa: E402
from opal.tool_executors import CHAT_TOOL_DEFS, build_tool_executors  # noqa: E402


DEFAULT_DATA_DIR   = REPO_ROOT / "data"
DEFAULT_SCHEMA_DIR = REPO_ROOT / "schemas"
DEFAULT_DATA_ROOT  = REPO_ROOT / "store"


_CHAT_SYSTEM_PROMPT = """\
You are OPAL's chat-tier assistant for a scientific workspace.

Your role: answer questions about prior analytical work in this workspace.
You have read-only access to findings (with TLDRs and provenance) and the
Jupyter notebooks that record how each finding was computed.

The owned client supplies an initial task-conditioned context packet. It may
abstain or fail; preserve its qualifications and the user's original objective.
Use discover(task) to look for additional thread routes and fresh source previews,
then read_entries(context_ids) for authoritative content. Existing structured
search_findings and known-ID get_context remain available for explicit filters.
Use get_context_evidence for stored notebook steps; never execute them.

Discipline:
- Ground answers in retrieved authoritative source content. Use additional
  discovery when the initial packet does not answer the question.
- Cite resolved findings by `context_id` (the `ctx:<entry_id>` key);
  reference notebooks by `notebook_path` or `task_id` so the user can
  drill in. Never paraphrase a finding without citation.
- For "how was this computed" / "show me the actual step" questions,
  call `get_context_evidence` with the relevant context_id. Default returns a
  thin table-of-contents; inspect it before requesting specific cell indices
  (cells="3,5"), unless the user explicitly requests all evidence.
- If search returns nothing relevant, say so explicitly. Do NOT fabricate
  findings or claim prior work exists when it does not.
- Be terse. The user is a working scientist; cite, don't lecture.
"""


def _print_answer(messages: list[dict]) -> None:
    """Walk messages and print the final assistant text content."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            print()
            print("=" * 78)
            print(content)
            print("=" * 78)
            return
    print("\n[no answer]  Agent did not produce a final text message.\n")


def _summarize_tool_chain(messages: list[dict]) -> list[str]:
    return [
        tc.get("name", "?")
        for msg in messages
        for tc in (msg.get("tool_calls") or [])
    ]


def _chat_executors(all_executors: dict) -> dict:
    chat_tool_names = {
        definition["function"]["name"]
        for definition in CHAT_TOOL_DEFS
    }
    return {
        name: executor
        for name, executor in all_executors.items()
        if name in chat_tool_names
    }


def _execute_chat_tool(
    executors: dict,
    name: str,
    arguments: dict,
    user_id: str,
) -> str:
    fn = executors.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    call_arguments = dict(arguments)
    if name in {
        "discover",
        "read_entries",
        "get_network_context",
        "store_read",
        "store_get",
        "store_summary",
        "search_findings",
        "get_finding",
        "get_project_memory",
        "get_context",
        "get_context_evidence",
    }:
        call_arguments["user_id"] = user_id
    try:
        return fn(**call_arguments)
    except Exception as error:
        return json.dumps({"error": f"{type(error).__name__}: {error}"})


@shared_work
def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Ask a question against an OPAL workspace's prior findings + "
            "investigation notebooks. Read-only chat-tier access."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("question", help="The question. Quote it.")
    parser.add_argument(
        "--workspace", required=True,
        help="Workspace id under {data_root}/. The workspace must already exist.",
    )
    parser.add_argument(
        "--user", required=True,
        help="Viewer user_id used for privacy-aware context retrieval.",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=8,
        help="agent_loop iteration cap. Default 8 (chat-tier — bounded).",
    )
    parser.add_argument(
        "--reasoning", default="high",
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning-effort budget. Default 'high' for release-quality synthesis.",
    )
    parser.add_argument(
        "--data-dir",   default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--schema-dir", default=str(DEFAULT_SCHEMA_DIR))
    parser.add_argument(
        "--data-root",  default=str(DEFAULT_DATA_ROOT))
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-step agent_loop trace.",
    )
    args = parser.parse_args()

    # ---------------------------------------------------------------- workspace
    workspace_root = Path(args.data_root) / args.workspace
    if not workspace_root.exists():
        print(f"[error]  Workspace not found: {workspace_root}", file=sys.stderr)
        return 2
    store_path = workspace_root / "knowledge_store.jsonl"
    if not store_path.exists():
        print(f"[error]  No knowledge store at: {store_path}", file=sys.stderr)
        return 2

    print()
    print(f"[workspace]   {workspace_root}")
    print(f"[user]        {args.user}")
    print(f"[reasoning]   {args.reasoning}")
    print(f"[max iters]   {args.max_iterations}")
    print()

    # ----------------------------------------------------------------- agent
    store = KnowledgeStore(str(store_path))
    with store.locked():
        if store._index.has_protected_editions():
            print("[error] Use the authenticated workspace member view.", file=sys.stderr)
            return 2
    all_executors = build_tool_executors(
        store, data_dir=args.data_dir, schema_dir=args.schema_dir,
    )
    executors = _chat_executors(all_executors)

    def _exec(name: str, arguments: dict) -> str:
        return _execute_chat_tool(executors, name, arguments, args.user)

    from opal.agentic_analysis.context_execution import initial_context, context_message
    t0 = time.time()
    packet = initial_context(store, args.user, args.question)
    messages = [{"role": "user", "content": args.question + '\n\n' + context_message(packet)}]
    try:
        agent_loop(
            system_prompt=_CHAT_SYSTEM_PROMPT,
            messages=messages,
            tools=CHAT_TOOL_DEFS,
            tool_executor=_exec,
            max_iterations=args.max_iterations,
            verbose=not args.quiet,
            reasoning_effort=args.reasoning,
            tool_log_path=None,
        )
    except KeyboardInterrupt:
        print(f"\n[interrupted after {time.time() - t0:.1f}s]")
        return 130
    elapsed = time.time() - t0

    chain = _summarize_tool_chain(messages)
    print()
    print(f"[elapsed]   {elapsed:.1f}s")
    print(f"[messages]  {len(messages)}")
    print(f"[tools]     {len(chain)} calls: {' → '.join(chain) or '(none)'}")
    _print_answer(messages)
    return 0


if __name__ == "__main__":
    # Development and setup work bills the server's own credential (ADR-022).
    with server_llm_scope():
        sys.exit(main())
