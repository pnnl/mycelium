"""Run synthetic routing cases through the production recipient/message policy.

The runner converts frozen cases to production entry, routing-thread, and
recipient-context shapes, invokes the same structured completion used by a
Pollinate drain, and writes deterministic routing scores plus bounded messages.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from opal.networking import pollinate as pollinate_module
from opal import core_utils
from opal.knowledge.knowledge_store import Entry
from opal.networking.pollinate_delivery import (
    RecipientContext,
    build_recipient_contexts,
    material_version_for_thread,
    select_recipient_messages,
)

from evals.pollinate_inbox.case_model import RoutingCase
from evals.pollinate_inbox.scoring import RoutingPrediction, score_routing_corpus
from evals.pollinate_inbox.synthetic_cases import synthetic_routing_cases


_DEFAULT_REGRESSION_CASES = (
    "old_relevant_recent_noise",
    "contrastive_third_user",
    "correct_abstention",
    "multiple_legitimate_recipients",
    "topic_before_change",
    "topic_after_change",
    "near_miss_context",
)


@dataclass(frozen=True)
class _RoutingThread:
    thread_id: str
    named_question: str
    entry_ids: tuple[str, ...]


def run_policy_case(case: RoutingCase) -> dict:
    """Run one frozen case through the exact production semantic selector."""
    entries_by_id = {
        entry.entry_id: Entry.from_dict(entry.to_store_dict())
        for entry in case.entries
    }
    thread = _RoutingThread(
        thread_id=case.thread.thread_id,
        named_question=case.thread.named_question,
        entry_ids=case.thread.evidence_entry_ids,
    )
    production_material_version = material_version_for_thread(thread)
    contexts = _recipient_contexts(
        users=case.users,
        entries=list(entries_by_id.values()),
        fixture_material_version=case.thread.material_version,
        production_material_version=production_material_version,
    )
    model_calls = 0
    raw_decisions = []
    input_tokens_before = core_utils.input_token_counter
    output_tokens_before = core_utils.output_token_counter
    reasoning_tokens_before = core_utils.reasoning_token_counter

    def complete(prompt: str, schema: dict) -> dict:
        nonlocal model_calls
        model_calls += 1
        response = pollinate_module._complete_pollinate_structured(
            "recipient_message_policy_eval",
            prompt,
            schema=schema,
            reasoning_effort="high",
        )
        raw_decisions.append(response)
        return response

    started = time.monotonic()
    with pollinate_module._pollinate_call_budget(1):
        messages = select_recipient_messages(
            threads=[thread],
            entries_by_id=entries_by_id,
            recipient_contexts=contexts,
            project_objectives=list(case.project_objectives),
            complete=complete,
        )
    duration_ms = int((time.monotonic() - started) * 1000)
    reasoning_tokens = _reasoning_token_delta(reasoning_tokens_before)
    return {
        "case_id": case.case_id,
        "recipient_user_ids": sorted({
            message.recipient_user_id for message in messages
        }),
        "messages": [asdict(message) for message in messages],
        "raw_decisions": raw_decisions,
        "model_calls": model_calls,
        "input_tokens": core_utils.input_token_counter - input_tokens_before,
        "output_tokens": core_utils.output_token_counter - output_tokens_before,
        "reasoning_tokens": reasoning_tokens,
        "duration_ms": duration_ms,
    }


def run_policy_corpus(
    *,
    case_ids: tuple[str, ...] | None = None,
    trials: int = 1,
) -> dict:
    """Run repeated selected cases and return raw decisions plus trial scores."""
    all_cases = synthetic_routing_cases()
    selected_cases = tuple(
        case
        for case in all_cases
        if case_ids is None or case.case_id in case_ids
    )
    if not selected_cases:
        raise ValueError("No synthetic routing cases matched the requested IDs.")
    trial_artifacts = []
    for trial_index in range(trials):
        outcomes = [run_policy_case(case) for case in selected_cases]
        predictions = tuple(
            RoutingPrediction(
                case_id=outcome["case_id"],
                recipient_user_ids=tuple(outcome["recipient_user_ids"]),
            )
            for outcome in outcomes
        )
        score = score_routing_corpus(selected_cases, predictions)
        trial_artifacts.append({
            "trial": trial_index + 1,
            "outcomes": outcomes,
            "score": asdict(score),
        })
    return {
        "artifact_version": 1,
        "fixture_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "working_tree_dirty": _git_dirty(),
        "policy": "production_recipient_message_policy",
        "model": os.getenv(
            "OPAL_BEDROCK_MODEL",
            "us.anthropic.claude-opus-4-8",
        ),
        "reasoning_effort": "high",
        "case_ids": [case.case_id for case in selected_cases],
        "trials": trial_artifacts,
    }


def main() -> None:
    """Run the focused or full corpus and persist one JSON audit artifact."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        help="Case ID to run; repeat for multiple. Defaults to the focused regression.",
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.trials < 1:
        raise ValueError("--trials must be at least one.")
    case_ids = None if args.full else tuple(args.case_ids or _DEFAULT_REGRESSION_CASES)
    artifact = run_policy_corpus(case_ids=case_ids, trials=args.trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.output.with_suffix(".md").write_text(
        _markdown_report(artifact),
        encoding="utf-8",
    )


def _recipient_contexts(
    *,
    users,
    entries: list[Entry],
    fixture_material_version: str,
    production_material_version: str,
) -> tuple[RecipientContext, ...]:
    profiles = {
        user.user_id: {
            "role": user.role,
            "current_goals": list(user.active_targets),
        }
        for user in users
    }
    prepared = {
        user.user_id: {
            production_material_version
            if version == fixture_material_version
            else version
            for version in user.prepared_material_versions
        }
        for user in users
    }
    awareness = {
        user.user_id: set(user.aware_entry_ids)
        for user in users
    }
    return build_recipient_contexts(entries, profiles, prepared, awareness, notes={})


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_dirty() -> bool:
    return bool(subprocess.run(
        ["git", "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip())


def _reasoning_token_delta(before: int | None) -> int | None:
    after = core_utils.reasoning_token_counter
    if before is None or after is None:
        return None
    return after - before


def _markdown_report(artifact: dict) -> str:
    trial = artifact["trials"][0]
    score = trial["score"]
    outcomes = trial["outcomes"]
    lines = [
        "# Production Pollinate recipient-policy evaluation",
        "",
        f"- Git SHA: `{artifact['git_sha']}`",
        f"- Working tree dirty: `{artifact['working_tree_dirty']}`",
        f"- Model: `{artifact['model']}`",
        f"- Reasoning effort: `{artifact['reasoning_effort']}`",
        f"- Macro precision: `{score['macro_precision']:.3f}`",
        f"- Macro recall: `{score['macro_recall']:.3f}`",
        f"- Exact recipient-set accuracy: `{score['exact_set_accuracy']:.3f}`",
        f"- Abstention accuracy: `{score['abstention_accuracy']:.3f}`",
        f"- False deliveries: `{score['false_deliveries']}`",
        f"- Missed recipients: `{score['missed_recipients']}`",
        f"- Model calls: `{sum(item['model_calls'] for item in outcomes)}`",
        "",
        "| Case | Recipients | Calls | Duration (ms) |",
        "|---|---|---:|---:|",
    ]
    for outcome in outcomes:
        recipients = ", ".join(outcome["recipient_user_ids"]) or "∅"
        lines.append(
            f"| {outcome['case_id']} | {recipients} | "
            f"{outcome['model_calls']} | {outcome['duration_ms']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
