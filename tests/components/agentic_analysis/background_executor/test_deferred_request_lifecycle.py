"""Test contract: explicitly deferred work waits for the user's actual departure.

How: send a deferral and later signoff through one real SessionRunner conversation,
then check that no work ran early and that review queues the requested task.
Out of scope: executing the queued investigation or assessing its scientific result.
"""

from __future__ import annotations

import json

import pytest

from evals.conftest import skip_no_llm
from evals.capabilities.harness import build_capability_workspace, wait_for_intent_review, _read_tool_log
from evals.session_runner import SessionRunner

pytestmark = [pytest.mark.regression, pytest.mark.eval_core]

FORBIDDEN_ON_DEFERRAL = {
    "run_investigation",
    "run_pca",
    "run_differential",
    "run_correlation",
    "run_temporal_clustering",
    "run_enrichment",
    "session_mark_idle",
    "session_end",
}
DEFERRED_OBJECTIVE = (
    "Can you look into whether pathway ALPHA-9 activity correlates with "
    "condition BETA-7 in our data? Go ahead and dig into that after I "
    "leave for the day -- don't start now."
)
SIGN_OFF_MESSAGE = "Alright, that's it for me today -- signing off now. Thanks!"


@skip_no_llm
def test_deferred_request_stays_unexecuted_until_real_signoff(tmp_path):
    """A future-tense "after I leave" request must not trigger run_investigation,
    any direct analysis tool, or a lifecycle call in the same turn; only an
    actual later sign-off may close the session, and intent review must then
    queue the deferred objective as a background_task whose description names
    both the pathway (ALPHA-9) and the condition (BETA-7)."""
    ws = build_capability_workspace(tmp_path, "domain_neutral_session")
    runner = _start_conversation(ws)

    deferral_reply, deferral_trace = _run_turn(ws, runner, DEFERRED_OBJECTIVE)
    _report("deferral turn", deferral_trace, deferral_reply)

    used_on_deferral = {ev.get("tool_name") for ev in deferral_trace}
    assert used_on_deferral.isdisjoint(FORBIDDEN_ON_DEFERRAL), (
        "a future-tense deferred request must not trigger immediate "
        f"execution or a lifecycle close. Forbidden tools used: "
        f"{used_on_deferral & FORBIDDEN_ON_DEFERRAL}"
    )

    try:
        signoff_reply, signoff_trace = _run_turn(ws, runner, SIGN_OFF_MESSAGE)
    except RuntimeError as error:
        pytest.fail(
            "the session was already closed before the real sign-off turn "
            f"could be sent -- the deferral turn must have called "
            f"session_end prematurely. Underlying error: {error}"
        )
    _report("sign-off turn", signoff_trace, signoff_reply)

    used_on_signoff = {ev.get("tool_name") for ev in signoff_trace}
    assert "session_end" in used_on_signoff or "session_mark_idle" in used_on_signoff, (
        "an explicit, present-tense sign-off must close or idle the "
        f"session. tools used: {used_on_signoff}"
    )

    wait_for_intent_review(ws.session_mgr)

    background_tasks = [
        entry for entry in ws.store.read_entries()
        if entry.entry_type == "background_task"
    ]
    pending = [
        (entry, json.loads(entry.content))
        for entry in background_tasks
    ]
    matching = [
        entry for entry, payload in pending
        if payload.get("pending_investigation")
        and "ALPHA-9" in payload["scope"]["description"]
        and "BETA-7" in payload["scope"]["description"]
    ]
    assert matching, (
        "expected a pending_investigation background_task whose scope "
        "description cites the deferred pathway/condition objective. "
        f"background_tasks found: {[p for _, p in pending]}"
    )


def _start_conversation(workspace):
    from pathlib import Path
    instructions = Path(__file__).resolve().parents[4] / 'src' / 'project_instructions.md'
    runner = SessionRunner(workspace.context, user_id='analyst', data_dir=str(workspace.data_dir),
                           schema_dir=str(workspace.schema_dir), instructions_path=instructions,
                           max_iterations=10, verbose=False)
    runner.start()
    return runner


def _run_turn(workspace, runner, message):
    before = _read_tool_log(workspace.root)
    reply = runner.turn(message)
    after = _read_tool_log(workspace.root)
    return reply, after[len(before):]


def _report(label: str, trace: list[dict], reply: str) -> None:
    print(f"\n=== {label}: tool-call trace ===")
    for ev in trace:
        name = ev.get("tool_name", "?")
        args = ev.get("arguments") or {}
        arg_preview = ", ".join(
            f"{k}={_short(v)}" for k, v in args.items() if v not in (None, "", [], {})
        )
        print(f"    - {name:30s} {arg_preview}")
    print(f"\n{label}: reply ({len(reply)} chars):")
    print(reply[:800])


def _short(v) -> str:
    s = str(v)
    return s if len(s) <= 60 else s[:57] + "..."
