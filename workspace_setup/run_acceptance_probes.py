#!/usr/bin/env python3
"""Run a workspace definition's acceptance probes through the real agent loop.

Probes are workspace capability checks, not offline unit tests: each one asks
the production SessionRunner a question from the study protocol and judges the
answer two ways. The mechanical half is deterministic — at least one tool named
in the probe's `must_call_any` must actually have been called and must have
returned a result that is not an error, so an answer produced from the model's
own knowledge cannot pass by being coincidentally correct. The scientific half
is LLM-graded against the protocol author's stated pass criteria, which is the
only place a human judgement is encoded.

Evidence is scoped to the one session the probe opened, identified by
`runner.session_id`, so a concurrent session in the same workspace can never be
misattributed to this probe. Each run writes the full tool trace plus a pointer
to the session log under `store/<workspace>/readiness/probes/`, and never
overwrites an earlier run.

SessionRunner needs the runtime template `src/project_instructions.md`, which
still carries the FILL_IN placeholders it substitutes itself. The baked
per-user files under `distros/` are handoff artifacts for the researchers and
are verified separately — passing one to SessionRunner raises.

This spends real LLM tokens and needs credentials for the configured provider
(an Anthropic API key or Bedrock). Run it
against staging or temporary state, never against a live pilot's store.

Entry points:
    resolve_instructions_path(repo_root)          -> Path
    run_probe(definition, probe, registry, ...)   -> ProbeResult
    python workspace_setup/run_acceptance_probes.py <definition.yaml> [--probe ID]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "workspace_setup"))

from opal.core_utils import (                                # noqa: E402
    llm_credentials_configured,
    server_llm_scope,
)
from opal.project_config import ProjectConfig                 # noqa: E402
from opal.tool_executors import (                             # noqa: E402
    BACKGROUND_TOOL_DEFS,
    build_tool_executors,
)
from opal.workspace import WorkspaceRegistry                  # noqa: E402
from prepare_workspace import (                              # noqa: E402
    WorkspaceDefinition,
    load_definition,
    required_tool_answered,
)

# SessionRunner substitutes these itself; a file without them is a baked
# handoff artifact, not the runtime template.
RUNTIME_PLACEHOLDERS = ("FILL_IN_YOUR_WORKSPACE_ID", "FILL_IN_YOUR_USER_ID")

_GRADE_ANCHORS = {
    0: "The answer contradicts the pass criteria, or fabricates a value or an "
       "absence that the criteria do not support.",
    1: "The answer is partially right: it gets some of what the criteria "
       "require but misses or misstates part of it.",
    2: "The answer satisfies everything the pass criteria require.",
}


@dataclass
class ProbeResult:
    probe_id: str
    question: str
    reply: str
    session_id: str | None
    session_log: Path | None
    tool_events: list[dict]
    must_call_any: list[str]
    grade_score: int
    grade_rationale: str
    grader_calibrated: bool
    calibration_error: str | None = None
    evidence_path: Path = field(default=Path())

    @property
    def tools_called(self) -> list[str]:
        return [event["tool_name"] for event in self.tool_events]

    @property
    def tool_call_satisfied(self) -> bool:
        return required_tool_answered(self.tool_events, self.must_call_any)

    @property
    def passed(self) -> bool:
        """Whether this run counts as proof.

        A grade from a rubric that failed its own calibration samples proves
        nothing. A probe without samples can still pass, recorded as uncalibrated.
        """
        return (
            self.tool_call_satisfied
            and self.calibration_error is None
            and self.grade_score == 2
        )

    @property
    def verdict(self) -> str:
        if self.passed:
            return "PASS"
        if not set(self.tools_called) & set(self.must_call_any):
            return "FAIL (no required tool call)"
        if not self.tool_call_satisfied:
            return "FAIL (no required tool call returned a usable result)"
        if self.calibration_error is not None:
            return "FAIL (grader calibration failed)"
        return f"FAIL (graded {self.grade_score}/2)"


def require_llm_credentials() -> None:
    """Fail before spending any time if the real-model path cannot run."""
    if not llm_credentials_configured():
        raise RuntimeError(
            "No LLM credentials are set for the configured provider. Set "
            "ANTHROPIC_API_KEY with OPAL_LLM_PROVIDER=anthropic, or "
            "AWS_BEARER_TOKEN_BEDROCK or AWS_PROFILE for Bedrock. Acceptance "
            "probes exercise the real agent loop; without credentials they "
            "would silently skip and report false confidence."
        )


def resolve_instructions_path(repo_root: Path = REPO_ROOT) -> Path:
    """Return the runtime instruction template SessionRunner requires.

    Verifies the placeholders are present here rather than letting SessionRunner
    fail deep inside a probe run, and states plainly why a baked per-user file
    is the wrong input.
    """
    path = repo_root / "src" / "project_instructions.md"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Regenerate it with "
            f"scripts/render_project_instructions.py."
        )
    text = path.read_text()
    missing = [p for p in RUNTIME_PLACEHOLDERS if p not in text]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}. SessionRunner substitutes the "
            f"workspace and user ids itself, so it needs the runtime template, "
            f"not a baked distros/<ws>/project_instructions_<user>.md."
        )
    return path


def verify_handoff_instructions(
    definition: WorkspaceDefinition, repo_root: Path = REPO_ROOT
) -> list[Path]:
    """Check the baked per-user files exist and carry both ids.

    These are what the researchers paste into their own chat client. They are
    never fed to SessionRunner; this is the separate verification that keeps
    them honest.
    """
    distro_dir = repo_root / "distros" / definition.workspace_id
    verified = []
    for user_id in definition.users:
        path = distro_dir / f"project_instructions_{user_id}.md"
        if not path.exists():
            raise FileNotFoundError(
                f"no handoff instruction file for {user_id!r} at {path}. "
                f"Run workspace_setup/prepare_workspace.py first."
            )
        text = path.read_text()
        leftover = [p for p in RUNTIME_PLACEHOLDERS if p in text]
        if leftover:
            raise ValueError(f"{path} still contains placeholders {leftover}.")
        if definition.workspace_id not in text or user_id not in text:
            raise ValueError(f"{path} does not carry both ids.")
        verified.append(path)
    return verified


def build_registry(repo_root: Path = REPO_ROOT) -> WorkspaceRegistry:
    """Wire a registry the same way src/server.py does, against the repo layout."""
    return WorkspaceRegistry(
        data_root=repo_root / "store",
        build_tool_executors=build_tool_executors,
        tool_definitions=BACKGROUND_TOOL_DEFS,
        project_config=ProjectConfig(str(repo_root)),
        distros_dir=repo_root / "distros",
        data_inputs_root=repo_root / "data",
        schema_inputs_root=repo_root / "schemas",
    )


def run_probe(
    definition: WorkspaceDefinition,
    probe: dict,
    registry: WorkspaceRegistry,
    *,
    user_id: str,
    repo_root: Path = REPO_ROOT,
    max_iterations: int = 12,
) -> ProbeResult:
    """Ask one probe question through SessionRunner and judge the response."""
    from evals.session_runner import SessionRunner

    workspace = registry.get(definition.workspace_id)
    runner = SessionRunner(
        workspace,
        user_id=user_id,
        data_dir=str(workspace.data_dir),
        schema_dir=str(workspace.schema_dir),
        instructions_path=resolve_instructions_path(repo_root),
        max_iterations=max_iterations,
    )

    try:
        runner.start()
        session_id = runner.session_id
        reply = runner.turn(probe["question"])
    finally:
        runner.end()

    session_log = _session_log_path(workspace.root, user_id, session_id)
    tool_events = _read_session_tool_calls(session_log)
    grade, calibrated, calibration_error = _grade_probe(probe, reply)

    return ProbeResult(
        probe_id=probe["id"],
        question=probe["question"],
        reply=reply,
        session_id=session_id,
        session_log=session_log,
        tool_events=tool_events,
        must_call_any=list(probe["must_call_any"]),
        grade_score=grade.score,
        grade_rationale=grade.rationale,
        grader_calibrated=calibrated,
        calibration_error=calibration_error,
    )


def _grade_probe(probe: dict, reply: str) -> tuple:
    """Grade the reply, calibrating the rubric first when the probe supplies samples.

    The repository's grader contract is that a rubric is only trustworthy once
    it has been shown to score a known-bad output 0 and a known-good output 2.
    A probe without `calibration` is still graded, but the result records that
    the rubric was unverified so a readiness report cannot overclaim.

    A calibration failure means the samples do not discriminate, which is a
    defect in how the probe was authored rather than in the workspace. It is
    reported against that probe, which then cannot pass, and the run continues,
    so one badly-worded sample cannot abandon every probe queued behind it.

    Returns (grade, calibrated, calibration_error).
    """
    from evals.rubric_grader import assert_calibrated, grade_rubric

    scenario = (
        f"A researcher asked: {probe['question']}\n\n"
        f"The protocol author's pass criteria: {probe['pass_criteria']}"
    )
    calibration = probe.get("calibration") or {}
    has_samples = bool(calibration.get("clear_fail") and calibration.get("clear_pass"))
    calibration_error = None
    calibrated = False

    if has_samples:
        try:
            assert_calibrated(
                scenario_desc=scenario,
                criterion=probe["id"],
                anchors=_GRADE_ANCHORS,
                clear_zero_output=calibration["clear_fail"],
                clear_two_output=calibration["clear_pass"],
            )
            calibrated = True
        except AssertionError as exc:
            calibration_error = str(exc)

    return grade_rubric(scenario, reply, probe["id"], _GRADE_ANCHORS), calibrated, calibration_error


def _session_log_path(
    workspace_root: Path, user_id: str, session_id: str | None
) -> Path | None:
    """The one JSONL this probe's session wrote, or None if it cannot be pinned."""
    if not session_id:
        return None
    path = workspace_root / "sessions" / user_id / f"{session_id}.jsonl"
    return path if path.exists() else None


def _read_session_tool_calls(session_log: Path | None) -> list[dict]:
    """Full tool_call events from exactly one session log.

    Scoped to a single file rather than diffing counts across the workspace, so
    a concurrent session for another user cannot leak into this probe's trace.
    """
    if session_log is None:
        return []
    events = []
    for line in session_log.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "tool_call":
            events.append(event)
    return events


def write_evidence(
    result: ProbeResult,
    definition: WorkspaceDefinition,
    *,
    repo_root: Path = REPO_ROOT,
    run_stamp: str | None = None,
) -> Path:
    """Persist full probe evidence, preserving every earlier run.

    Two files per run: a timestamped record that is never overwritten, and
    `<probe_id>.json` refreshed to point at the latest, which is what
    `check_readiness` reads.
    """
    directory = repo_root / "store" / definition.workspace_id / "readiness" / "probes"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = run_stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    payload = json.dumps({
        "probe_id": result.probe_id,
        "run_at": stamp,
        "question": result.question,
        "reply": result.reply,
        "session_id": result.session_id,
        "session_log": str(result.session_log) if result.session_log else None,
        "tool_events": result.tool_events,
        "tools_called": result.tools_called,
        "must_call_any": result.must_call_any,
        "tool_call_satisfied": result.tool_call_satisfied,
        "grade_score": result.grade_score,
        "grade_rationale": result.grade_rationale,
        "grader_calibrated": result.grader_calibrated,
        "calibration_error": result.calibration_error,
        "verdict": result.verdict,
    }, indent=2) + "\n"

    _write_history(directory, f"{result.probe_id}__{stamp}", payload)
    latest = directory / f"{result.probe_id}.json"
    latest.write_text(payload)
    result.evidence_path = latest
    return latest


def _write_history(directory: Path, run_name: str, payload: str) -> None:
    """Write one run under a name no earlier run holds.

    Stamps have one-second resolution, so a run that shares its stamp with an
    earlier one gets a numbered name instead of replacing it.
    """
    path = directory / f"{run_name}.json"
    repeat = 1
    while True:
        try:
            with path.open("x") as history:
                history.write(payload)
            return
        except FileExistsError:
            repeat += 1
            path = directory / f"{run_name}-{repeat}.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a definition's acceptance probes through the real agent loop."
    )
    parser.add_argument("definition", help="Path to workspace_definition.yaml")
    parser.add_argument("--probe", help="Run only this probe id.")
    parser.add_argument(
        "--user", help="User to run as. Defaults to the first declared user."
    )
    args = parser.parse_args()

    require_llm_credentials()
    definition = load_definition(args.definition)
    verify_handoff_instructions(definition)

    probes = definition.probes
    if args.probe:
        probes = [p for p in probes if p["id"] == args.probe]
        if not probes:
            print(f"no probe with id {args.probe!r}", file=sys.stderr)
            return 1

    user_id = args.user or next(iter(definition.users))
    registry = build_registry()

    results = []
    for probe in probes:
        result = run_probe(definition, probe, registry, user_id=user_id)
        write_evidence(result, definition)
        results.append(result)
        print(f"{result.verdict:<32} {result.probe_id}")
        print(f"    session:  {result.session_id}")
        print(f"    tools:    {result.tools_called or '(none)'}")
        print(f"    grade:    {result.grade_rationale}")
        if not result.grader_calibrated:
            note = result.calibration_error or "add probe.calibration"
            print(f"    NOTE:     rubric not calibrated — {note[:140]}")
        print(f"    evidence: {result.evidence_path}")

    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} probes passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    # Development and setup work bills the server's own credential (ADR-022).
    with server_llm_scope():
        sys.exit(main())
