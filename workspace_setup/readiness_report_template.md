# Workspace Readiness Report — `<workspace_id>`

Filled in by the coding agent at the end of
[workspace_setup/RUNBOOK.md](RUNBOOK.md).
Every claim below must point at evidence on disk. If something was not checked,
write "not checked" rather than leaving it blank — a blank row reads as a pass.

**Recommendation:** `not_ready` | `ready_for_staging` | `ready_for_pilot`

Only the human operator approves pilot activation.

## Identity

| Field | Value |
|---|---|
| Workspace id | |
| Definition file | `distros/<workspace_id>/workspace_definition.yaml` |
| Repository revision | |
| Source | protocol / fresh campaign / copied from another server |
| Prepared on | host name, and staging or live server |
| Prepared at (UTC) | |

## Participants

One row per user. The instruction file column confirms the file exists and
carries the exact workspace and user ids.

| User id | Role | Datasets owned | Instruction file |
|---|---|---|---|

## Data

Hashes come from `store/<workspace_id>/readiness/manifest.json`. Record the
full SHA-256, not a prefix — a truncated hash cannot be compared against the
one the operator approved.

| File | Size | SHA-256 | Schema | Declared-vs-observed mismatches |
|---|---|---|---|---|

Mismatches come from `check_readiness().expectation_mismatches`, which compares
each dataset's `expect` block against the generated schema. Record every one,
including ones judged harmless. Never normalize a scientific distinction
silently. A missing schema blocks readiness.

## Tools

| Tool | Interface | Status | Required | Exercised by | Notes |
|---|---|---|---|---|---|

A required tool forces `not_ready` unless its status is `ready`, or
`dynamic_analysis` with every probe in its `exercised_by` passing. Tools stay in
this table whatever their status — they are never dropped because they are
inconvenient.

## Acceptance probes

Evidence per probe: `store/<workspace_id>/readiness/probes/<probe_id>.json`
points at the latest run; `<probe_id>__<stamp>.json` preserves each earlier one.

| Probe | Session id | Required tool called | Grade | Calibrated | Verdict |
|---|---|---|---|---|---|

`Calibrated` is the evidence file's `grader_calibrated`. A `false` here means
the rubric was never shown to score a known-bad answer 0 and a known-good
answer 2, so the grade is unverified — say so rather than reporting it as a
clean pass.

Base collaboration smoke (`tests/infrastructure/test_workspace_collaboration_smoke.py`):
pass / fail.

## Gates

| Gate | Command | Result |
|---|---|---|
| Component gate | `venv/bin/pytest -q` | |
| Targeted suite | see runbook Step 8 | |

The gates are needed only when the server's code is updated (runbook Step 8),
and must be recorded before the update. Neither the restart nor
`deploy/release_ec2.sh` runs tests. Write "no code update" otherwise.

## Host observations

Read-only check from Step 7.

| Observation | Value |
|---|---|
| Host and operating system | |
| How the server is kept running | systemd / opalctl |
| Memory headroom | |
| Disk headroom | |
| Service state / PID / RSS | |
| Deployed revision | |
| Local `/sse` answers | |
| Recent errors | |

Smoke test with the other workspaces: peak RSS, free memory, disk, and
confirmation of no cross-workspace access and no out-of-memory or service
failure. Write "only workspace" if the server hosts no other.

## Snapshot and rollback

Only when the server's code was updated.

| Field | Value |
|---|---|
| Snapshot archive and SHA-256 | |
| Rollback revision | |
| Rollback command | |

## Manual edits

Anything changed by hand rather than generated, and why. A hand edit to a
generated file must be folded back into the reviewed definition or it will be
refused on the next preparation.

## Blockers

Open items preventing a higher recommendation, and who owns each.
