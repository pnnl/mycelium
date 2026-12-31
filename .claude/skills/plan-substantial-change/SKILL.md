---
name: plan-substantial-change
description: Plan and coordinate a substantial change to this repository before writing code. Use when a change alters an architecture contract or an acceptance claim, when several agents will share the work, or when the owner says the work is substantial, for example "plan this refactor", "how should we break this up". Covers acceptance criteria, file ownership, delegation, effort and issue drafts. Do not use it for routine changes that one agent can make.
---

# Plan a substantial change

## Plan

Before code, write each criterion as `input → expected observable result →
check that proves it`. Assign one writer per file and settle shared interfaces
before dependent work starts.

Read "Architecture contracts" in `src/opal/AGENTS.md` and state which contracts
the change alters.

## Delegate

One coordinator owns criteria, integration and the final verdict. Run
independent pieces as parallel subagents and dependent ones in order; open a
separate session only when the owner asks. Each assignment names the starting
commit and local diff, editable files and criteria. Read the child's diff and
cited evidence before accepting its report.

## Issues

Draft locally as criteria with evidence. A reviewer checks that each criterion
can fail. File only on the owner's authorization.

## Review

Use `review-mycelium-change` to choose reviewers, models and effort and to
check the evidence before merging.
