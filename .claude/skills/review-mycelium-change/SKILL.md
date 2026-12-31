---
name: review-mycelium-change
description: Review a change to this repository and decide whether its evidence supports merging it. Use when asked to review a branch, diff or merge request, to check whether a change is ready to merge, or to verify an acceptance claim, for example "review this branch", "look over this merge request". Covers the independent reviewer's role, the extra reviewer for Pollinate, Germinate and Signal, proof that tests can fail, and what to read and report.
---

# Review a Mycelium change

## Who reviews

A reviewer who did not write the change gets the criteria and the exact
candidate; writes to files under review pause. The reviewer reports, the
engineer fixes, the reviewer rechecks. Add a specialist reviewer for scientific,
evaluation or security criteria. After two unresolved rounds, go to the owner.
Without a reviewer, report "not independently reviewed".

The reviewer uses a different model from the engineer, from the other vendor when
available: Codex reviews Claude's work, and Claude reviews Codex's. If only one
model is available, say so in the report.

Launch reviewers at no lower effort than engineers. Use the highest supported
effort for concurrency or recovery, authorization or provenance, ambiguous
contracts or doubtful evaluation oracles. If you cannot set it, say so before
proceeding.

## Pollinate, Germinate and Signal

For changes to these operators, assign an independent Bitter Lesson reviewer
alongside engineering and relevant specialist reviewers. Inspect the whole model
request, evidence selection, schema, deterministic filters and effects. Name the
consumer and failure case for each restriction. Flag rules that reject a better
authorized answer solely because its approach is unfamiliar.

## Prove it

Show each new or changed test backing a criterion failing on an earlier revision
or a controlled fault; a setup or credential failure does not count. For
scientific claims, fix the expected result independently before reading the
output. Run the integration checks on the final candidate. Report its commit and
local diff, every attempt including failures, and verified, failed and unchecked
behavior separately.

## Read contents

Inspect test bodies and actual expected and observed values. For LLM behavior,
inspect the captured request from an actual run (instructions, context, tools,
tool results) and its response; templates and assembly code do not substitute,
and a missing capture is a gap to report. Keep sensitive payloads out of shared
reports. State what was read in full, sampled (n of N), and not read.

Check the change against "Architecture contracts" in `src/opal/AGENTS.md`.

Apply “Justify every addition” in the root `AGENTS.md` to new material and
existing material touched by the change.
