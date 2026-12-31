# Workspace Setup

**Start here to set up a study workspace for your team.**

You have a study protocol, some data files, and maybe a tool or two. This
directory takes you from there to a working workspace on your Mycelium server
that your collaborators can use — staged, validated, and with evidence that it
actually answers questions about your data correctly.

It also covers making that workspace live on your running server, and copying
a workspace that another Mycelium server already set up.

In Claude Code, the workspace-setup skill walks through all of it.

## Not to be confused with `deploy/`

| Directory | What it sets up |
|---|---|
| [`deploy/`](../deploy/) and the server-setup skill | The Mycelium **server** — host, keeping it running, URL, client installer |
| `workspace_setup/` (here) | **Your study and your team**, inside a running server |

Set up the server once. Set up a workspace per study.

## The shape of it

```
protocol.docx + data files
        |
        |   an agent reads it, states what is ambiguous
        v
workspace_definition.yaml  <--- YOU REVIEW AND APPROVE THIS
        |
        |   deterministic: no LLM, no inference
        v
staged workspace  (distros/ data/ schemas/ store/)
        |
        |   acceptance probes through the real agent
        v
readiness report --> your decision to launch
```

The `workspace_definition.yaml` is the seam. Everything above it is judgement
and needs a human. Everything below it is mechanical, tested, and repeatable.
That split is deliberate: it is what makes the result reproducible and what
makes accountability land on a person rather than on a model.

## Files

| File | What it is |
|---|---|
| [`RUNBOOK.md`](RUNBOOK.md) | The nine-step procedure, plus copying a workspace from another server. Read this first. |
| [`workspace_definition.example.yaml`](workspace_definition.example.yaml) | Worked example of the reviewed definition, with every field explained |
| [`prepare_workspace.py`](prepare_workspace.py) | Deterministic staging. Dry-runnable, idempotent, refuses to clobber |
| [`run_acceptance_probes.py`](run_acceptance_probes.py) | Runs your protocol's questions through the real agent and grades the answers |
| [`setup_workspace.py`](setup_workspace.py) | Lighter path: bootstrap a workspace from a template distro, no definition needed |
| [`readiness_report_template.md`](readiness_report_template.md) | What you hand over at the end |

Tests live in `tests/infrastructure/` alongside the rest of the suite, where
tests are grouped by product component and each declares one tier marker
(ADR-011).

## Quick start

Write a definition (copy the example), then dry run it — this validates
everything and writes nothing:

```bash
venv/bin/python workspace_setup/prepare_workspace.py distros/<workspace_id>/workspace_definition.yaml --dry-run
```

If the plan looks right, stage it for real:

```bash
venv/bin/python workspace_setup/prepare_workspace.py distros/<workspace_id>/workspace_definition.yaml
```

Then follow [`RUNBOOK.md`](RUNBOOK.md) from Step 5 for schema validation,
acceptance probes, and making the workspace live. A new workspace needs no
server restart.

## What it will refuse to do

These are not obstacles to route around — each one is there because the failure
it prevents is silent and expensive:

- **Stage an unsafe archive.** Absolute paths, `..` traversal, or a symlink
  escaping the archive root refuses the whole archive, including members you
  were not extracting.
- **Overwrite your edits.** A generated file whose content changed, or a staged
  data file whose hash differs, raises rather than being replaced. `--force` is
  the explicit override.
- **Leave half a workspace behind.** Every output is resolved and checked before
  anything is written, so a refusal changes nothing on disk.
- **Touch your durable state.** `knowledge_store.jsonl` and `sessions/` are
  never modified, even with `--force`.
- **Turn on Pollinate by itself.** Scheduled analysis over your data stays off
  unless your definition explicitly enables it with a full reviewed schedule.
- **Call a workspace ready on a guess.** Missing data, a missing schema, a
  declaration that does not match the observed file, an unready required tool,
  or an unproven `dynamic_analysis` tool all force `not_ready`.

## A note on tool status

When your definition says a tool is `dynamic_analysis` — meaning the server can
already do the job through `run_python` without packaging anything — that is
treated as a **claim, not a fact**. It stays unproven until an acceptance probe
that exercises it passes. Package a new tool only when the probes show you have
to.
