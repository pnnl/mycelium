# Mycelium

Mycelium is a shared scientific assistant for research teams. Read users, datasets
and conditions from each workspace's configuration. Use Mycelium in prose and
`mycelium` for new identifiers. Preserve existing `opal` paths and names.
Follow `TEAM.md` for this deployment. Before committing, ask for the issue number
if the user hasn't supplied it.

## Justify every addition

For each addition to code, tests, documentation or instructions, ask what
would be lost if it were removed. Which behavior, guarantee, decision or
measurable outcome would suffer? If you cannot identify a meaningful loss,
leave it out.

Every addition costs someone time to read, verify and maintain. It also
consumes resources and creates another opportunity for error.

## Writing style

In all prose, including chat, documents, commits and comments, write in plain
language with established terms and complete sentences. Do not invent jargon or
compound labels, and avoid forced metaphors ("load-bearing", "the lever", "the
seam"), rhetorical contrasts ("not X, but Y"), announced candor ("the honest
answer"), punchy fragments and canned transitions. State each point once,
directly, and stop. Do not narrate your own helpfulness.

## Skills

Open the matching skill before starting a listed task. For a factual lookup
on the same topic, go directly to the source.

| Task | Skill |
| --- | --- |
| Plan a change that alters an architecture contract or acceptance claim, or that several agents share | `plan-substantial-change` |
| Review a change or decide whether it is ready to merge; Pollinate, Germinate and Signal changes need an extra reviewer | `review-mycelium-change` |
| Choose, run, write or report tests and LLM evals | `run-tests-and-evals` |
| Create a workspace on a running server, from a protocol or a copy | `workspace-setup` |
| Set up a new, independent Mycelium server | `server-setup` |
| Walk through a component, or prepare its checklist or Fable prompt (team copy only) | `component-walkthrough` |
| Publish a new public version to GitHub (team copy only) | `public-sync` |

## Checkout and worktree policy

- Work in the owner's primary checkout, `~/git/opal` (on another host, the one
  its owner selected). Create a worktree only when the user requests one or
  agrees to a specific need, and keep it when work returns to the primary checkout.
- State the absolute directory and branch when starting code work, and announce
  any change of either.
- Working on a feature branch does not authorize merging into `main`.
- Before switching branches or moving work, copy aside any untracked or ignored
  file the target would replace, and verify the copy. Leave unrelated research
  data and other active work in place.

## Configuration and operations

Workspace configurations live in `distros/{workspace_id}/project.yaml`, with the
root configuration as fallback. Resolve input, schema and store paths through it.

Run the Mac development server with `scripts/opalctl start`. EC2 production uses
`sudo systemctl {status,start,stop,restart} opal-server`; see `deploy/README.md`.
Never run both against the same server or port.

Read `src/opal/AGENTS.md` before planning, reviewing or editing code.
Also read it before editing any file under `src/`, project instructions in
`distros/` or their renderer.

## Testing

- Activate `venv` first. Never print credentials.
- Run the full gate (`pytest`, no LLM calls) for changes that can affect runtime
  behavior, test collection or shared configuration. For documentation or agent
  instructions alone, run the relevant checks and explain what you skipped.
- If the environment blocks a test, rerun only that test with the required access.
- Other tiers call real models or external systems. Do not run LLM evals without
  the user's authorization; a merge or documentation task does not give it.
- Do not present a scripted model reply as evidence of model behavior. Report
  passed, failed and skipped counts.

## Code style

Every file and function should make sense in one top-to-bottom pass, without
reconstructing intent from sibling files, old planning labels or clever expressions.

- Keep each function at one level of abstraction, with named intents in execution
  order. Extract a helper for a different intent or repeated logic, not for length.
- Avoid comprehensions or unpacking tricks that require decoding.
- Name files, folders, fixtures and probes for their behavior, not only by an
  issue, section or matrix number.
- Open a production module with its purpose, a short strategy and its public entry
  points. Give each entry point one or two lines on purpose and non-obvious
  obligations, side effects, exceptions or invariants, with no Args/Returns blocks.
- Write docstrings as complete prose with production concepts, not historical
  planning IDs. Private helpers need one only for a non-obvious design choice.
  Delete those that only expand a name.
