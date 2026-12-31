# Mycelium core package

## Architecture contracts

- **Workspace LLM credentials.** Never fall back to the shared server credential
  after a workspace declares its own (ADR-022). Keep credentials out of project
  files and tool results.
- **Workspace isolation.** Every stateful tool call carries `(workspace_id,
  user_id)`. Caches must not become the only copy of state or cross workspaces.
- **Authoritative memory.** Each workspace's `knowledge_store.jsonl` is the
  authority, and indexes are disposable. Publish through the store's APIs.
  Preserve `source_user`, `derived_from` and exact source versions.
- **Bounded execution.** Heavy work must not consume lightweight capacity.
  Keep tool arguments and results out of timing logs.
- **Model and capability boundaries.** All LLM calls go through
  `src/opal/core_utils.py`. Specialist capabilities stay within their declared
  audience.
- **Schema-driven analysis.** Never hardcode column indices. Read them from the
  inferred schema. A confirmed file read plan applies only to the exact content
  hash it was confirmed for.
- **Worker-owned execution.** Only the background worker drains queues.
  Germinate journals decisions before anyone is contacted or work starts.
  In active mode with Signal enabled, `planning_effects.py` carries out authorized
  mandatory requests, then Signal routes optional updates. Work must be safe to
  replay, and one workspace's failure must not stop another.
- **Prepared delivery.** Session startup and later pulls show prepared findings
  without an LLM call or a Knowledge Store rewrite, with at most one inbox message
  in full. Advance receipts only for items actually shown.
- **Viewer-scoped context.** Summaries and presented results keep revised wording,
  staleness, `pending_review`, qualifications and attribution. Private or revoked
  evidence must not leak through derived text, history, counts, cached prompts or
  exports.
- **Scientific model.** Inferred additions carry `pending_review`. Renames and
  drops require approval applied by the worker.
- **Session persistence.** Write each turn to the session log immediately, with
  complete tool arguments and results.
- **Scientific provenance.** Distinguish observations, interpretations and
  model-generated hypotheses, and curated from inferred evidence. An association
  does not establish a mechanism, and repeated material from one origin is not
  independent corroboration.
- **Workspace recovery.** Copy all required state when staging or restoring a
  workspace, including authoritative records, session logs, inboxes and model,
  authoring and transport receipts.

## Module Reference

Keep imports directed from orchestration through reasoning and analysis to
infrastructure. Avoid circular dependencies.

### Credentials and usage

Enter `workspace_llm_scope` in each new thread that works for a workspace,
including tool execution, background work and intent review. Development and
setup tools such as `scripts/ask.py`, `scripts/investigate.py`, simulated sessions
and acceptance probes use `server_llm_scope` for the server's own work.

Record usage through `_record_call_usage`, including retries and final synthesis.
Keep the caller from `llm_call` or `agent_loop` so the charge is attributed to
the original caller. A failed ledger write must never interrupt a model call.
`scripts/usage_report.py` reads the shared `{data_root}/usage/llm_usage.jsonl`.

### Workspace and memory

Validate workspace IDs with `validate_workspace_id` before resolving paths.
IDs can include subdirectories. Bind each workspace's tool executors to its
own store. Treat shared data and schema inputs as read-only.

Build Project Memory from one visible snapshot. Bound the latest Pollinate
thread versions separately so they cannot displace ordinary records. Resolve
`ctx:<entry_id>` against the same store. Return the same result for a missing
entry and one the viewer cannot see. Authorize notebook access separately.

Routing and Germinate must use the same explicit, shared `#note` records from
`KnowledgeStore.person_notes` when building recipient contexts.

### Analysis

Keep a separate schema and purpose for each workbook sheet. The agent chooses
by scientific intent. The executor validates an explicit choice and raises
`SheetResolutionError` if the constraints leave an ambiguous choice (ADR-009).
Analysis must reuse the header plan recorded during ingestion.

Keep analysis capture and session logging together in `wrap_for_session`.
Snapshot inputs before execution and check them again before publication.
If the inputs changed, flag the observation and exclude it from Pollinate.

### Sessions and investigations

Use the session clock for all log timestamps. Keep active sessions in memory.
Close any previous session before starting its replacement. On idle, close or
replacement, dispatch intent review asynchronously when a user transcript exists.
Keep explicit tags distinct from inferred questions. Never present a queued
`background_task` as a scientific finding.

Attribute an explicit finding to the reader (`requested_by`, otherwise the
consumer) and set `system_generated=True` without `pending_review`. For an
inferred scope or one without a reader, keep `source_user="system"` and set
`pending_review=True` and `derived_from_user` (ADR-008). Deliver to the consumer.
For planned jobs, preserve the requester and beneficiary separately.

Pull prepared updates at session start or the first user turn of an auto-started
session. Pull again on a user turn at least `SITTING_GAP` after the last pull
or user turn, whichever came later. Host turns never pull or reset that interval.
Withhold obsolete guidance and warn about pending review. Preserve contributor
attribution. In the unified session log, keep each investigation cursor's
timestamp and entry ID along with the exact inbox `surfaced_delivery_ids`.
A bounded pull must leave unseen items available.

## Generated workspace instructions

`src/project_instructions.md` and distro-specific instruction files are generated
from `src/project_instructions.md.j2`. Use
`scripts/render_project_instructions.py`. Only workspace and user IDs are
substituted. Discover project context through workspace files, schemas and
memory rather than embedding pilot datasets in generated instructions.
