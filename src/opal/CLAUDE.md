# src/opal/ — Core Package

## Layer Architecture

```
Layer 4 (orchestration):  session_integration.py
Layer 3 (reasoning):      intent_review.py, background_investigator.py, pollinate.py
Layer 2 (analysis):       task_executor.py, data_sensemaker.py, analysis_capture.py
Layer 1 (infrastructure): core_utils.py, knowledge_store.py, project_memory.py,
                          context_retrieval.py, investigation_notebook.py,
                          project_config.py, workspace.py
```

Each layer only imports from layers below it. No circular dependencies.

## Module Reference

### Layer 1: Infrastructure

**core_utils.py** — All LLM access. Two patterns:
- `llm_call(task, system, parse_json)` — single-shot call, returns str or parsed dict
- `agent_loop(system_prompt, messages, tools, tool_executor, max_iterations)` — multi-turn tool-calling agent
- Every Bedrock call (all four `messages.create` sites — `llm_call`, the `agent_loop` loop, and final-synthesis + retry) funnels through the single sink `_record_call_usage(usage, reasoning_effort, caller)`, which updates the in-process counters (`_record_token_usage`) and appends one line to the process-global ledger `{data_root}/usage/llm_usage.jsonl` (`_append_usage_ledger`). The `caller` label is captured at the public boundary (`llm_call`/`agent_loop`) and threaded down, so loop spend is attributed to the greeter / background investigator / session runner, not the internal `_run_agent_iterations` helper. Telemetry only: a ledger write failure is swallowed so it can never break the call. Read it with `scripts/usage_report.py`. Process-global, not per-workspace (GitLab #84).
- Provider: Anthropic Claude via AWS Bedrock, or the Anthropic API with `OPAL_LLM_PROVIDER=anthropic`. No abstraction layer.
- `workspace_llm_scope(workspace_id, project_config)` binds a workspace's own credential (from `llm_credentials`) for every call in its context, and records `workspace_id` + credential name in the usage ledger. Entered by the MCP tool lanes, each background-worker workspace drain, and intent review; each new thread must enter it itself (ADR-022). Development and setup work (SessionRunner, acceptance probes, investigate.py, ask.py) enters `server_llm_scope` instead, which uses the shared credential even when `auth.require_workspace_credential` is true.

**llm_credentials.py** — A workspace's own LLM credential. Validates the project.yaml `llm` reference (`validate_declaration`) and reads the key from `<OPAL_CREDENTIALS_DIR>/<name>.env`, refusing files other accounts can read (`resolve_workspace_llm`). No internal dependencies.

**knowledge_store.py** — Append-only JSONL store.
- `Entry`: entry_id (UUID), entry_type, content, source_user, derived_from (list of entry_ids), timestamp, metadata, stale/stale_reason
- `KnowledgeStore`: write_entry, read_entries (with filters), get_entry, get_visible_entry, flag_stale, read_entries_by_metadata
- Valid entry types: dataset, observation, interpretation, hypothesis, finding, open_question, recommendation, task, background_task, relationship, thread
- derived_from IDs validated at write time (referential integrity)

**project_memory.py** — Bounded Project Memory routing projection.
- `build_project_memory_view` reads one viewer-scoped authoritative snapshot and returns current non-stale routing records plus a separately bounded latest-Pollinate-thread frontier, all keyed by `ctx:<entry_id>`.
- Private, bookkeeping, auto-captured analysis, and Pollinate-origin questions are excluded.
- The response carries counts and a truncation flag; no routing sidecar or backfill exists.
- Summary and context-key helpers are shared with `context_retrieval.py`.

**context_retrieval.py** — Read-only Project Memory context resolution.
- `get_context(store, user_id, context_id, include_provenance=False)` accepts a raw UUID or `ctx:` key.
- Returns the complete visible root by default. Direct parents and children are added only when provenance is explicitly requested.
- Missing and peer-private roots share one `not_found` response; malformed keys return `invalid_context_id`.
- No recursive traversal, notebook reads, LLM calls, surfacing updates, or other mutations.

**investigation_notebook.py** — Read-only stored notebook evidence retrieval.
- `read_investigation_notebook(workspace_root, notebook_path, cells)` returns the thin TOC, strict selected cells, or explicit full notebook.
- Rejects absolute, parent-segment, and symlink escape paths before reading; errors never expose host paths.
- Cell selectors reject malformed, negative, duplicate, and out-of-range indices.
- Performs no notebook execution, editing, entry mutation, or surfacing update.

**project_config.py** — Loads `project.yaml`.
- `ProjectConfig`: user personas, paths (`data_dir`, `schemas_dir`, `data_root`), conditions, timepoints.

**workspace.py** — Per-tenant routing for stateful state.
- `WorkspaceContext`: one workspace's `KnowledgeStore`, `SessionManager`, `sessions_dir`, `root`. Built lazily.
- `WorkspaceRegistry`: cache of live contexts keyed by `workspace_id`. Takes a `build_tool_executors(store)` factory so each workspace gets tool closures bound to its own store.
- `validate_workspace_id`: fails loudly on bad ids (`..`, absolute paths, empty, weird chars). Allows `/` for categorization (`sim/foo_20260422`).
- Filesystem layout: `{data_root}/{workspace_id}/{knowledge_store.jsonl, sessions/, events-orphaned.jsonl}`. `data/` and `schemas/` stay global read-only inputs.

### Layer 2: Analysis

**data_sensemaker.py** — Schema inference. LLM-driven, single-mode:
- Reads CSV/XLSX (no forced index column). Sends column names + a few sample values per column to the model. Model returns per-column role (`feature_id` / `sample_value` / `annotation`), the `feature_id_column`, conditions/timepoints inferred from sample column names, and `data_type`.
- **Multi-sheet xlsx**: every sheet gets its own classified entry in `schema["sheets"][]`. After classification, one additional LLM call (`_infer_sheet_purposes`) produces a one-line `purpose` per sheet — what differentiates it from siblings (comparison axis, canonical role, metadata-only). Skipped for single-sheet files. `purpose` is what the agent uses to map user intent → correct sheet.
- `ingest_file(file_path)` → writes `schema__{name}.json` with `confirmed=False` (drafts; owner confirms via `confirm_schema` MCP tool).
- Fails loudly via `core_utils.llm_call` if Bedrock creds missing — no fallback, no structural-only mode.
- Schema is the contract between ingestion and all analysis tools. See ADR-009 for the multi-sheet design.

**task_executor.py** — Statistical computations. All schema-driven.
- `load_matrix_with_metadata(file_path, sheet=None, schema_dir, conditions=None, timepoints_required=False)` — reads file + schema; routes through `_resolve_sheet` for multi-sheet files. Returns (data_matrix, sample_meta).
- `_resolve_sheet(schema, *, sheet=None, conditions=None, timepoints_required=False, require_samples=True)` — picks the one sheet that matches. Single ok sheet → use it; constraint-disambiguated → use it; explicit `sheet=` → use it but validate constraints against it; otherwise raise `SheetResolutionError` carrying candidate sheet names + each candidate's conditions/timepoints. **Does not call the LLM** — sheet picking by intent is the chat agent's job (see ADR-009).
- `differential_abundance(a, b, sheet=None)` — passes `conditions=(a, b)` to the resolver.
- `pca_analysis(sheet=None)` — sheet-agnostic; on multi-sheet files the agent must specify `sheet=`.
- `pathway_enrichment(sheet=None)` — `require_samples=False` accepts annotation-only sheets.
- `cross_omics_correlation(sheet_a=None, sheet_b=None)` — resolver runs per input file.
- `temporal_clustering(condition, sheet=None)` — passes `conditions=(condition,)` and `timepoints_required=True`.

**analysis_capture.py** — Auto-persist wrapper for analysis tools.
- Primitives only (`build_analysis_metadata`, `find_duplicate`, `is_analysis_tool`). The wrapping happens in `opal.tool_executors.wrap_for_session` (auto-capture + session log in one pass).
- Deduplication: skips write if same (analysis_type, input_params) already exists and not stale
- Only wraps the 5 analysis tools, not store/session tools

### Layer 3: Reasoning

**intent_review.py** — Single-LLM-call session-close analysis.
- `review_user_intent(transcript, prior_open_statements, user_id, session_id, store)` — one LLM call producing four arrays in one shot:
    - `new_statements`   — explicit user-tagged turns (exactly #idea, #question, #result, #note, #share) → Statement-like entries.
    - `resolutions`      — prior open Statements this session addressed → metadata flip on the resolved entry.
    - `implicit_intents` — untagged operationalizable problems → open_question entries.
    - `task_scopes`      — TaskScope-shaped follow-ups → `background_task` entries with `pending_investigation=true` (these are operational queue rows, not durable scientific outputs).
- Fails loudly on malformed LLM output. No fallback dummies.

**background_investigator.py** — Overnight execution.
- `TaskScope` dataclass lives here (consumer owns the type).
- `BackgroundInvestigator.investigate(scope)` — runs agent_loop with analysis+store tools.
- LLM sees intermediate results, decides what to run next (adaptive, not rigid).
- Writes findings as "finding" entries with source_user="system".

**session_updates.py** — Prepared session delivery.
- `select_session_updates(entries, user_id, since)` consumes one viewer-scoped Knowledge Store snapshot.
- Availability is driven by investigation lifecycle fields and explicit `metadata.delivery`; no provenance traversal or Pollinate sidecar read occurs.
- `render_session_briefing` is deterministic and attributes Pollinate contributors carried in output metadata.
- Explicit pulls persist a per-kind timestamp plus entry-id cursor in the unified session log. Bounded pulls cannot discard unseen lower-priority or same-timestamp work, and auto-started capture sessions do not advance delivery.
- Pending-review outputs are surfaced first with a warning. Stale, private, wrong-recipient, revoked, malformed, and pre-cursor entries are rejected in code.

### Layer 4: Orchestration

**session_integration.py** — Wires everything together.
- `SessionTurn`, `SessionLifecycle` — in-memory turn accumulator + finalize (writes session_end event). Lightweight; no LLM here.
- `SessionFileWriter` — real-time JSONL per-session log in `store/sessions/{user_id}/`. Writes session_start, turn (user/assistant), tool_call (full args + full result — no truncation), and session_end events in time order.
- `SessionManager` — start_session, record_*_turn, log_tool_call, mark_idle, end_session. Active state is process-local and reconstructable from the authoritative session logs; there is no `active_sessions.json`. `start_session` cascade-finalizes any prior process-local session, registers the new log immediately, reads the store once, and renders prepared updates without an LLM. Cascade-finalize, mark_idle, and end_session dispatch `intent_review.review_user_intent` asynchronously when a user transcript exists.

## Session Lifecycle Pipeline

```
record_*_turn:
  - if no active session, auto-start one and write session_start to its JSONL log
  - append to in-memory SessionLifecycle and SessionFileWriter JSONL

mark_idle (Claude calls when user steps away briefly):
  - append a session_idle event
  - dispatch intent review async

end_session (Claude calls when user is leaving the thread):
  - finalize() — write session_end event, clear in-memory + active map
  - dispatch intent review async

start_session (new chat):
  - cascade-finalize any prior active session for this user (write session_end, dispatch async review)
  - mint and register a new session log immediately
  - read one viewer-scoped store snapshot and render prepared updates deterministically

intent review (async background thread):
  - review_user_intent → writes new_statements, flips resolutions, writes implicit_intents,
    writes task_scopes as background_task w/ pending_investigation=true

BackgroundWorker:
  - wakes when a background_task is appended and remains the sole queue consumer
  - BackgroundInvestigator writes findings and explicit delivery metadata
  - Pollinate writes durable recipient candidates; its sidecars remain internal
```

## Provenance Model

Every knowledge store entry has:
- `source_user`: who created it ("jeff", "lummy", "system")
- `derived_from`: list of entry_ids this was derived from (DAG of dependencies)
- `stale` + `stale_reason`: soft-delete with causality (why it became stale)

This allows tracing any finding back to its source data, through the analysis chain, to the user who initiated it.
