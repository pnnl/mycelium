# Mycelium

AI data scientist for research teams. MCP server that gives Claude persistent project memory, statistical analysis tools, background investigations, and session lifecycle management, shared across the researchers in each workspace.

## Module Map

```
                              server.py
                                 |
                         tool_runtime.py
                  (bounded async request lanes)
                                 |
                        session_integration.py
                        SessionManager orchestrates:
                      /          |            \
          session_updates   intent_review   background_worker
          (deterministic    (one close-time  (investigator +
           prepared pull)    LLM call)        Pollinate drains)
                      \          |            /
                       core_utils.py (all LLM calls)
                              |
             +-----------+----+----+-----------+
             |           |         |           |
       knowledge_store  task_executor  data_sensemaker  analysis_capture
       (append-only     (PCA, diff,   (schema          (auto-persist
        JSONL store)     enrichment)   inference)        observations)
```

Dependencies flow downward. `knowledge_store`, `task_executor`, `data_sensemaker`, and `project_config` have zero internal dependencies.

## Key Invariants

- **Multi-tenant workspaces**: every stateful tool call carries `(workspace_id, user_id)`. `workspace_id` is the tenant axis (prod, demo, test, sim runs); `user_id` is the person inside that tenant. The server process is stateless across requests — `WorkspaceRegistry` caches per-workspace state lazily but nothing persists in memory that isn't reconstructable from disk. See `src/opal/workspace.py`.
- **Bounded request scheduling**: every public FastMCP tool is async at the wire boundary and delegates its synchronous implementation to an explicit lightweight, long-running, CPU-heavy, or agentic worker lane. Saturation in one heavy lane cannot consume lightweight capacity. Timing telemetry contains operational identity and durations only, never tool arguments or results. See `src/opal/tool_runtime.py`.
- **Background worker owns queue execution**: `BackgroundWorker` runs as a daemon thread inside the MCP server process, wakes immediately when a `background_task` is appended, and retains periodic scans for recovery and scheduling. It claims investigations through `pending → executing → completed|failed`, dispatches bounded Pollinate work, and drains different workspaces concurrently. `session_start` never executes queue work.
- **Knowledge Store is authoritative**: `{data_root}/{workspace_id}/knowledge_store.jsonl` is the single source of truth per workspace. New entries append. Staleness, lifecycle metadata, and attribution corrections use narrow atomic whole-file rewrites; entry content and identity never change. Every entry has `source_user` and `derived_from` for provenance.
- **Project Memory projection**: `get_project_memory` computes a bounded, viewer-scoped routing snapshot directly from the authoritative Knowledge Store. Each current non-stale record carries timestamp, entry type, a bounded summary, `pending_review`, and `ctx:<entry_id>`; `get_context()` resolves selected keys to full content and optional provenance. There is no `project_memory.jsonl` sidecar or backfill step.
- **Schema-driven analysis**: No hardcoded column indices. `data_sensemaker` generates schema JSON; all analysis tools read via schema. Schema is the contract. For multi-sheet xlsx, every sheet appears in `schema["sheets"][]` with a per-sheet `purpose` describing how it differs from siblings; `task_executor._resolve_sheet` picks the active sheet at call time using constraints from the analysis args (conditions, timepoints) or an explicit `sheet=` override. See ADR-009.
- **Capability boundary**: `capability_registry.py` owns MCP, investigator, and read-only-chat membership. The public surface is the cross-domain kernel plus direct one-step schema/PCA/differential/correlation/temporal analysis and `run_investigation`; enrichment, annotation search, pathway graphs, BioCyc, and raw Python are workspace-selected specialist capabilities available only inside the investigator.
- **Prepared delivery**: completed investigations publish delivery metadata in the Knowledge Store. Pollinate publishes material thread updates there and writes recipient-specific prepared items to per-user inbox JSONL. Explicit session starts read both sources deterministically and record only items actually shown in the unified log; auto-started capture sessions do not advance delivery.
- **Attribution rules**: system findings are objective. Peer-authored interpretations and Pollinate contributors are attributed by deterministic rendering rather than prompt discipline.
- **Real-time turn persistence**: Session turns are flushed to `store/sessions/{user_id}/` immediately, not batched at session end. Crash-safe.
- **Unified per-session log**: `store/sessions/{user_id}/{session_id}.jsonl` is the single source of truth for what happened in a session — session_start, user turns, every tool_call (full args + full untruncated result), assistant turns, session_end, all interleaved in time order. Use `scripts/session_view` to read it.
- **Hashtag commands**: Users can tag content via `tag_entry` tool — #share, #idea, #result, #question, #note. Creates typed entries or tags existing ones.
- **Foreground escalation**: `run_investigation(question)` runs `BackgroundInvestigator` for enrichment, provider-backed, pathway, raw-file, or multi-step work. The workspace selects its specialist packs, and the same engine handles implicit asynchronous tasks.
- **PathwaySeeker**: the investigator-only `pathway_summary`, `pathway_neighbors`, and `pathway_path` capabilities query a flat metabolic-network JSON graph (`{"nodes":[{"id","origin"}],"edges":[{"source","target","label"}]}`). `pathway_path` searches the curated graph first; if endpoints are disconnected, it can use the injected LLM seam to hypothesize bridges between existing nodes, score the answer, and return explicit curated-vs-hypothesized provenance. Inferred bridges are pending validation and never mutate the curated graph. Logic lives in [src/opal/pathway_seeker.py](src/opal/pathway_seeker.py).

## Data Flow

```
User (via Claude) → MCP tool call → task_executor runs analysis
                                   → analysis_capture auto-stores as "observation"
                                   → SessionManager.log_tool_call writes a
                                     tool_call event to the user's session file
                                   → result returned to Claude

session_start → Knowledge Store snapshot + unread inbox JSONL → deterministic prepared updates
session_record_turn → accumulate turns (in-memory + disk)
session_end → one intent review → append statements/scopes → worker wakes
```

## File Layout

```
src/
  server.py              MCP construction, web routes, and process lifecycle.
  run_server.py          Startup + optional ngrok tunnel.
  project_instructions.md  System prompt for Claude Chat; read by SessionRunner.
                         GENERATED — re-render with `scripts/render_project_instructions.py`.
                         Minimal: only workspace_id and user_id are templated.
                         Project context (datasets, conditions) is discovered at
                         runtime via workspace_files(op='list') / analyze_schema /
                         get_project_memory / search_findings.
  project_instructions.md.j2  Jinja2 template (workspace_id + user_id slots only).
  opal/
    core_utils.py        LLM access (Anthropic Claude via Bedrock or the Anthropic API), agent_loop,
                         workspace_llm_scope (bills a workspace's calls to its own credential)
    llm_credentials.py   A workspace's own LLM credential: validates the project.yaml
                         `llm` reference and reads the key from outside the repo (ADR-022).
    knowledge_store.py   Append-only JSONL store (Entry, KnowledgeStore)
    project_memory.py    Bounded read-time routing projection.
    context_retrieval.py Viewer-scoped Project Memory key resolution with
                         bounded one-hop provenance.
    investigation_notebook.py  Read-only, workspace-contained notebook TOC
                               and strict selected-cell retrieval.
    project_config.py    project.yaml loader
    capability_registry.py  Audience membership for MCP/background/chat tools.
    mcp_registration.py  Authoritative public wire bindings, adapters, and lanes.
    workspace.py         Per-tenant routing: WorkspaceContext + WorkspaceRegistry
    tool_runtime.py      Bounded FastMCP worker lanes and content-free timing.
    tool_executors.py    CAPABILITY_DEFINITIONS plus public/background/chat
                         projections, executors, and session wrappers.
    data_sensemaker.py   Schema inference: structural (always) + semantic (LLM, default)
    task_executor.py     Statistical tools (differential, PCA, enrichment, correlation, temporal)
    analysis_capture.py  Auto-persist analysis results, deduplication
    session_updates.py   Prepared-update selection and deterministic rendering.
    pollinate.py         Scheduled frontier locking, queueing, dispatch, and circuit state.
    pollinate_batch.py   Batch evidence-to-thread synthesis, ranking, persistence, and rebuild.
    pollinate_delivery.py  Recipient selection and prepared activation-message policy.
    pollinate_batch_runtime.py  Two-call batch-to-inbox orchestration.
    inbox.py             Recipient inbox persistence and session-log-derived unread state.
    intent_review.py     One-call session-close extraction and task scoping.
    background_investigator.py  LLM-driven adaptive background execution
    session_integration.py  SessionManager, SessionLifecycle, SessionFileWriter
                            (SessionFileWriter also records tool_call events —
                             one unified log per session, no separate audit file)

distros/                 Per-workspace project configs. Folder name == workspace_id.
  <workspace_id>/
    project.yaml         Loaded lazily by WorkspaceRegistry.get(workspace_id).
                         If missing, registry falls back to root project.yaml.
    project_instructions_<user>.md  Paste-ready (both ids baked); generated by
                                    scripts/render_project_instructions.py.

store/                   Root for per-workspace data (paths.data_root in project.yaml).
  prod/                    Production workspace (real Jeff + Lummy).
    knowledge_store.jsonl  Shared project memory (all entry types) for this workspace.
    sessions/{user_id}/    Unified per-session log: session_start, user/assistant
                           turns, every tool_call (full args + result), session_end.
                           One JSONL per session.
    events-orphaned.jsonl  Fallback for tool_calls that arrive with no active
                           session (should stay empty; grows = bug).
  demo-*/, test-*/         Other workspaces (demos, Claude Chat test projects).
  sim/{name}_{ts}/         Per-run sprint simulation workspaces.

data/<workspace_id>/     Per-workspace input files. Resolved by WorkspaceContext.data_dir.
schemas/<workspace_id>/  Per-workspace schemas (auto-created). schema__*.json land here.
project.yaml             Root config: server-wide settings (auth, background
                         worker) and the generic fallback for a workspace with
                         no distro. Holds no project information; study
                         settings belong in distros/<workspace_id>/project.yaml.

simulator/
  user_agent.py          LLM-driven simulated researcher (persona + memory)
  network.py             Heartbeat-based multi-user session orchestrator
  graders.py             Per-thread and per-sprint evaluation metrics
  test_simulator.py      Tests for simulator infrastructure
  configs/               User agent configs (jeff.yaml, lummy.yaml, simulation.yaml)

scripts/
  opalctl                Start/status/stop MCP server in background
                         (nohup+setsid; PID file; kills ngrok child on stop).
                         Use for Mac dev or ad-hoc EC2 testing.
  migrate_to_workspaces.py  One-time migration: moves pre-workspace store/
                         layout into store/prod/. Idempotent; refuses to
                         clobber existing store/prod/ items.
  setup_workspace.py     Bootstrap a new workspace from the root project.yaml
                         (default, minus its server-wide sections) or from an
                         existing distro via --template. Creates
                         distros/<ws>/project.yaml (workspace_id set) + per-user
                         instructions once users exist, plus store/<ws>/,
                         data/<ws>/, schemas/<ws>/. Run
                         `python workspace_setup/setup_workspace.py <ws> [--template <distro>]`.
                         Data ingestion, schema inference, and entry pre-seeding
                         remain manual follow-up steps. `workspace_layout` /
                         `ensure_layout` here are the single source of truth for
                         the four-directory contract.
  prepare_workspace.py   Deterministic half of the deployment runbook: consumes a
                         reviewed distros/<ws>/workspace_definition.yaml and
                         stages the workspace. Runs strict preflight-then-mutate
                         — every output (staged inputs, project.yaml, per-user
                         instructions) is resolved and conflict-checked before
                         anything is written, so a refusal leaves the workspace
                         untouched. Validates archive members (rejects absolute
                         paths, `..` traversal, escaping symlinks), generates
                         project.yaml from the definition, records
                         name/size/SHA-256 per input in
                         store/<ws>/readiness/manifest.json. `--dry-run` writes
                         nothing and prints full hashes; re-running an unchanged
                         definition is a no-op; a divergent generated file or a
                         stale instruction file for a removed user raises
                         ConflictError. Never touches knowledge_store.jsonl or
                         sessions/. Pollinate defaults to DISABLED — enabling it
                         requires a full reviewed schedule plus charter.
                         `check_readiness` compares each dataset's `expect`
                         block against the generated schema and blocks on
                         missing data, missing schema, expect mismatch, missing
                         instructions, a required tool that is not `ready`, or a
                         required `dynamic_analysis` tool whose probes have not
                         passed.
  run_acceptance_probes.py  Runs a definition's protocol probes through the real
                         SessionRunner, using the RUNTIME template
                         (src/project_instructions.md, placeholders intact) —
                         baked distro files are handoff artifacts and are
                         verified separately. Judged twice: deterministically on
                         `must_call_any` (a tool in the list must actually have
                         been called) and LLM-graded against the protocol
                         author's pass_criteria, with the rubric calibrated
                         first when the probe supplies `calibration` samples.
                         Evidence is scoped to the probe's own session_id, keeps
                         full tool events plus the session-log path, and every
                         run is preserved alongside a refreshed <probe_id>.json.
                         Spends real tokens; staging state only.
  investigate.py         Drive a single BackgroundInvestigator dynamic
                         workflow against an arbitrary question. Real
                         tool executors, real agent_loop. Artifacts land
                         under store/cli/investigate_<utc-ts>/ unless
                         --workspace overrides. Useful for stress-testing
                         multi-step chains (P4-P6 in the eval spec) and
                         poking at new TaskScopes ad hoc.
  ask.py                 Symmetric chat-tier consumer of what
                         investigate.py produces. Read-only access to a
                         workspace's findings + investigation notebooks
                         via the CHAT_TOOL_DEFS surface (get_project_memory,
                         search_findings, get_finding, get_context,
                         get_context_evidence). The agent searches first,
                         cites by context_id +
                         notebook_path, and drills into specific cells
                         on demand. Bounded budget: max_iterations=8,
                         reasoning='medium' for chat latency.
  usage_report.py        Read-only report over the process-global LLM usage
                         ledger ({data_root}/usage/llm_usage.jsonl, written by
                         core_utils._append_usage_ledger on every Bedrock call).
                         --since <ts> bounds the window (the "reset"); --by-day
                         groups by date, default groups by reasoning effort +
                         caller. Counts Mycelium's own server-side calls only, not
                         researchers' Claude Chat tokens. No creds needed.
  store_credential.py    Stores a workspace's own LLM key on the server that
                         serves it: reads the key from a hidden prompt, writes
                         <credentials dir>/<name>.env at mode 600, reads it back
                         the way the server will, and never prints it. The
                         operator runs it; agents never handle the key.

deploy/
  opal-server.service    systemd unit for Amazon Linux EC2 at /home/ec2-user/opal.
  README.md              Install + day-to-day operations on EC2.

```

## Running the server

- **Mac / dev** — `scripts/opalctl start` (survives terminal close).
- **EC2 prod** — systemd: `sudo systemctl {status,start,stop,restart} opal-server`.
  First-time install: see `deploy/README.md`. Do **not** run opalctl and
  systemd simultaneously on the same box — they'll fight for port 8766.

## Testing

Four tiers (configured in `pyproject.toml`):

```bash
source venv/bin/activate

# Gate (default) — every commit. No LLM, fast, free.
pytest

# Regression — pre-deploy LLM evals; release gate.
pytest -m regression

# Extended — non-blocking exploratory and instability probes.
# Failures here are informational, not release-blocking.
pytest -m extended

# Benchmark — distributional metrics over N runs; nightly + paper figures.
pytest -m benchmark

# Release-gate run (gate + regression, no extended noise, no slow distributions):
pytest -m "gate or regression"
```

**Every test must declare exactly one tier marker** via
`pytestmark = pytest.mark.<tier>` (file-level) or `@pytest.mark.<tier>`
(per-function). A collection hook in the root `conftest.py` errors out at
collection time if any test is untagged — new tests can't silently slip
into the gate by accident.

**What lives where:**

- `tests/components/<component>/` — pass/fail tests per matrix component
  (data_ingest, background_executor, intent_extraction, context_graph_creation,
  context_graph_evolution, cross_user, pollination, retrieval, greeter,
  application). Hosts the gate / regression / extended / benchmark tiers,
  distinguished by `@pytest.mark.<tier>` markers — one tier per test.
- `tests/infrastructure/` — platform-level tests not mapped to a matrix
  component: workspace bootstrap, pathway primitive, federation prep, Bedrock
  smoke, scenario loader.
- `evals/` — scenario-backed real-agent integration evals plus shared grading
  and fixture infrastructure. Test files here explicitly declare regression,
  extended, or benchmark just like files under `tests/`.

Shared infrastructure (used by both trees):

- `evals/scenarios/` — Scenario fixtures. Workspace snapshots
  (`scenario_<name>/` with `workspace.yaml`, `knowledge_store.jsonl`, `seed.py`,
  `junctions.yaml`) are the primary form; loaded via
  `load_scenario_workspace(name, tmp_path)`. Conversation-script JSON for
  regression/multi_user/multi_session tests lives under axis-named subdirs.
  See ADR-010.
- `evals/rubric_grader.py` — reusable 0/1/2 LLM grader for rubric-style evals.
- `evals/conftest.py` — `grade` / `assert_all_pass` / `skip_no_llm` helpers
  (imported by application-tier evals).
- `evals/session_runner.py` — production agent-loop wrapper used by workflow
  evals.

The release gate is `pytest -m "gate or regression"`. Extended and benchmark
results are reported separately and do not block release.

### LLM-backed contracts

When a production contract depends on an LLM call, the test or eval that
claims that contract must exercise the real LLM path. Do not monkeypatch or
bypass the LLM with a deterministic payload and then treat the result as
evidence that the end-to-end behavior works. Pure deterministic tests are
fine only when they are explicitly scoped to non-LLM helper logic or to a
separated post-LLM contract; any mocked-LLM test must say what it does not
prove.

## Naming: no ID soup

Directories, fixtures, files, and identifiers are named for the behavior they
carry, never for a numeric or matrix coordinate. A reader should know what a
thing is from its name without a lookup table.

- Benchmark scenario fixtures are `scenario__{semantic_name}` —
  `scenario__novel_discovery`, `scenario__mechanism_synthesis`,
  `scenario__experiment_design`, `scenario__belief_maintenance`. Never
  `scenario_3_3` or any section number.
- Probe ids name the behavior and variant: `novel_discovery__chain`,
  `mechanism_synthesis__distractor_guard`. Never `p33_*`.
- Section numbers (docx §3.3, matrix coordinates) are fine in prose to point at
  a location, but must not leak into a name on disk or an identifier in code.

## Linear Readability

This is the load-bearing principle. Every file, every function, every test
should read **top-to-bottom in a single linear pass** and leave the reader
understanding what is happening without needing to:

- jump to other files,
- jump to other functions in the same file,
- re-read earlier blocks to reinterpret later ones,
- decode clever comprehensions or one-liners,
- mentally separate diagnostic plumbing from the actual logic.

A reader should be able to start at line 1, read down, and stop reading
the moment they have enough understanding for their task.

### Function body shape

A function body should read as a sequence of named intents, one per line
or one per small block, in execution order. If a block of inline code is
doing something other than the function's headline intent (formatting
diagnostic output, building a complex argument, normalizing a result),
push it into a named helper.

Anti-patterns to watch for:

- Diagnostic `print` loops sharing indentation with the actual assertion
  or return — the assertion becomes hard to find.
- Comprehensions with embedded unpacking tricks (e.g.
  `for ok, msg in [result[field]]`) — clever but force the reader to stop
  and decode.
- A long final `pytest.fail(...)` or `raise ValueError(...)` whose
  f-string body is more lines than the assertion itself — move the
  formatting into a `_format_…` helper.
- Multiple unrelated computations interleaved in one function body —
  split into named helpers and let the top-level read be the story.

Test functions especially should read as a four-beat story:
**setup / skip-guard → action → report → assertion.** Each beat one or
two lines. If the assertion isn't the last visible thing, the body is
doing too much.

### When to extract a helper

Extract a helper when **any** of these is true:

- The block does something other than the function's headline intent.
- Naming the block would make the top-level read clearer than the inline
  code does.
- The same block appears in more than one function in the file.

Do not extract a helper just because a function is "long." Length is not
the trigger; **mixed levels of abstraction** is.

## File Docstrings

Every source file and test file should be self-explanatory on its own. A
reader should be able to open the file and quickly understand its purpose,
the strategy it uses, and where to start reading without consulting matrix
IDs, planning buckets, old chat context, or sibling docs.

For production modules, use this order:

1. **Purpose** — one sentence saying what the module produces or owns.
2. **Strategy** — two to four plain-language sentences explaining the approach.
3. **Entry points** — the main public functions/classes a reader should start with.
4. **Scope / operations** — optional short notes for credentials, runtime
   assumptions, or intentionally unsupported behavior.

For test files, use this tighter shape:

```python
"""Test contract: the production behavior this file is responsible for verifying.

How: the test setup and assertion strategy in plain language.
Out of scope: closely related behavior this file intentionally does not cover.
"""
```

Add a fourth line only when the file does something genuinely unusual
(spawns a server, hits an external sandbox, writes outside the workspace).
Do not restate the pytest tier marker or the credential-skip fixture there
— those are declared in code and the docstring copy will drift.

Test files may use only concepts from the associated production code they test.
Do not use matrix IDs, section IDs, bucket labels, historical planning terms, or
undefined shorthand in test docstrings. If a test needs to distinguish itself
from a sibling test, describe the boundary in product/code terms, not by pointing
to a planning label.

Rules for all docstrings:

- Start with purpose, not history. Open with the minimum essential information
  a reader needs to understand what is in the file; everything else is optional.
- Define terms inline before relying on them.
- Keep coverage claims numerically consistent with the assertions.
- Mention another file only to clarify scope, and say what behavior lives there.
- Remove run-command boilerplate unless the invocation is genuinely unusual.
- Do not restate in prose what the code already declares — pytest markers,
  skip fixtures, fixture behavior, and run commands all live in code. The
  docstring describes intent; the code declares mechanics.

### Function docstrings

Same principle, applied tighter: **add a docstring only when the name and
signature leave a question unanswered. Then answer exactly that question,
and stop.**

- Public entry points (module surface, anything used across modules) —
  one or two lines stating purpose plus any non-obvious contract callers
  must honor (side effects, raised exceptions, invariants). Skip Args/Returns
  blocks — the signature carries them.
- Private helpers — usually no docstring. A clear name plus typed signature
  is enough. Add a line only when the body makes a non-obvious design
  choice a reader cannot recover from reading it (e.g. "avoids per-column
  enumeration so wide files don't overflow output").
- Test functions — every test must explain itself to a reader sitting on
  the function, without that reader scrolling to the file header or
  reconstructing meaning from magic numbers in the body. The docstring
  states, in plain English, **what the test does and what makes it pass**.
  Magic numbers in assertions (`< 0.8`, `>= 0.5`, `/3`) are a tell that the
  explanation is still missing.
- If a docstring would only restate the function name in a longer
  sentence, delete it. But if the docstring states the *contract* —
  side effects, raised exceptions, the meaning of inputs, the assertion
  the body delivers — keep it even when it overlaps with the name.

### Docstring voice: prose, not labels

Docstrings should read as **complete sentences**, not as label-then-fragment
notes ("Pass criterion: strict per-file. Threshold: 0.8. …"). Labels with
colons turn a docstring into a form the reader has to fill in mentally
before they can read it. Write one paragraph that a human would say out
loud: "Pick one yarrowia file, run ingest_file on it, and check that the
schema correctly identifies its modality, conditions, and timepoints.
The test fails if any single one of those is wrong."

The file-header template (Test contract / How / Tests / Out of scope) is a
deliberate exception — those labels separate four distinct concerns at the
top of the file. Inside a function docstring, write prose. The reader is
already on the function; they don't need a second table of contents.

A docstring should also stand alone. A reader on the function should not
need to scroll to the file header to know what a referenced table, fixture,
or constant means. If the function uses `EXPECTED`, name what it is. If a
parametrized fixture controls the case, say so in the same breath.

## Entry Points

- **Production**: `python src/run_server.py` (MCP/SSE on port 8766, optional ngrok).
- **Sprint simulation**: `python scripts/run_sprint.py` (drives `SessionRunner`
  per simulated session, produces transcripts + grader outputs under a
  per-run workspace).
- **Single-shot dynamic investigation**: `python scripts/investigate.py "<question>"`
  spins up a fresh CLI workspace and runs `BackgroundInvestigator.investigate`
  on the question via the production agent_loop. Use to exercise multi-step
  chains (broadcast / cross-omics join / compose) without driving a full
  session lifecycle. Each investigation now writes a Jupyter notebook
  (`store/{ws}/notebooks/{task_id}.ipynb`) and stamps the resulting finding
  with `metadata.task_id` + `metadata.notebook_path` + `metadata.tool_chain`.
- **Chat-tier Q&A over a workspace**: `python scripts/ask.py --workspace <id> --user <user_id> "<question>"`
  runs the chat-tier agent (get_project_memory/search_findings → get_finding/get_context →
  get_context_evidence) against an existing workspace's findings + notebooks.
  Read-only. The agent's discipline is search-first; cite by context_id and
  notebook_path; drill into specific cells when asked.
- **One-shot query or REPL**: not currently shipped. If you need it, build a
  15-line driver around `opal.workspace.WorkspaceRegistry` + `evals.session_runner.SessionRunner`.
  A dedicated CLI was retired (previously `src/cli_harness.py`); its job is
  fully covered by SessionRunner, which both production and the simulator
  now share.

## Team rules

The team that runs this deployment keeps its own rules in `TEAM.md`:

@TEAM.md
