# Workspace Generation Protocol

This is the canonical runbook for taking a study protocol plus supplied datasets
and tools to a staged, evidence-backed workspace on a Mycelium server (the OPAL
codebase). Both Codex and Claude Code follow it. It assumes the server is
already running; setting one up is the server-setup skill. It covers three
situations that share the same machinery:

- **A new pilot.** A protocol document arrives describing a team, their data,
  their tools, and the questions the workspace must be able to answer.
- **A fresh campaign on existing data.** Participants need a clean memory state
  under a new `workspace_id` while the scientific inputs carry forward.
- **A copy of a workspace from another server.** Another Mycelium server
  already staged and validated the workspace, and this server needs the same
  one. See "Copying a workspace from another server" after Step 4.

The runbook is chat-client agnostic. Generated instruction files are often
pasted into Claude projects, but the workspace contract is the server's
`workspace_id`, `user_id`, distro config, data directory, schemas, and store.

## Actions that require human approval

Stop and ask before any of these. They are not implied by "prepare the
workspace."

- Overwriting an existing distro, `project.yaml`, or staged data file
  (`prepare_workspace.py --force`).
- Executing supplied code or installing dependencies, including a tool bundle.
- Uploading data anywhere, including cloud storage.
- Restarting the server, updating its code, or any other change to a running
  service.
- Any change to a cloud account. Read-only inventory is fine; mutation is not.
- Making an LLM call: acceptance probes and `scripts/ask.py` spend real tokens.
- Activating a pilot for real users.

## Directory Contract

Each workspace id maps to four places:

- `distros/<workspace_id>/` contains `workspace_definition.yaml` (the reviewed
  deployment input), `project.yaml` (generated runtime config), and the
  paste-ready `project_instructions_<user>.md` files.
- `data/<workspace_id>/` contains the input files visible to the server's tools.
- `schemas/<workspace_id>/` contains generated schema JSON. Runtime state,
  git-ignored.
- `store/<workspace_id>/` contains `knowledge_store.jsonl`, sessions,
  notebooks, active session state, tool logs, and `readiness/` evidence.
  Runtime state, git-ignored.

The server routes every stateful tool call by `workspace_id`.
`workspace_setup/setup_workspace.py::workspace_layout` is the single source of truth for
these paths; nothing else should hardcode them.

---

## Step 1 — Inspect the protocol and archives, read-only

Read the protocol document and list the members of any supplied archive without
extracting anything. `workspace_setup/prepare_workspace.py::inspect_archive` lists
members and refuses an archive containing an absolute path, a `..` traversal, or
a symlink escaping the archive root — an unsafe archive is a stop condition, not
something to route around.

Do not execute supplied code at this step. Do not install dependencies.

## Step 2 — Write the intake summary and name the unresolved decisions

Produce a short summary covering what the protocol establishes: scientific
background and objective, deliverables and deadline, participants and what each
one owns, the dataset inventory with its traps, the tools the team expects to
use, and the acceptance questions with their pass criteria.

State every ambiguity explicitly rather than resolving it silently. Typical
ones: placeholder participant identities, a dataset named in the protocol but
absent from the archive, a tool with no stated interface, and a pass criterion
that depends on a number the protocol does not supply.

## Step 3 — Get human confirmation

The operator confirms participant identities and roles, the objective, dataset
ownership, and which tools are genuinely required versus merely desirable. This
is a real gate: ambiguous identity, ownership, or objective is a stop condition.

The confirmed result is written as
`distros/<workspace_id>/workspace_definition.yaml`. That file is deployment
input consumed by deterministic code — it is not runtime configuration, and
nothing reads it at runtime. `project.yaml` remains the server's runtime
configuration and is generated from it.

The definition's top-level keys:

| Key | Purpose |
|---|---|
| `definition_version` | Currently `1`. Refused if it does not match. |
| `workspace` | `id`, `name`, `organism`, `objective`, structured `objectives` |
| `users` | Per-user role, expertise, `datasets` owned, goals. Copied into `project.yaml` |
| `conditions` / `timepoints` | Experimental axes |
| `datasets` | Per dataset: `file`, `description`, `expect` (checkable), `notes` (traps, prose) |
| `inputs` | Supplied files, archives (with an explicit member allowlist), and directories (staged with their folder layout; hidden files skipped, symlinks refused) |
| `tools` | Per tool: `interface`, `status`, `required`, `requirements`, `smoke`, `exercised_by` |
| `probes` | Per probe: `id`, `question`, `pass_criteria`, `must_call_any`, optional `calibration` |

`workspace.pollinate` is optional and **defaults to disabled**. Scheduled
cross-context analysis over a pilot's data is a reviewed decision, not a
deployment default. Enabling it requires `daily_at`, `timezone`, and non-empty
structured project objectives — there is no fallback schedule.

`workspace.llm` is optional. It names the LLM credential the team pays with for
the server's own calls in this workspace: intent review, investigations,
Pollinate, schema inference (ADR-022). It is a reference, never the key:

```yaml
workspace:
  llm:
    provider: anthropic          # or bedrock
    credential: my_team      # bedrock may add an optional region
```

The key itself goes in `<credentials dir>/<credential>.env`, outside the
repository (`OPAL_CREDENTIALS_DIR`, default `~/.config/mycelium/credentials/`
for the server's user), and only on the machine that serves the workspace. The
operator stores it there in their own terminal, as the server's user:

```bash
venv/bin/python scripts/store_credential.py <credential> --provider <anthropic|bedrock>
```

The script reads the key from a hidden prompt, writes it as
`ANTHROPIC_API_KEY=` or `AWS_BEARER_TOKEN_BEDROCK=` with mode `600` in a
mode-`700` folder, reads it back the way the server will, and never prints it;
`--replace` rotates an existing key. Never paste the value into the
definition, a commit, a chat, or a command sent with `aws ssm send-command`,
whose parameters stay in the SSM command history. Without `workspace.llm` the workspace uses
the server's shared credential, unless the root `project.yaml` sets
`auth.require_workspace_credential: true`. Acceptance probes always run on the
server's shared credential, whatever the workspace names.

A probe's optional `calibration` block supplies a `clear_fail` and a
`clear_pass` sample answer. When present, the harness proves the rubric scores
those 0 and 2 before grading the real reply. A probe without it is still
graded, but the evidence records `grader_calibrated: false` so a readiness
report cannot claim a verified grade.

A saved pass stops counting toward readiness when its calibration samples failed
to discriminate, when no required tool returned a usable result, or when the
probe's `question` or `must_call_any` has changed since the run. Rerun the probe,
after correcting its samples if calibration failed. A changed `pass_criteria`,
newly added calibration samples or restaged data is not detected: rerun the
probes after any of these.

`expect` is what deterministic code can check against a generated schema.
`notes` is prose for the agent to read; production code never branches on it.
Recording a trap in `notes` does not make it enforced.

`tools[].interface` is one of `existing_opal`, `mcp`, `cli`, `library_script`,
`api`, `unpackaged_computation`. `tools[].status` is one of `ready`,
`adapter_required`, `mcp_wrapper_required`, `dynamic_analysis`, `blocked`.
Record dependency and credential *requirements* by name only — never values.

Prefer the smallest integration that works: an existing server executor first,
then a stable CLI adapter, then an existing MCP as supplied, and a new MCP
wrapper only when genuinely necessary. A computation that is not packaged is
usually `dynamic_analysis` — the server runs it through `run_python`. Test that path
before concluding a tool needs to be built. If a genuinely required tool is
blocked, stop and open a focused integration issue rather than improvising a
generic framework.

## Step 4 — Create the workspace

Dry run first. It runs every validation and writes nothing:

```bash
venv/bin/python workspace_setup/prepare_workspace.py distros/<workspace_id>/workspace_definition.yaml --dry-run
```

Then prepare for real:

```bash
venv/bin/python workspace_setup/prepare_workspace.py distros/<workspace_id>/workspace_definition.yaml
```

This validates the workspace id and every archive member, creates the four
directories, generates `project.yaml`, stages approved inputs under
`data/<workspace_id>/`, renders and verifies one instruction file per user, and
writes `store/<workspace_id>/readiness/manifest.json` recording the relative
name, size, and SHA-256 of every input.

Re-running on an unchanged definition changes nothing. A generated file whose
content would change is refused with a conflict error rather than overwritten;
`--force` is the explicit override and still never touches
`knowledge_store.jsonl` or `sessions/`.

`workspace_setup/setup_workspace.py` remains the lighter path for bootstrapping a
workspace by copying a template distro, when there is no reviewed definition to
work from.

For a fresh campaign reusing existing inputs: put unchanged files in
`data/<workspace_id>/` as copies or symlinks, and copy schemas only for
unchanged inputs. A changed or newly added file must get a fresh schema from
`analyze_schema` rather than inheriting a stale one. Create a fresh
`store/<workspace_id>/knowledge_store.jsonl` and do not copy old sessions,
notebooks, tool logs, active session state, or prior findings. Seed only durable
campaign context — the objective, the data inventory, user-provided setup
guidance — as typed knowledge-store entries with clear provenance.

## Copying a workspace from another server

Use this in place of Steps 1–4 when another Mycelium server already staged and
validated the workspace. Steps 5 onward still apply: the copy is checked and
probed on this server as if it were new.

**What the source server's operator sends**, for workspace `<workspace_id>`:

| Path | Why |
|---|---|
| `distros/<workspace_id>/` | The reviewed definition with its probes, `project.yaml`, and the instruction files |
| `data/<workspace_id>/` | The staged inputs |
| `schemas/<workspace_id>/` | The generated schemas, so nothing is re-inferred |
| `store/<workspace_id>/readiness/manifest.json` | The name, size and SHA-256 of every staged input |
| `bundles/<bundle-id>/` | Only for a tool whose `requirements` name a bundle. Bundles are not in the repository; leave out the bundle's `.venv` and `.env` |

Nothing else from `store/<workspace_id>/` is sent: not `knowledge_store.jsonl`,
`sessions/`, notebooks, inboxes or logs. Those are the source team's memory and
conversations, and this server starts with an empty store. Send partner data
and partner bundles only to people the partner has authorized to receive them.

The workspace's LLM key is not sent either. `project.yaml` may name a
credential (`llm.credential`), but the key file stays on the source server and
is never copied, even when one owner runs both servers.

**On this server:**

1. Check the workspace id is unused: neither `distros/<workspace_id>/` nor
   `store/<workspace_id>/` may exist. Either one existing is a stop condition;
   choose another id with the operator rather than merging.
2. Put the folders in place, then check every staged input against the
   manifest:

   ```bash
   venv/bin/python - <workspace_id> <<'EOF'
   import hashlib, json, sys
   from pathlib import Path
   ws = sys.argv[1]
   manifest = json.loads(Path("store", ws, "readiness", "manifest.json").read_text())
   for item in manifest["inputs"]:
       path = Path("data", ws, item["relative_name"])
       ok = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
       print("ok " if ok else "BAD", item["relative_name"])
   EOF
   ```

   Any `BAD` line is a stop condition.
3. Check the users. The definition's `users`, `project.yaml` and the
   instruction files carry the source server's user ids. If the same people
   will use this server, keep them. If not, the operator supplies the new ids;
   change `users` in both `workspace_definition.yaml` and `project.yaml`,
   delete the old instruction files, and run
   `venv/bin/python scripts/render_project_instructions.py`, which writes one
   file per user for every distro. Do not re-run `prepare_workspace.py`: the
   definition's `inputs` point at the source server's original files, which
   are not here.
4. Settle who pays for the workspace's LLM calls on this server. Read
   `auth.require_workspace_credential` in this server's root `project.yaml`
   and the `llm` block in the copied `project.yaml`.
   - **The copy names a credential, and this server's team will pay with its
     own key:** keep the block. The operator stores this server's key under
     the same name, in their own shell, and you check it without an LLM call
     (see "Store the workspace's own credential" in Step 8):
     `venv/bin/python scripts/store_credential.py <credential> --provider <provider>`,
     then `venv/bin/python scripts/check_llm.py --workspace <workspace_id> --reachability-only`.
   - **The workspace will use this server's shared credential:** delete the
     `llm` block from both `workspace_definition.yaml` (`workspace.llm`) and
     `project.yaml`. Not allowed when `require_workspace_credential` is `true`.
   - **The copy names none, but this server requires one:** add the block to
     both files with the provider and this server's credential name, then
     store the key as in the first case.

   As with the users, do not re-run `prepare_workspace.py` to make this
   change.
5. Install each bundle, with approval:
   `venv/bin/python bundles/install.py --bundle <bundle-id>`. A bundle that
   calls an external service needs the operator's own account in its `.env`
   (`bundles/README.md` lists them); never copy the source server's.

Then continue with Step 5.

## Step 5 — Validate data, schemas, tools, and instructions

Confirm each declared dataset is present in its workspace, inspect it through
the supported reader, and generate or validate its schema. Compare the
protocol's declarations against what the schema actually shows — sheets,
headers, identifiers, conditions. Report every mismatch. Never silently
normalize a scientific distinction: if the protocol distinguishes two pathway
labels, or two opposing condition naming conventions, that distinction is the
finding.

`prepare_workspace.check_readiness` reports declared-versus-observed state and
reads the generated schemas to compare each dataset's `expect` block against
what was actually observed — declared sheets, conditions, identifier columns,
and column names. Anything declared but not present is a mismatch, reported
rather than normalized.

Everything below forces `not_ready`:

- a declared dataset not present in the workspace;
- a dataset with no generated schema (#100 makes a missing or ambiguous
  required schema a stop condition);
- an `expect` mismatch;
- a missing instruction file for a declared user;
- a required tool whose status is anything other than `ready` or
  `dynamic_analysis`;
- a required `dynamic_analysis` tool whose probes have not passed. Claiming
  the server can already do the job through `run_python` is a claim; the probe
  is what substantiates it;
- a `workspace.llm` credential that is not stored, is readable by other
  accounts, or lacks its provider's variable. Readiness reads it the way the
  server will, without a provider call. When staging runs on a machine other
  than the server, this blocker is expected, because the key is stored on the
  server during the release (Step 8). Record it in the readiness report as "to
  be stored on the target server"; never store the key on the staging machine
  to clear it. To prove the provider accepts a stored key, run
  `python scripts/check_llm.py --workspace <workspace_id>`, which makes one
  real, billed call; ask before running it.

`report.blockers()` returns every reason, phrased for the readiness report.

Verify visibility from the tool surface with `workspace_files(op='list')`. New
files show `has_schema=false` until analyzed.

## Step 6 — Run the acceptance probes

The probes need the server's LLM credentials in the environment: an Anthropic
API key with `OPAL_LLM_PROVIDER=anthropic`, or Bedrock credentials. Load the
server's `.env` into the shell first, without printing it. Each probe is a real,
billed LLM call, so ask the operator before running them.

```bash
set -a; . ./.env; set +a
venv/bin/python workspace_setup/run_acceptance_probes.py distros/<workspace_id>/workspace_definition.yaml
```

Each probe goes through the production `SessionRunner` and is judged twice. The
mechanical half is deterministic: at least one tool named in `must_call_any`
must actually have been called, so an answer produced from the model's own
knowledge cannot pass by being coincidentally correct. The scientific half is
LLM-graded against the protocol author's `pass_criteria`. Honest absence counts
as correct when the protocol says the data is missing.

Full evidence lands in `store/<workspace_id>/readiness/probes/<probe_id>.json`.

Run probes before researchers start using the workspace, or on a staging
copy, never against a live pilot's store: each probe writes a session into
`store/<workspace_id>/`.
A confidently wrong or fabricated answer is a stop condition.

Separately, certify the base collaborative substrate:

```bash
venv/bin/pytest -q tests/infrastructure/test_workspace_collaboration_smoke.py
```

That covers one user writing a workspace-scoped entry, a teammate retrieving it
with attribution, and an entry id from one workspace being unreachable from
another. It uses only the store and registry surface, so it stays valid
independent of the Project Memory work.

## Step 7 — Check the host, read-only

Find out how this server is kept running before reading anything: a systemd
service (`opal-server` with the shipped unit, Linux and WSL2) or `opalctl`
(macOS and ad-hoc runs). The server-setup skill's hand-off records which. Run
these on the host and paste the output into the readiness report verbatim:

```bash
systemctl status opal-server --no-pager --lines=20   # or: scripts/opalctl status
git rev-parse --short HEAD
git status --porcelain
df -h .
free -m                                              # macOS: vm_stat
du -sh store/* 2>/dev/null
cat store/opal-server.url
curl -sN -m 3 http://localhost:<port>/sse             # expect an `endpoint` event
journalctl -u opal-server --since "24 hours ago" -p err --no-pager | tail -40
                                                     # or: scripts/opalctl logs
```

The port is 8766 unless the owner chose another.

Do not assume a clean host. A dirty `git status`, a service that is not
running, an `/sse` that does not answer, errors in the recent log, or thin
memory or disk headroom is a stop condition — report it rather than going on.

## Step 8 — Make the workspace live

**A new workspace needs no restart.** The running server reads
`distros/<workspace_id>/project.yaml` the first time a tool call names that
workspace, so the staged workspace is live as soon as Steps 4–6 are done.

The exception is a workspace id this server already served before its distro
existed — for example a test call made with the id before staging. The server
cached that workspace with the root `project.yaml`; restarting it (with
approval) makes it read the distro. If `store/<workspace_id>/` held sessions
before Step 4, that happened.

**Store the workspace's own credential**, when its definition has
`workspace.llm` and the key is not on this server yet. Only the operator types
the key, in their own shell on the server (a terminal on it, SSH, or
`aws ssm start-session` on EC2), as the account the server runs as. Never pass
it through a chat or a remote-command tool that records its arguments, such as
`aws ssm send-command`:

```bash
venv/bin/python scripts/store_credential.py <credential> --provider <anthropic|bedrock>
```

Then confirm the server can read it, with no LLM call. This reads the key with
the same check readiness uses; its `OK` replaces the "to be stored on the
target server" note from Step 5 in the readiness report:

```bash
venv/bin/python scripts/check_llm.py --workspace <workspace_id> --reachability-only
```

The smoke test below runs on the server's shared credential, so it does not
prove the provider accepts the workspace's key. With approval, run the same
command without `--reachability-only`, which makes one real, billed call with
it.

**Updating the server's code** is needed only when the workspace depends on
code newer than the server runs, such as a bundle or tool added since the
server was installed. Compare `git rev-parse --short HEAD` from Step 7 with the
revision the workspace needs. If an update is needed, every step below changes
the host and needs explicit approval, one step at a time.

1. **Run the gates** on the revision being released:

   ```bash
   venv/bin/pytest -q \
     tests/infrastructure/test_setup_workspace.py \
     tests/infrastructure/test_prepare_workspace.py \
     tests/infrastructure/test_workspace_collaboration_smoke.py \
     tests/infrastructure/test_project_instructions_render.py \
     tests/infrastructure/test_share_scope.py \
     tests/infrastructure/test_tool_executors.py \
     tests/components/agentic_analysis/data_ingest/test_data_file_readability.py \
     tests/components/agentic_analysis/data_ingest/test_sheet_resolution.py
   venv/bin/pytest -q
   ```

2. **Snapshot** the runtime state and the current revision, and verify the
   archive. The revision is the rollback target:

   ```bash
   STAMP=$(date -u +%Y%m%dT%H%M%SZ)
   git rev-parse HEAD > ../mycelium-rollback-$STAMP.sha
   tar czf ../mycelium-store-$STAMP.tar.gz store
   tar tzf ../mycelium-store-$STAMP.tar.gz > /dev/null && echo SNAPSHOT_VERIFIED
   ```

   Do not go on without `SNAPSHOT_VERIFIED`. Record the archive name, its
   SHA-256 (`shasum -a 256` or `sha256sum`) and the rollback revision in the
   readiness report.

3. **Update and restart.** The researchers' open sessions drop when the server
   restarts, so agree the time with the operator.

   ```bash
   git pull --ff-only
   venv/bin/pip install -r requirements.txt
   sudo systemctl restart opal-server        # or: scripts/opalctl restart
   ```

   On an EC2 host installed from `deploy/README.md`, `deploy/release_ec2.sh`
   does the pull and the restart, and runs no tests. Never run `opalctl`
   alongside systemd; they fight over the port.

4. **Verify** before declaring it done: the service is running, `git
   rev-parse --short HEAD` shows the new revision, `curl -sN -m 3
   http://localhost:<port>/sse` returns an `endpoint` event, and the log shows
   no new errors.

5. **Roll back** if verification fails: stop the server, `git checkout
   <rollback revision>`, restore the store with `tar xzf
   ../mycelium-store-<stamp>.tar.gz`, start the server, and verify again.

**Smoke test with the other workspaces.** When the server already hosts other
workspaces, check that one process serves them all. Record memory and the
server process's RSS (`ps -o pid,rss,cmd -p <pid>`) before and after, then ask
each workspace one light question. These are real LLM calls, so ask first:

```bash
for WS in <workspace-one> <workspace-two>; do
  venv/bin/python scripts/ask.py --workspace "$WS" --user <user_id> \
    "List the data files in this workspace and run one light analysis on the smallest one."
done
```

Each workspace's answers must cite only its own files; any cross-workspace
access is a stop condition. If a question queued background work, confirm the
server's own worker drained it. Do not construct a `BackgroundWorker` by hand:
the running server owns one, and a second would race it for the same claim.

```bash
for WS in <workspace-one> <workspace-two>; do
  echo "== $WS"
  grep -o '"investigation_status": "[a-z]*"' "store/$WS/knowledge_store.jsonl" | sort | uniq -c
done
```

Every queued item should end at `completed`; an item stuck at `executing` past
the 30-minute stale-claim window, or at `failed`, is a stop condition.

This is evidence for the current pilots, not a capacity guarantee. Serve every
workspace from the one server; do not start a server per workspace.

## Step 9 — Hand off

Fill in `workspace_setup/readiness_report_template.md` and give it to the
operator. Recommend `not_ready`, `ready_for_staging`, or `ready_for_pilot`.

Only the human operator approves pilot activation.

Give each participant only their own instruction file from
`distros/<workspace_id>/project_instructions_<user>.md`. They connect Claude
Desktop to the server with the client installer the server's owner built (the
server-setup skill, Step 9), create a fresh chat or project, and paste the
instructions. Reusing an old project or chat risks carrying old conversational
context even when the server's memory is fresh.

After deployment, the first session should call `session_start`,
`workspace_files(op='list')`, and `analyze_schema` for any new tabular input.

---

## Stop conditions

Do not activate, and escalate to the operator, for any of:

- ambiguous participant identity, dataset ownership, or objective;
- an unsafe archive, or an input whose hash does not match what was approved;
- a missing or ambiguous required schema or join;
- an unreviewed or failing required tool;
- a confidently wrong or fabricated answer to a protocol question;
- any cross-workspace access;
- too little memory or disk on the host, or an unstable service;
- a missing snapshot or no rollback path.

## What never gets committed

Credentials, host addresses and cloud account details, server URLs, live
stores or sessions, raw pilot archives, partner bundles, runtime virtual
environments, and generated production evidence. Readiness evidence is written under
`store/<workspace_id>/readiness/`, which is git-ignored, and is never written
back into the reviewed definition.
