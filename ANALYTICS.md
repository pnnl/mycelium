# Analytics

Everything Mycelium does is recorded in plain files on the server, so you can
read, chart, and export a workspace's work without any special tooling. Each
workspace keeps its records under `store/<workspace_id>/`:

| File | What it records |
|---|---|
| `knowledge_store.jsonl` | Every finding, observation, question, idea, task, and Pollinate thread, one JSON entry per line. Append-only |
| `sessions/<user_id>/<session_id>.jsonl` | One conversation: its start, each user and assistant turn, every tool call with full arguments and result, and its end, in time order |
| `notebooks/<task_id>.ipynb` | One background investigation: each tool call and result as notebook cells |
| `external_tools/<tool>.jsonl` | Calls made through a tool bundle |

The server also keeps one usage ledger for all workspaces,
`store/usage/llm_usage.jsonl`, with a line per LLM call it makes.

## Querying the data store

**From the chat.** Researchers can ask Claude about the project in plain
language, and Claude uses the read tools below. Each read only returns what
that researcher is allowed to see: their own entries, and teammates' shared
ones.

| Tool | Answers |
|---|---|
| `get_project_memory` | A bounded overview of the current project memory, each item with a `ctx:` key |
| `search_findings` | Entries matching text, type, author, or date, without ranking |
| `store_read`, `store_summary` | The newest entries with optional filters, and counts by type |
| `get_context`, `get_finding` | One entry in full, optionally with what it was derived from and what was derived from it |
| `get_context_evidence` | Selected cells of the investigation notebook behind a finding |

**From the command line**, `scripts/ask.py` runs the same read-only agent
against a workspace, citing entries and notebook paths. It makes real LLM
calls on the server's shared credential:

```bash
venv/bin/python scripts/ask.py --workspace my-lab --user alice \
  "What do we know about the stationary-phase lipid changes?"
```

**Directly from the files.** Each Knowledge Store line is a JSON object with
`entry_id`, `entry_type`, `content`, `source_user`, `derived_from` (the ids it
came from), `timestamp`, `metadata`, and `stale`. For example, with `jq`:

```bash
# Count entries by type
jq -r .entry_type store/my-lab/knowledge_store.jsonl | sort | uniq -c

# Current findings, newest last
jq -c 'select(.entry_type == "finding" and (.stale | not))
       | {timestamp, source_user, content}' store/my-lab/knowledge_store.jsonl

# Every tool a session called, in order
jq -r 'select(.event == "tool_call") | .tool_name' \
  store/my-lab/sessions/alice/<session_id>.jsonl
```

Read the files; don't edit them. The server owns them, and an edit can break
provenance or a running session.

## Visualizations

**In the chat.** Analysis tools return numbers, not pictures. Ask Claude to
chart a result (a PCA, a differential-abundance table) and it draws the chart
in the conversation from the tool's output. Images in the workspace (TIFF,
PNG, JPEG) can be opened and described with `inspect_image`.

## Exporting data

**One file, from the chat.** Researchers ask Claude for a file and get a
short-lived download link (`get_download_link`), or a browser page to upload,
browse, download, rename, and delete workspace files
(`get_file_explorer_link`). Only the link passes through the chat.

**A whole workspace.** `scripts/snapshot_workspace.py` copies a workspace's
configuration, input data, schemas, and store (Knowledge Store, sessions,
notebooks) into one archive, with an embedded `MANIFEST.json` of file hashes
and entry and session counts:

```bash
venv/bin/python scripts/snapshot_workspace.py --workspace my-lab
venv/bin/python scripts/snapshot_workspace.py --workspace my-lab --format tgz --out my-lab.tgz
```

The default output is
`store/_telemetry/workspace_snapshots/<workspace>/<timestamp>.zip`. Symbolic
links are replaced by the files they point to, so the archive is complete on
its own, and unzipping it at the repository root restores every file in
place. A snapshot contains the team's conversations and memory: share it as
you would the raw data.

**Notebooks.** Each investigation's `.ipynb` opens in Jupyter as it is, and
records each step the investigator took and what it returned.

## Server analytics

**LLM usage.** `scripts/usage_report.py` reads the usage ledger and
needs no credentials:

```bash
venv/bin/python scripts/usage_report.py                     # by reasoning effort and caller
venv/bin/python scripts/usage_report.py --since 2026-06-01 --by-day
venv/bin/python scripts/usage_report.py --by-workspace      # by workspace and the credential billed
```

It counts only the calls the server makes itself: investigations, session
reviews, Pollinate, schema inference, and setup tools. Researchers' own chat
conversations are billed to their Claude accounts and are not included.

**Request timings.** Every tool call writes one `mcp_tool_timing` line to the
server log, with the tool, the request lane, and how long it queued and ran.
It never includes arguments or results. Read the log with
`scripts/opalctl logs` or `journalctl -u opal-server`.

**Health.** `scripts/opalctl status` or `systemctl status opal-server` for the
process, `curl -sN -m 3 http://localhost:8766/sse` for the endpoint, and
`scripts/check_llm.py --reachability-only` for the LLM provider.
