# Mycelium

This branch is a public preview. Release testing is pending.

## What is Mycelium

Mycelium is a shared AI data scientist for a research team. Researchers talk
to Claude as usual; Mycelium, an MCP server, gives Claude a persistent project
memory, statistical analysis tools for the team's data, and background
investigations that run while people are away. What one person learns is
kept, attributed, and offered to the teammates it is relevant to.

One server hosts many **workspaces**, one per study or team. Each workspace has
its own data, its own users, its own memory, and its own selection of
specialist tools.

## Overview

### What it does

- **Project memory.** Every finding, observation, question, and decision is
  appended to a per-workspace Knowledge Store with its author and the evidence
  it came from. Claude reads it at the start of a conversation and cites it.
- **Analysis on your files.** Schema inference for CSV and Excel files
  (including multi-sheet workbooks), PCA, differential abundance, correlation,
  and temporal clustering, plus enrichment and annotation search inside
  investigations. Images (TIFF, PNG, JPEG) and documents (PDF, DOCX) can be
  inspected too.
- **Background investigations.** `run_investigation` hands a multi-step
  question to an agent that chooses its own tools, writes a Jupyter notebook
  of what it did, and saves the result as a finding.
- **Cross-user delivery.** Pollinate (off by default) periodically reviews new
  work and prepares updates for the teammates each update matters to.
- **Literature.** PubMed search with citations.
- **Specialist tools.** Pathway-graph search, and optional tool bundles such as
  BioCyc queries and genome-scale metabolic modeling, enabled per workspace.

### How it works

```
 Researchers' Claude (Desktop or claude.ai)
        |  MCP over https (or a local bridge for http)
        v
 Mycelium server  ── one process, many workspaces
   |-- public tools: memory, files, schemas, PCA, differential, correlation,
   |                 temporal clustering, literature, run_investigation
   |-- session log: every turn and tool call, written as it happens
   |-- background worker
   |      |-- investigator: multi-step analyses with specialist tools,
   |      |                 each written to a Jupyter notebook
   |      |-- Pollinate: prepares updates for the teammates they matter to
   |-- per workspace:  distros/<ws>/  data/<ws>/  schemas/<ws>/  store/<ws>/
        |
        v
 Claude, through the Anthropic API or AWS Bedrock (the server's own calls)
```

- **Workspaces are the tenant boundary.** Every stateful call names a
  workspace and a user. Each workspace has its own configuration, input files,
  inferred schemas, Knowledge Store, session logs, and notebooks.
- **The Knowledge Store is the source of truth.** It is an append-only JSONL
  file per workspace. Every entry records who wrote it and what it was derived
  from, so any finding can be traced to its data and its author.
- **Sessions are recorded as they happen.** Each conversation's turns and full
  tool calls go to a per-session JSONL log immediately. A later review of
  those turns saves tagged ideas, questions, and results as entries and
  queues follow-up work.
- **Background work runs in the server.** A worker thread runs queued
  investigations and scheduled Pollinate batches, so nothing depends on a
  researcher keeping a chat open.
- **Schemas are the contract with analysis tools.** Files are read through an
  inferred, owner-confirmed schema rather than hard-coded columns.
- **Specialist tools are chosen per workspace.** Tool bundles run in their own
  virtual environments and processes, and only inside investigations.
- **Each workspace can pay for its own LLM calls.** A workspace may name its
  own Anthropic API key or Bedrock token, stored on the server outside the
  repository.

The [core package guide](src/opal/AGENTS.md#architecture-contracts) describes
the architecture contracts that changes must preserve.

## How to install

One person, the operator, sets up the server once: cloning this repository
onto a machine and starting it makes that machine the Mycelium server. The
operator then creates a workspace per study and sends each researcher a small
installer that connects their Claude Desktop to the server.

If you use [Claude Code](https://claude.com/claude-code), clone the repository
on the server machine, start `claude` in it, and type `/server-setup`. It walks
through every decision and step with you, and asks before changing anything.

**[INSTALL.md](INSTALL.md)** covers requirements, the server, the client
installer, workspaces, adding your own tools, and testing.

## Getting the most out of Mycelium

### For researchers

- **Tag what should last.** Start a message with `#result`, `#idea`,
  `#question`, `#note`, or `#share`, and it is saved as a finding, hypothesis,
  open question, observation, or team recommendation in your name.
  `#share <entry id>` shares an existing entry. Untagged scientific content is
  also captured, but as a candidate marked *pending review*.
- **Ask what is already known first.** "What do we know about …" makes Claude
  search the project memory, including teammates' shared work, and cite each
  entry. Building on a recorded finding is faster and better grounded than
  repeating the analysis.
- **Give multi-step work as one complete question.** Name the files, the
  conditions to compare, and what a good answer contains. Claude hands it to
  an investigation, which records every step in a notebook you can open and
  check. One-step analyses (a PCA, a differential comparison) run directly and
  faster.
- **Say when work can wait.** "Run this tonight" or "while I'm away" queues it
  in the background instead of running it now, and the result is waiting at
  your next conversation.
- **Settle how each file should be read.** The first time Claude reads a file,
  it drafts a schema or file profile: which column holds the identifiers,
  which header row is real, what each sheet is for. Check it and confirm it;
  every later question about that file is then read the same way.
- **Clear or reject what is pending review.** Entries the system inferred are
  marked *pending review* until someone checks them. Ask Claude to show them,
  then confirm the ones that are right and reject the ones that are not,
  before anyone builds on them.
- **Ask for papers by asking what the literature says.** Claude searches
  PubMed and keeps each PMID or DOI with the claim it supports. It never fills
  a gap with an uncited reference.
- **Upload and fetch files through the links Claude gives you.** "Upload a
  file" or "download X" returns a link to the workspace's file page, so files
  never pass through the chat.

### For operators

- **Write the workspace's description and objectives.** They tell Claude what
  the study is about, and Pollinate ranks updates against them, so specific
  objectives give more relevant updates.
- **Start from a protocol when there is one.** The workspace-setup route turns
  the protocol's own questions into acceptance probes, so you know the
  workspace answers them correctly before researchers rely on it
  ([workspace_setup/README.md](workspace_setup/README.md)).
- **Turn Pollinate on once the team is working in the workspace.** It is off
  by default; [deploy/POLLINATE_SAFETY_CHECKLIST.md](deploy/POLLINATE_SAFETY_CHECKLIST.md)
  walks through enabling it.
- **Enable only the specialist tools a study needs.** Each workspace lists its
  own; fewer tools keep investigations focused.
- **Watch the server's own spend.** `scripts/usage_report.py --by-workspace`
  shows the LLM calls each workspace caused, and a team can pay with its own
  key (see [INSTALL.md](INSTALL.md#workspace-setup)).
- **Back up `store/`.** It is the only state that cannot be rebuilt.

## Analytics

Everything Mycelium does is recorded in plain files: the Knowledge Store,
per-session logs, investigation notebooks, and an LLM usage ledger.
**[ANALYTICS.md](ANALYTICS.md)** covers querying them, figures, exporting a
workspace, and the server's own usage and cost reports.

## License

Copyright Battelle Memorial Institute 2026. Mycelium uses the Apache License, Version 2.0.
See [LICENSE.md](LICENSE.md) for the notice and disclaimer. Each
tool bundle under `bundles/` carries its own license file, and third-party
packages keep their upstream licenses.

## FAQ and troubleshooting

Common questions (does the server authenticate clients, what does it cost,
can I run it on Windows) and fixes for setup problems are in
**[FAQ.md](FAQ.md)**.
