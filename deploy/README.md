# Deploying Mycelium on Amazon Linux EC2

The server at `/home/ec2-user/opal/` runs as a systemd service so it
survives SSH/SSM session close, crashes, and reboots. For ad-hoc use
(dev, Mac), `scripts/opalctl` is still the right tool. **Do not run
both at once on the same box.**

All repository and release operations run as `ec2-user`. AWS SSM shells often
open as `root`; from one of those shells, invoke the release with
`runuser -u ec2-user -- /home/ec2-user/opal/deploy/release_ec2.sh`. The release
script refuses to pull as root. `sudo` is used only for systemd operations.

## Multi-tenant layout

One server process serves many workspaces. A workspace is one study or
team, with its own users, data, memory and tools. Every stateful tool call
carries `(workspace_id, user_id)`; the server routes reads/writes to
`$DATA_ROOT/{workspace_id}/` on disk. `$DATA_ROOT` defaults to `./store`
and is set via `paths.data_root` in `project.yaml`.

## First-time install (on the EC2 instance)

```bash
# 1. Make sure the repo is at /home/ec2-user/opal and the venv is built.
ls /home/ec2-user/opal/venv/bin/python   # should exist

# 2. (Optional) Put secrets in /home/ec2-user/opal/.env — readable by ec2-user only.
cat > /home/ec2-user/opal/.env <<'EOF'
AWS_BEARER_TOKEN_BEDROCK=...
NGROK_AUTHTOKEN=...
# NCBI_EUTILS_EMAIL=operator@example.org  # recommended PubMed contact
# NCBI_API_KEY=...                        # optional; never returned to clients
# OPAL_PORT=8766
# OPAL_BIOCYC_MODEL=us.anthropic.claude-opus-4-8  # optional BioCyc rollback
EOF
chmod 600 /home/ec2-user/opal/.env

# 2b. If a workspace uses a bundle that needs credentials (see bundles/README.md),
# copy that bundle's .env over an encrypted operator channel, separately from
# Git. Use your own account for that service. The destination must be owned by
# ec2-user and private.
mkdir -p /home/ec2-user/opal/bundles/ttym
# Copy the operator laptop's bundles/ttym/.env to this path, then:
chmod 600 /home/ec2-user/opal/bundles/ttym/.env
# Verify metadata without printing values:
stat -c '%U %G %a %n' /home/ec2-user/opal/bundles/ttym/.env

# 3. Install the unit file.
sudo cp /home/ec2-user/opal/deploy/opal-server.service /etc/systemd/system/
sudo systemctl daemon-reload

# 4. Enable (start on boot) and start now.
sudo systemctl enable --now opal-server

# 5. Verify.
sudo systemctl status opal-server
cat /home/ec2-user/opal/store/opal-server.url   # the ngrok URL to hand to Claude.ai
```

## Day-to-day operations

```bash
sudo systemctl status opal-server                       # health
sudo systemctl restart opal-server                      # pick up code changes
sudo systemctl stop opal-server                         # take it down
journalctl -u opal-server -f                            # follow logs
journalctl -u opal-server --since '10 min ago'          # recent logs
cat /home/ec2-user/opal/store/opal-server.url           # current ngrok URL

# Live ngrok URL without touching the URL file (useful if it got deleted):
curl -s http://localhost:4040/api/tunnels | python3 -c \
  "import sys,json; print(json.load(sys.stdin)['tunnels'][0]['public_url']+'/sse')"
```

### BioCyc model override

BioCyc composite queries use Claude Haiku 4.5 by default. Set
`OPAL_BIOCYC_MODEL` in `/home/ec2-user/opal/.env` to a non-empty Bedrock model
ID to override that capability without changing Mycelium's global model. An
empty value is a startup error so a malformed rollback cannot silently select
the global default.

Environment variables are read when the server imports the capability. Restart
`opal-server` after adding, changing, or removing the override. To roll back to
Opus:

```bash
OPAL_BIOCYC_MODEL=us.anthropic.claude-opus-4-8
sudo systemctl restart opal-server
```

### A workspace that pays for its own LLM calls

By default every workspace's server-side LLM calls (intent review,
investigations, Pollinate, schema inference) use the server's credential from
`/home/ec2-user/opal/.env`. A workspace whose `project.yaml` has an `llm` block
uses its own instead, and never falls back to the server's (ADR-022). The block
comes from `workspace.llm` in the reviewed workspace definition.

Store the key as `ec2-user`, outside the repository, one file per credential
name, from your own shell on the instance (SSH or `aws ssm start-session`).
The script reads the key from a hidden prompt, so it never reaches a shell
history, a chat, or the SSM command history:

```bash
cd /home/ec2-user/opal
venv/bin/python scripts/store_credential.py my_team --provider anthropic   # or --provider bedrock
# --replace rotates an existing key
```

It writes `/home/ec2-user/.config/mycelium/credentials/my_team.env` with
mode 600 in a mode-700 folder, as `ANTHROPIC_API_KEY=` or
`AWS_BEARER_TOKEN_BEDROCK=`, and reads it back the way the server will. Set `OPAL_CREDENTIALS_DIR` in `.env`
only to use another directory. The server refuses a credential file other accounts can read. Replacing the file rotates
the key at the next tool call or worker tick, with no restart.

Check one workspace's credential. Without `--reachability-only` this makes one
real, billed call with that workspace's key:

```bash
venv/bin/python scripts/check_llm.py --workspace <workspace_id> --reachability-only
venv/bin/python scripts/check_llm.py --workspace <workspace_id>
venv/bin/python scripts/usage_report.py --by-workspace   # calls and tokens per workspace and credential
```

To stop every workspace from using the server's credential, set
`auth.require_workspace_credential: true` in the root `project.yaml` and
restart. Workspaces without an `llm` block then fail their LLM calls with an
error saying they need one. A workspace whose credential is missing is skipped
by the background worker, so its queued work waits instead of failing.
Acceptance probes, `scripts/investigate.py` and `scripts/ask.py` still use the
server's credential, because they are the owner's own setup and development
work.

### PubMed literature search

`literature_search` uses NCBI ESearch followed by one batched ESummary request.
It works without provider credentials and conservatively limits the whole server
to three NCBI request starts per second. Set `NCBI_EUTILS_EMAIL` in
`/home/ec2-user/opal/.env` so NCBI can contact the operator if a request pattern
causes a problem. `NCBI_API_KEY` is optional; the server keeps the same
conservative limit when it is present. Neither value is included in tool
results or timing telemetry. Restart `opal-server` after changing them.

### Manual Pollinate mode

The root `project.yaml` can keep the background worker available for
investigations while globally pausing Pollinate scheduling and draining:

```yaml
background_worker:
  enabled: true
  pollinate_enabled: false
```

In this mode, run Pollinate deliberately for one workspace only. The command
still enforces the six-call cycle budget and any open workspace circuit:

```bash
cd /home/ec2-user/opal
venv/bin/python scripts/run_pollinate_once.py --workspace <workspace-id>
```

If a systemic failure opened the circuit, inspect the state before deciding
whether the unchanged candidate set is safe to retry:

```bash
cat store/<workspace-id>/pollinate/state.json
venv/bin/python scripts/run_pollinate_once.py \
  --workspace <workspace-id> \
  --reset-circuit
```

`--reset-circuit` is an explicit retry authorization. Do not use it repeatedly
against an unresolved provider, credential, schema, or structured-output error.

The command does not scan or drain any other workspace. Session-end intent
review, background investigations, and session-start pending investigations
remain enabled.

Each workspace also has a complete Pollinate circuit breaker in
`distros/<workspace-id>/project.yaml`:

```yaml
pollinate:
  enabled: false
```

Pollinate runs only when both the root switch and the workspace switch are
exactly `true`; false, missing, and malformed values are disabled. The server
re-reads both settings on every background tick and Claude trigger, so changing
them does not require a restart. The one-workspace operator command bypasses
activation only, not the cost budget or circuit.

Intervals shorter than one hour are clamped to 60 minutes. A no-data scan makes
no task and no LLM call, but records its check time so it is not repeated on the
worker's five-minute polling cadence.

The root switch ships on and every workspace starts off, so nothing runs
until a workspace opts in. For a canary, edit exactly one
`distros/<workspace-id>/project.yaml` to `pollinate.enabled: true`. Setting the
root switch to `false` stops Pollinate in every workspace at once.

### Pollinate safety canary

Use [`POLLINATE_SAFETY_CHECKLIST.md`](POLLINATE_SAFETY_CHECKLIST.md) for the
backup, one-workspace canary, observation, and rollback sequence. Do not treat a healthy MCP server as evidence that Pollinate
is safe: the service intentionally remains useful while Pollinate is disabled.

## When a deploy changes the code

```bash
cd /home/ec2-user/opal
deploy/release_ec2.sh
```

From an SSM/root shell, use the explicit user boundary instead:

```bash
runuser -u ec2-user -- /home/ec2-user/opal/deploy/release_ec2.sh
```

The release fast-forward pulls `main`, installs `requirements.txt`, installs
every manifest-backed provider into its own ignored
`bundles/<bundle-id>/.venv`, and restarts the service. It does not run the
regression suite; tests belong in the pre-release gate.

If `run_server.py` itself changed, restart is mandatory. If only
`src/opal/*.py` changed (imported by `server.py`), restart is still
needed — the server process won't hot-reload.

On restart, the service waits up to five minutes for running tool calls to
finish, and cancels calls that have not started. Expect a restart during
active work to take that long.

## opalctl vs systemd — when to use which

| Situation | Use |
|---|---|
| Production EC2, always-on | **systemd** (`sudo systemctl ...`) |
| Your Mac, development | **opalctl** (`scripts/opalctl start`) |
| SSM terminal on EC2, quick test without touching the running service | stop systemd first, then opalctl, then restart systemd |

Running both simultaneously will cause a port collision (both try to
bind 8766) and the second one will crash loudly. The failure is
visible, not silent — but still, don't.

## Troubleshooting

**`systemctl status` shows "active (running)" but Claude.ai can't connect.**
Check `cat /home/ec2-user/opal/store/opal-server.url` — if empty, ngrok
failed to start. Look at the log:
`journalctl -u opal-server | grep -i ngrok`.
Common cause: missing or invalid `NGROK_AUTHTOKEN` in `/home/ec2-user/opal/.env`.

**Service keeps restarting.**
`journalctl -u opal-server -n 100` will show the crash. If it's an
import error or missing env var, fix it and `sudo systemctl restart opal-server`.
`Restart=on-failure` + `RestartSec=5` means it retries every 5 seconds,
so don't leave it broken for long — you'll fill the log.

**Need to disable auto-start.**
`sudo systemctl disable opal-server` — service stays stopped across reboots
until you `enable` again.

## Adaptive investigator operation

Foreground `run_investigation`, the background worker, the investigation CLI,
and the capability evaluation harness now construct investigators through one
selector. Adaptive execution is the default. The original
`BackgroundInvestigator` and shared `agent_loop` remain available as the
baseline, selected with `OPAL_INVESTIGATOR_MODE=baseline`.

Adaptive execution maintains a bounded working account of evidence, unresolved
questions, source use, and the next decision. It revisits that account after
three tool actions or a failed action. The investigator can retrieve additional
shared context as dependencies emerge. Checkpoints use ordinary investigator
turns; they do not add an independent planner call.

The final two investigator turns retain tools for validation and publication.
Reports declare `complete`, `partial`, or `blocked`, with named remaining work
for unfinished outcomes. A run without a saved report is a failed queue
execution, with its audit notebook retained. A saved partial/blocked report
completes queue execution but its scientific resolution stays visible in the
foreground response, finding, queue metadata, notebook, and prepared delivery.

Conversation capture, quiet-period intent review, and task creation are
unchanged. Adaptive receives the same explicit and inferred scopes as the
baseline; it does not change when follow-up work is authorized or scheduled.

### Bounds and concurrency

The integration replaces the experimental process-wide request monkeypatch
with a context-local budget at the existing Bedrock request boundary.
Concurrent investigations have independent budgets. Synchronous nested model
calls and the existing AnyIO specialist thread boundary share the originating
context; unrelated requests remain unbudgeted by this policy.

Defaults match the repeated SubTap experiment: 36 logical model requests,
8,000,000 conservative admission tokens, a 1,200-second request-start window,
and a 128,000-token output ceiling. Two requests, 500,000 admission tokens, and
120 seconds are reserved for finishing within that total. The existing caller
iteration limit remains in force. Admission tokens count serialized request
bytes plus requested maximum output; actual provider usage is recorded
separately. These are not dollar limits or hard cancellation deadlines:
in-flight calls/tools can finish after the deadline, and SDK retries are not
separate logical requests.

### Rollback

Set `OPAL_INVESTIGATOR_MODE=baseline` in the EC2 service environment file
(`/home/ec2-user/opal/.env`) and restart `opal-server`. Use
`OPAL_INVESTIGATOR_MODE=adaptive` to restore adaptive execution. The mode is
logged at service startup, and unknown values fail validation. Preserve all
other environment values and let active work drain before a restart.

The switch changes investigator execution only. It retains the corrected
queue rule that a missing report cannot count as successful execution and
continues to render stored partial/blocked outcomes. Historical baseline
findings without outcome metadata retain their existing rendering.
