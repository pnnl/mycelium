# FAQ and troubleshooting

## Questions

### Does the server check who is calling it?

No. The server URL is the only access control: anyone who has it can call
every tool against every workspace on that server. Share it only with your
researchers, as you would a password. With ngrok or your own domain the URL is
reachable from the internet; on a private network, anyone on that network who
knows the address can use it.

### Can several teams share one server?

Yes. Each team gets its own workspace with its own data, memory, users, tools,
and, if you want, its own LLM credential. But because the URL is the only
access control, workspaces separate teams' work, not their access. Teams that
must not be able to reach each other's data need separate servers.

### Who sees what inside a workspace?

Entries in the Knowledge Store are shared with the whole workspace unless
they are marked private, in which case only their author sees them. Anything
derived from a private entry stays private. Researchers share deliberately
with tags such as `#share`, and Pollinate, when it is on, prepares updates for
the teammates each piece of new work is relevant to.

### Where does our data go?

Input files, memory, and session logs stay on the server. The content of a
conversation, including the tool results Claude reads, goes to Claude through
each researcher's own Claude account. The server's own work (investigations,
session reviews, Pollinate, schema inference) goes to Claude through the
server's provider, the Anthropic API or AWS Bedrock. Literature search sends
queries to PubMed, and tool bundles such as BioCyc send theirs to their own
services.

### What does it cost?

Two separate bills. Researchers' conversations are billed to their own Claude
accounts. The server's own LLM calls are billed to the server's credential, or
to a workspace's own credential when it has one. `scripts/usage_report.py`
shows the server's calls and tokens by caller, by day, or by workspace; see
[ANALYTICS.md](ANALYTICS.md#server-analytics).

### Can the server run on Windows?

Under WSL2, yes: install Ubuntu in WSL2 and follow the Linux steps. Native
Windows does not run the server, because parts of it rely on Unix-only file
locking. Researchers on Windows are fine either way; the client installer
supports Windows.

### Do researchers need to install anything?

Only the client installer the operator sends them, which connects Claude
Desktop to the server. Researchers using claude.ai on the web add the server's
`https://` URL as a custom connector instead.

### Does a new workspace need a server restart?

No. The server reads a workspace's configuration the first time a tool call
names it. The exception is a workspace id the server already served before
its configuration existed, for example after a test call: the server cached
it with the root configuration, so restart once.

### How do I back up a workspace?

`store/` is the only state that cannot be rebuilt; back it up on a schedule
(a disk snapshot, S3, or the machine's own backup).
`scripts/snapshot_workspace.py --workspace <id>` makes a self-contained
archive of one workspace; see [ANALYTICS.md](ANALYTICS.md#exporting-data).

## Troubleshooting

### Claude will not accept the server's URL

Claude only accepts `https://` for a custom connector, `localhost` included.
Use ngrok or your own domain for an `https://` URL, or build the client
installer for the `http://` URL, which sets up a local bridge on each
researcher's computer. claude.ai on the web cannot use the bridge.

### `scripts/opalctl start` fails on macOS

`opalctl` starts the server with `setsid`, which macOS does not have. Until
that is fixed, start the server in a terminal you keep open:

```bash
set -a; source .env; set +a
venv/bin/python src/run_server.py --port 8766            # add --no-ngrok without a tunnel
```

### `check_llm.py` reports FAIL

It names the likely cause:

| Message starts with | What to do |
|---|---|
| `Configuration:` | A variable is missing or a setting conflicts. The message names it, for example `ANTHROPIC_API_KEY`, or `auth.require_bearer_token` being on without `AWS_BEARER_TOKEN_BEDROCK` |
| `Network:` | The request did not reach the provider. Check outbound HTTPS and any proxy; `--reachability-only` tests the host alone |
| `Credential rejected:` | The key or token is wrong, expired, or revoked |
| `Not allowed:` | The credential works, but cannot use this model. On Bedrock, enable the model in your region |
| `Model not found:` | Check `OPAL_BEDROCK_MODEL`, and on Bedrock that it is enabled in the region |
| `Reachable and accepted, but rate-limited` | Nothing is wrong; try again shortly |

`opalctl` and a manual start do not read `.env`; export it first
(`set -a; source .env; set +a`). The systemd unit reads it itself.

### A workspace's LLM calls fail with a credential error

The error names the workspace, the credential, and the file, never the key:

- **the file does not exist:** store the key on this server with
  `venv/bin/python scripts/store_credential.py <credential> --provider <provider>`,
  as the account the server runs as;
- **it can be read by other accounts:** `chmod 600` the file the message
  names;
- **it does not set the variable:** store it again with
  `store_credential.py --replace`;
- **the server requires a workspace credential:** the root `project.yaml` sets
  `auth.require_workspace_credential: true` and this workspace names none. Add
  an `llm` block to its `project.yaml`, and store its key.

`scripts/check_llm.py --workspace <id> --reachability-only` checks the key
without an LLM call. Queued background work for a workspace with an unusable
credential waits; it runs once the key is fixed.

### Upload or download links do not open

- **They point to `localhost`:** set `OPAL_PUBLIC_BASE_URL` to the address
  researchers use, then restart.
- **They stopped working after a restart:** set `OPAL_UPLOAD_TOKEN_SECRET` to
  a fixed random value. Without it, each start makes a new secret and every
  earlier link expires.

### The client installer stops, or the server never shows as connected

Its log is in `~/Library/Logs/Mycelium/` (macOS) or
`%LOCALAPPDATA%\Mycelium\Logs` (Windows). The first start of the bridge can
take a minute. Quit Claude Desktop fully (on Windows, also from the system
tray) and reopen it. Without a gateway, set the server's tools to **Always
allow** on the connectors page the installer opens. Check that the server
answers from that computer: open `<server URL>/sse` in a browser, which should
start streaming rather than fail.

### The port is already in use

Another program uses 8766, or a second launcher is running: never run
`opalctl` and the systemd service on the same machine. Stop one, or choose
another port (`run_server.py --port`, `OPAL_PORT` for `opalctl`, and the
`--port` in the systemd unit).

### Background investigations never finish

Check the server log for errors (`scripts/opalctl logs` or
`journalctl -u opal-server`). The worker runs inside the server process, so
the server must stay running; `background_worker.enabled` in the root
`project.yaml` must be `true`. A workspace whose own LLM credential is missing
is skipped until the key is stored.

### Pollinate never runs

It runs only when both `background_worker.pollinate_enabled` in the root
`project.yaml` and the workspace's own `pollinate.enabled` are `true`. The
server switch ships on and each workspace's is off, so turn it on per
workspace with
[deploy/POLLINATE_SAFETY_CHECKLIST.md](deploy/POLLINATE_SAFETY_CHECKLIST.md).
