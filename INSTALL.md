# Installing Mycelium

One person, the **operator**, sets up the server once and creates a workspace
for each study. **Researchers** run a small installer that connects their
Claude Desktop to the server; they install nothing else.

1. [Requirements](#requirements): the machine and the accounts.
2. [Server setup](#server-setup): install, configure, start, verify.
3. [Client setup](#client-setup): connect each researcher.
4. [Workspace setup](#workspace-setup): one per study or team.
5. [Adding custom tools](#adding-custom-tools): your own analysis code.
6. [Testing](#testing): the test tiers and the checks to run after setup.

**Guided setup.** If you use [Claude Code](https://claude.com/claude-code),
install it on the server machine, clone this repository, start `claude` in it,
and type `/server-setup`. The skill goes through the decisions below with you,
recommends an option for each, checks the machine without changing it, and
asks before any step that changes the system, opens a port, or costs money.
It never handles secrets in the chat: you type them into files yourself, and
it checks they are present. For workspaces, `/workspace-setup` does the same.

## Requirements

**On the server machine:** Python 3.12 (the tested version) and `git`. About
2 vCPU and 4 GB of RAM handles chat and investigations; heavy bioinformatics
tools need more.

**On each researcher's computer:** Claude Desktop, signed in. Node.js 18 or
newer when researchers sign in with claude.ai accounts or the server uses
`http://`. On macOS, Python 3 from Apple's command line tools
(`xcode-select --install`).

**Accounts.** The minimum to get running:

- an Anthropic API key, or an AWS account with Bedrock access and a long-term
  token;
- an ngrok account, unless you use your own domain or a private network;
- a Claude account for each researcher.

The decisions below say what else each choice needs. No credentials ship with
this repository.

### 1. Where the server runs

Every server step runs on that machine.

| Choice | You need |
|---|---|
| Your own laptop or desktop (trial, single user) | Nothing extra. It stops when the machine sleeps or shuts down |
| An always-on computer you own (Linux, or Windows via WSL2) | Admin rights on that machine, to install software and set up the systemd service in [deploy/](deploy/README.md). Native Windows does not run the server |
| A cloud instance such as AWS EC2 | An AWS account that can create instances, plus SSH or SSM access to the instance. [deploy/README.md](deploy/README.md) covers Amazon Linux |

### 2. How researchers reach the server (the URL)

Claude only accepts an `https://` address for a custom connector. A plain
`http://` address, including `localhost`, works only through a local bridge
that the client installer sets up on each researcher's computer.

| Choice | You need |
|---|---|
| ngrok, which is built in | An ngrok account and its auth token (`NGROK_AUTHTOKEN`). A free account gives one fixed address |
| Your own domain | A domain name and DNS access, a TLS certificate (free from Let's Encrypt via Caddy or nginx), and permission to open port 443. Run with `--no-ngrok` and set `OPAL_PUBLIC_BASE_URL` |
| No https: the same machine, or a private network (VPN or campus) | `--no-ngrok`. Claude Desktop only, not claude.ai on the web. On a private network, open the server's port (8766 by default) to that network and set `OPAL_PUBLIC_BASE_URL=http://<server address>:8766`; anyone on the network who knows the address can use the server |

**Treat the URL like a password.** The server does not authenticate clients:
anyone with the URL can use every workspace on it.

### 3. How Mycelium reaches Claude

The server makes its own Claude calls, for investigations, session reviews,
Pollinate, and schema inference. This is separate from the Claude accounts
researchers sign in with.

| Choice | You need |
|---|---|
| An Anthropic API key (the simplest) | A Claude Console account with billing. Set `OPAL_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` |
| A long-term Bedrock token (recommended on AWS for a server that runs unattended) | An AWS account with Bedrock access and the Claude model enabled in your region (by default `us.anthropic.claude-opus-5-5` in `us-east-1`). Set `AWS_BEARER_TOKEN_BEDROCK` |
| An AWS SSO profile (only for a server someone watches; it expires within hours) | The same AWS account. Set `AWS_PROFILE`, and `auth.require_bearer_token: false` in `project.yaml` |

Bedrock is the default; the Anthropic API is used only when
`OPAL_LLM_PROVIDER=anthropic` is set. Model ids are written in Bedrock form
everywhere, and the server translates them to Anthropic API names.

**Who pays for each workspace's calls.** The credential above is the server's
shared one. A workspace can instead name its own credential, so a team pays
for its own calls. Choose one:

- **Shared only** (recommended for a server that serves one team): every
  workspace uses the server's credential.
- **Per workspace where a team brings a key:** workspaces that name a
  credential use it; the rest use the shared one.
- **Every workspace pays for itself:** set
  `auth.require_workspace_credential: true` in the root `project.yaml`. A
  workspace without its own credential then cannot make LLM calls.

Either way, keep a shared credential if you will set up workspaces:
acceptance probes, `scripts/investigate.py`, and `scripts/ask.py` always use
it. A workspace's own credential is an Anthropic API key or a Bedrock
long-term token, stored per workspace (see [Workspace setup](#workspace-setup)).

### 4. Which Claude client researchers use

| Choice | You need |
|---|---|
| Claude Desktop | A Claude account for each researcher, on a plan that allows custom connectors. The client installer connects it |
| Claude Desktop through your organization's AI gateway | The gateway's URL, and each researcher's gateway API key |
| claude.ai on the web | An `https://` URL reachable from the public internet (ngrok or your own domain), added by hand as a custom connector |

### 5. Optional tool bundles (chosen per workspace)

| Bundle | You need |
|---|---|
| BioCyc queries (`ttym`) | Your own BioCyc subscription (`BIOCYC_USERNAME`, `BIOCYC_PASSWORD`). With an institutional subscription, BioCyc may also need to allow your server's IP address |
| Genome-scale modeling | Nothing |
| PubMed literature search (built in) | Nothing required. An email address (`NCBI_EUTILS_EMAIL`) is recommended |

### 6. Server settings (no new accounts)

| Setting | You need |
|---|---|
| Pollinate | Nothing. The server-wide switch (`background_worker.pollinate_enabled`) is on, but each workspace stays off until its own `project.yaml` sets `pollinate.enabled: true`. Turn it on per workspace with [deploy/POLLINATE_SAFETY_CHECKLIST.md](deploy/POLLINATE_SAFETY_CHECKLIST.md) |
| Upload links that survive restarts | `OPAL_UPLOAD_TOKEN_SECRET`, a random value you generate |
| Backups of `store/` | A destination (an EC2 snapshot, S3, the machine's own backup) and a schedule. `store/` is the only state that cannot be rebuilt |

## Server setup

### 1. Install

```bash
git clone --branch 0.2.1-alpha https://github.com/pnnl/mycelium.git && cd mycelium
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python bundles/install.py      # optional: each tool bundle gets its own environment
```

### 2. Configure

Write the variables your decisions call for into `.env` at the repository
root, readable only by you (`chmod 600 .env`):

| Variable | Needed for |
|---|---|
| `OPAL_LLM_PROVIDER`, `ANTHROPIC_API_KEY` | The Anthropic API: set the provider to `anthropic` and give the key |
| `AWS_BEARER_TOKEN_BEDROCK` | Bedrock with a long-term token |
| `AWS_PROFILE` | Bedrock through an AWS profile instead. Also set `auth.require_bearer_token: false` in `project.yaml` |
| `OPAL_BEDROCK_REGION`, `OPAL_BEDROCK_MODEL` | Optional overrides of the default region and model |
| `NGROK_AUTHTOKEN` | The built-in ngrok tunnel |
| `OPAL_PUBLIC_BASE_URL` | The address researchers use, if you don't use ngrok. Upload and download links are built from it; without it they point to `localhost` |
| `OPAL_UPLOAD_TOKEN_SECRET` | Upload links that stay valid across restarts |
| `OPAL_CREDENTIALS_DIR` | Optional: where workspaces' own keys are stored, instead of `~/.config/mycelium/credentials/` |
| `NCBI_EUTILS_EMAIL` | Optional contact address for PubMed requests |

Then review the root `project.yaml` with your decisions:
`auth.require_bearer_token`, `auth.require_workspace_credential`, and
`background_worker.pollinate_enabled`. It holds server-wide settings and is
the fallback configuration for a workspace without its own.

### 3. Start

```bash
set -a; source .env; set +a      # opalctl and a manual start do not read .env
scripts/opalctl start            # background, with an ngrok tunnel
scripts/opalctl start --no-ngrok # background, no tunnel (own domain, private network, or same machine)
scripts/opalctl status           # shows the MCP URL
```

The MCP endpoint is `<base URL>/sse`. For an always-on Linux host, use the
systemd unit in [deploy/](deploy/README.md) instead, which reads `.env`
itself. Never run `opalctl` and systemd on the same machine; they compete for
the port.

### 4. Verify

```bash
curl -sN -m 3 http://localhost:8766/sse        # returns an `endpoint` event
venv/bin/python scripts/check_llm.py --reachability-only
venv/bin/python scripts/check_llm.py           # one real, billed LLM call
```

`check_llm.py` loads `.env`, prints the provider, model, and which credential
variables are set (never their values), checks that the provider answers, and
then sends one short request. It ends with `OK`, or `FAIL` with the likely
cause: a missing variable, a rejected key, a model not enabled in the region,
or a blocked network.

## Client setup

Researchers connect with an installer built for your server. Build it on the
server with the URL researchers will use, and your gateway decision:

```bash
venv/bin/python scripts/build_client_installer.py --url https://<your server>/sse --no-gateway
venv/bin/python scripts/build_client_installer.py --url https://<your server>/sse --gateway-url https://<gateway>
```

The zip lands in `dist/`. It holds the server's address and the tool list,
never a secret. Send it to each researcher, together with their own
instructions file from [Workspace setup](#workspace-setup).

Each researcher then:

1. Runs the installer: `macos/install.sh` in Terminal on macOS, or
   double-click `windows\Install.cmd` on Windows. It shows a plan, asks before
   changing anything, restarts Claude Desktop, and waits until the server is
   connected.
2. Creates a project in Claude Desktop and pastes their instructions file as
   its instructions. The file carries their workspace and user ids.
3. Starts a conversation. Claude starts a session, reads the project memory,
   and lists the workspace's files.

[client-install/README.md](client-install/README.md) lists every file the
installer changes, how to undo it, and what is not supported. Test it on one
computer with `--dry-run` (macOS) or `-DryRun` (Windows) before sending it
widely.

**claude.ai on the web** cannot use the installer. Each researcher adds the
server's `https://.../sse` URL by hand (Settings, Connectors, Add custom
connector).

### Connecting without the installer

When the installer cannot run, a researcher can add the connection by hand.
Claude Desktop starts `mcp-remote`, a small bridge, on their computer, and the
bridge forwards to the server. `<server URL>` is the server's `/sse` address:
`http://localhost:8766/sse` on the server machine itself, the server's
address on a private network, or its `https://` URL.

1. Install Node.js LTS from [nodejs.org](https://nodejs.org) (on Windows, the
   `.msi`), then the bridge: `npm install -g mcp-remote`.
2. Find the full path to `npx`: `which npx` on macOS, `where.exe npx` in
   Windows PowerShell.
3. In Claude Desktop, open Settings, Developer, Edit Config, and add the
   server under `mcpServers` (on Windows, double every `\` in the path). For
   an `https://` URL, leave out `--allow-http`:

   ```json
   {
     "mcpServers": {
       "mycelium-mcp": {
         "command": "<full path to npx>",
         "args": ["-y", "mcp-remote", "<server URL>",
                  "--allow-http", "--transport", "sse-only"]
       }
     }
   }
   ```

   If the computer has more than one Node.js installed, also add
   `"env": {"PATH": "<folder holding that npx>:/usr/bin:/bin"}` (on Windows,
   `"<folder holding that npx>;C:\\Windows\\System32"`), so the bridge runs
   with the right version.
4. Quit Claude Desktop fully (on Windows, also from the system tray) and
   reopen it. The server then appears in the tools menu; set its tools to
   **Always allow** on the connectors page.

## Workspace setup

A workspace is one study or team: its own users, data, memory, and tools.
Adding one needs no server restart.

**Quick start**, for a trial or a small team:

```bash
venv/bin/python workspace_setup/setup_workspace.py my-lab
```

This creates `distros/my-lab/project.yaml` from the root `project.yaml`, plus
empty `data/my-lab/`, `schemas/my-lab/`, and `store/my-lab/`. Then:

1. Edit `distros/my-lab/project.yaml`: the project description and
   objectives, users, datasets, and specialist capabilities.
2. Put the input files in `data/my-lab/`.
3. Write each user's instructions file:
   `venv/bin/python scripts/render_project_instructions.py`. Each researcher
   gets `distros/my-lab/project_instructions_<user>.md`.

**From a study protocol**, with a reviewed definition, deterministic staging,
schema checks, and acceptance probes that prove the workspace answers the
protocol's own questions, follow [workspace_setup/README.md](workspace_setup/README.md)
or run `/workspace-setup` in Claude Code. The same guide covers copying a
workspace that another Mycelium server already set up.

**A workspace that pays for its own LLM calls** names its credential, never
the key, in its `project.yaml`:

```yaml
llm:
  provider: anthropic          # or bedrock
  credential: my_team
```

The operator stores the key on the server, as the account the server runs as,
in their own terminal. The script reads it from a hidden prompt, writes it
with mode 600, and never prints it:

```bash
venv/bin/python scripts/store_credential.py my_team --provider anthropic
venv/bin/python scripts/check_llm.py --workspace my-lab --reachability-only
```

Store the key only on the server that serves the workspace. `--replace`
rotates it, with no restart.

## Adding custom tools

There are two ways to give a workspace analysis it does not have built in.

**Python inside investigations.** In every workspace, the investigator can
run Python on the workspace's files (`run_python`). This suits short, one-off
analysis. For work a protocol depends on, declare it as a
required tool in the workspace definition, so acceptance probes prove it
works before researchers rely on it.

**A tool bundle.** Larger or partner-owned code becomes a bundle in
`bundles/<bundle-id>/`: a self-contained Python project that runs as its own
MCP server over stdio, in its own virtual environment, so its dependencies
never touch the server's. Its `bundle.yaml` names the module, the skill
instructions given to the inner agent, the exact tools it may expose, the
workspace context it receives, and the secrets it needs.

```bash
venv/bin/python bundles/install.py --bundle <bundle-id> --with-test
```

A bundle runs only inside investigations, and only in workspaces that list
it among their specialist capabilities. Today a new bundle also needs a small
registration in the server's code (`src/opal/capability_registry.py`,
`src/opal/agentic_analysis/external_skill.py`, `src/opal/tool_executors.py`); the existing
bundles show the pattern. [bundles/README.md](bundles/README.md) describes the
required contents and credentials.

## Testing

```bash
venv/bin/pytest                          # gate tier: no LLM calls, fast, free
venv/bin/pytest -m regression            # LLM evaluations; real calls, costs money
venv/bin/pytest -m "gate or regression"  # the release gate
```

Gate tests use a synthetic workspace in
`evals/capabilities/fixtures/public_reference_workspace/`, so they need no
project data. Every test declares exactly one tier marker; `-m extended` and
`-m benchmark` run exploratory and distributional evaluations that do not
gate a release.

After setting up, check in this order:

1. **The server:** `scripts/opalctl status` or `systemctl status opal-server`,
   and the `curl` check in [Verify](#4-verify).
2. **Its LLM access:** `scripts/check_llm.py`, and with `--workspace <id>` for
   a workspace with its own credential.
3. **A client:** the installer ends with the server connected. Then make one
   call that needs no LLM, such as asking Claude to list the workspace's
   files.
4. **A workspace from a protocol:** its acceptance probes and readiness
   report ([workspace_setup/RUNBOOK.md](workspace_setup/RUNBOOK.md)).
