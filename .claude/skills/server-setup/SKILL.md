---
name: server-setup
description: Stand up a new, independent Mycelium MCP server (the OPAL codebase) for a new owner, on AWS EC2 or on a machine they own, and give it a URL their clients can reach. Use when someone wants their own Mycelium server backend, for example "set up a Mycelium server for our lab", "run Mycelium on our workstation", "host Mycelium on our AWS account". Covers the host, keeping the process running, the public URL, credentials, verification and the client handoff. Creating workspaces on the server afterwards is the workspace-setup skill.
---

# Server Setup

You are helping a new owner bring up their own Mycelium server. It is independent
of any existing deployment: the owner has their own AWS account, their own
ngrok account if they choose ngrok, and later their own workspaces and tool
bundles. Nothing from another team's server carries over.

You do not know the owner's machine in advance. It may be an EC2 instance, or
a Linux, macOS or Windows computer. Find out; don't assume. Also check where
you yourself are running: `uname -s` prints `Darwin` or `Linux`, or a
`MINGW`/`MSYS` name in Git Bash on Windows; inside WSL, `/proc/version`
contains `microsoft`; in PowerShell, `$env:OS` is `Windows_NT`. On Windows
outside WSL you can check and prepare (Steps 2 and 3), but not install the
server. Inside WSL, first look for the hand-over notes from Step 3 at
`/mnt/c/Users/<Windows user>/mycelium-server-setup.md`.

[deploy/README.md](../../../deploy/README.md) describes operations for an
Amazon Linux EC2 host. Read it before you act, but only the generic steps
apply to a new owner; its workspace names, bundles and BioCyc sections belong
to another deployment.

## Rules that always apply

- **The owner makes the decisions.** Ask about every decision in Step 1 and
  give a recommendation for each. Do not install anything until they have
  answered, and until the Step 2 check has passed when it applies.
- **The MCP URL is the only access control.** The server does not
  authenticate clients. Anyone who has the URL can call every tool against
  every workspace on that server. Tell the owner this before they pick how
  to expose it.
- **Secrets are never printed.** Check that a secret exists with `test -n`
  (or the platform's equivalent) and show only fingerprints. Secrets go in
  files only the server's user can read, and are never committed.
- **One launcher per host.** Every launcher binds the server port (8766 by
  default, decision 2). Never
  run two on the same machine.
- **Run everything you can run yourself.** Checks, tests, installs and
  restarts that your permissions allow are yours, after the approvals below.
  Hand the owner only what needs them: a second computer, administrator
  rights, a restart of their machine, or a secret. Then give the exact command,
  and read its output or report yourself afterwards; the owner never copies
  results back.
- **Each of these needs the owner's approval for that specific action:**
  changing AWS state, spending money, opening a firewall port, installing
  system software, and making an LLM call (Anthropic API or Bedrock).

## Step 1: Make the decisions

Present these together, each with a recommendation, then wait for answers.

**1. Host.** Ask which machine will run the server and what OS it has.

| Host | Keeps running via | Status in this repo |
|---|---|---|
| EC2 (Amazon Linux) | systemd, `deploy/opal-server.service` | Supported, documented in `deploy/README.md` |
| Other Linux | The same systemd unit, with user and paths changed | Supported; the unit needs editing |
| macOS | `scripts/opalctl` | Works, but stops on reboot, logout and sleep. Surviving a reboot needs a launchd agent, which is not in the repo |
| Windows | WSL2 running Linux, then the Linux path; Step 3 prepares it | Install and gate tests verified under WSL2 (Ubuntu 24.04). Keeping it running there is untested. Native Windows does not start: `workspace_writer.py` and `pollinate.py` import the Unix-only `fcntl` module, `opalctl` is bash, and there is no service definition. Porting it is new work |

Questions to settle with the host:

- Will it be always on? A laptop that sleeps or travels drops every user's
  connection.
- Does it have enough resources for their workloads? A reference point: 2
  vCPU and about 4 GB RAM handles chat and investigations. Heavy
  bioinformatics tools need much more.
- Does it have the outbound access their tools need? Some data providers
  allow only listed IP addresses; home and office IPs are usually not
  listed.

**2. URL: how clients reach the server.**

Claude accepts only an `https://` URL for a custom connector, `localhost`
included. A plain `http://` server is reachable only through the
`mcp-remote` bridge, which Claude Desktop runs on each researcher's computer.
The client installer (Step 9) sets that up, so the choice here is about the
server and the network, not about what researchers must do by hand.

| Option | When to use it | What it needs |
|---|---|---|
| **ngrok** (built into `run_server.py`) | The fastest route to a public HTTPS URL | The owner's own ngrok account and `NGROK_AUTHTOKEN`. A free account gives one fixed dev domain |
| **Own domain + reverse proxy** | A stable institutional URL without a third-party tunnel | DNS record, TLS certificate (Caddy, or nginx + Let's Encrypt), an inbound 443 rule. Run with `--no-ngrok` and set `OPAL_PUBLIC_BASE_URL` |
| **No https, local bridge** (same machine, or a VPN or campus network) | One user on the server machine, or only people on that network should reach it | `--no-ngrok`. Each researcher needs Node.js 18+; the client installer adds the bridge. Claude Desktop only; claude.ai on the web cannot use it. On a network, open the port to it and set `OPAL_PUBLIC_BASE_URL=http://<server address>:<port>`; anyone on that network with the address can use the server. Being on the same network is not enough: many VPNs block connections between their users. Choose this for a network only after the reachability test in Step 2 passes |

**Port.** The server listens on 8766 unless the owner picks another port. Ask
whether 8766 suits them; change it when another program already uses 8766, or
when IT will open only a specific port. Below, `<port>` means the chosen port.
On Linux and WSL, ports below 1024 need root, so use the reverse proxy for 443
rather than binding it directly. The port is set where the server starts:
`run_server.py --port <port>`, `OPAL_PORT=<port>` for `opalctl`, and the
`--port` in the systemd unit's `ExecStart` (Step 6). With ngrok the port stays
local and researchers never see it; for every other option it is part of the
URL researchers use.

For every option except ngrok, set `OPAL_PUBLIC_BASE_URL`: upload, download,
file-explorer and join links are built from it. Without it, the server falls
back to `store/opal-server.url`, then to `http://localhost:<port>`, which
remote users cannot open.

**3. Claude access: how the server makes its own Claude calls.** These are the
investigations and session reviews the server runs; researchers' own Claude
accounts are a separate matter (decision 7). Ask which the owner has:

- **An Anthropic API key:** the simplest. The owner needs a Claude Console
  account with billing. Set `OPAL_LLM_PROVIDER=anthropic` and
  `ANTHROPIC_API_KEY`. The bearer-token switch below does not apply. Model ids
  stay in Bedrock form in configs and environment overrides
  (`OPAL_BEDROCK_MODEL` and the like); the server translates them to API names.
- **AWS Bedrock:** the default when `OPAL_LLM_PROVIDER` is unset. Recommend it
  when the owner already runs on AWS.

With Bedrock, settle three things:

- **Region and model:** the server uses `OPAL_BEDROCK_REGION` (default
  `us-east-1`) and `OPAL_BEDROCK_MODEL` (default
  `us.anthropic.claude-opus-5-5`). The owner must have that model enabled in
  that region; ask, and Step 8's check confirms it.
- **Long-term bearer token** (`AWS_BEARER_TOKEN_BEDROCK`): recommended for a
  server that runs unattended. The root `project.yaml` ships with
  `auth.require_bearer_token: true`, so the server never silently falls back
  to SSO. This switch governs only how the server signs in to Bedrock, not who can
  reach the server; turning it off does not open the server to clients.
- **AWS SSO profile:** only for a server someone watches. It expires within
  hours, and background work then fails. Set `AWS_PROFILE` to the owner's
  profile and set `auth.require_bearer_token: false`.

With no credentials for the chosen provider, every LLM call fails with an
error naming the missing variable: `ANTHROPIC_API_KEY`, or for Bedrock
`AWS_BEARER_TOKEN_BEDROCK` and `AWS_PROFILE`. There is no default profile, and
an EC2 instance role is not used on its own.

**Who pays for each workspace's calls.** The credential above is the server's
shared one. A workspace can instead name its own credential in its
`project.yaml`, so a team pays for its own investigations, session reviews,
Pollinate and schema inference; its calls then never fall back to the shared
one. Ask which of these the owner wants, and recommend the first for a server
that serves one team:

- **Shared only:** every workspace uses the server's credential. Nothing more
  to set up.
- **Per workspace where a team brings a key:** workspaces that name a
  credential use it; the rest use the shared one. Keep
  `auth.require_workspace_credential: false`.
- **Every workspace pays for itself:** set
  `auth.require_workspace_credential: true` in the root `project.yaml`. A
  workspace without its own credential then fails its LLM calls with an error
  saying it needs one, and the background worker leaves its queued work
  waiting.

Either way the server still needs the shared credential if it will set up
workspaces: acceptance probes, simulated sessions, `investigate.py` and
`ask.py` always use it, even with the switch on. A workspace's own credential
is an Anthropic API key or a Bedrock long-term bearer token, not an AWS
profile, and its provider may differ from the server's. The key itself is
added per workspace with the workspace-setup skill, never in this one.

**4. Root `project.yaml`.** It holds the server-wide settings and is the
fallback config for a workspace without its own distro. It contains no
project information. Review three switches with the owner:
`auth.require_bearer_token` and `auth.require_workspace_credential` (see
decision 3), and
`background_worker.pollinate_enabled`. This one asks whether this server
allows Pollinate at all. Pollinate runs only when this and the workspace's
own `pollinate.enabled` are both true, and every workspace starts with its
own switch off, so `true` runs nothing until a workspace opts in. Recommend
keeping the shipped `true`. Tell the owner that `false` stops Pollinate in
every workspace on the server, including ones whose own switch is on, and
that a workspace is turned on with `deploy/POLLINATE_SAFETY_CHECKLIST.md`.
Leave `background_worker.enabled: true`. The file is tracked in Git, so
these edits are local changes; keep them to the switches so later pulls merge
cleanly.

**5. Upload-link secret.** If `OPAL_UPLOAD_TOKEN_SECRET` is not set, the
server makes a new random secret each time it starts, and every upload link
issued before a restart stops working. Recommend setting it.

**6. Backups.** `store/` is the only state that cannot be rebuilt. Ask where
snapshots go (EBS snapshot, S3, the machine's own backup) and how often.

**7. Researchers' Claude Desktop: AI gateway or claude.ai accounts.** This
is the owner's decision, not each researcher's: researchers often do not know
what a gateway is, and the client installer (Step 9) never asks them. Ask
whether the researchers' organization runs Claude Desktop through its own AI
gateway, and if so, its `https://` URL. This is separate from decision 3,
which is how the server itself reaches Claude. It sets Claude Desktop's mode,
and so how the installer connects each researcher:

| | AI gateway (third-party mode) | claude.ai accounts (standard mode) |
|---|---|---|
| Connection | An organization plugin, installed for all users | A bridge entry in the researcher's own Claude config |
| Tool permissions | Every tool always allowed, by policy | Set once by hand; the installer opens the page |
| On each researcher's computer | Administrator rights once, and their own gateway API key | Node.js 18+ |
| Node.js | Only for an `http://` server | Always |

Recommend claude.ai accounts unless the organization already gives
researchers a gateway; a gateway also changes how Claude Desktop works for
everything else on that computer. Claude Desktop stops waiting for a tool call
after about 4 minutes, so long `run_investigation` calls can time out. claude.ai
in a web browser works only with an `https://` URL, added by hand as a custom
connector.

Workspaces and tool bundles are not decided here. The owner sets them up
after the server runs.

## Step 2: Check that the host can serve, before anything else

Do this right after the decisions, before installing or configuring anything,
whenever other computers will connect to the host directly: the bridge on a
VPN or campus network, or an own domain served from this host. Skip it for
the same-machine setup. For ngrok on a Windows host, run only the ngrok part
(below). A failure here changes the URL decision, so find out first.

The test needs a second computer on the network researchers will use, with
both computers connected the way researchers will be (on the VPN, for a VPN
setup); a machine connecting to itself never leaves the machine. Ask the owner
which computer that will be before starting.

**On a Windows host,** run `scripts/mycelium-network-check.ps1` in Windows
PowerShell; it needs nothing installed, WSL included, and installs nothing.
From inside WSL the same script runs as
`powershell.exe -ExecutionPolicy Bypass -File "$(wslpath -w scripts/mycelium-network-check.ps1)"`.
It prints the Windows build, WSL and its distributions, administrator rights,
whether IT manages the machine (domain or Entra ID), each network address
(marking VPN adapters), proxy settings and the effective firewall settings,
including IT policy. It checks ngrok too: whether this computer reaches
ngrok's servers without TLS inspection, and whether ngrok links open from this
network. Then it listens on the port (`-Port <port>`; 8766 when left out) and
prints, for each address, what to run on the second computer: the same script
with `-Mode client -Address <address> -Port <port>`, or
`curl -m 5 http://<address>:<port>/` on a Mac. A connection that gets through
ends the wait. It ends with a verdict for incoming connections and for ngrok,
and saves a report on the Desktop (`mycelium-network-check-server-<computer>-<time>.txt`).

Run it yourself, in this order:

1. **The checks, without the listener:** `-NoListener`. No second computer
   and no administrator rights are needed; the effective firewall settings are
   readable without them. Read the report with the owner. For the ngrok route
   this is the whole test, together with step 3's link check.
2. **The listener,** as a background command with `-ListenMinutes 5`. With no
   console, its "press Enter" shortcut is off, so it waits until a connection
   arrives or the time runs out, then checks the firewall log. While it waits,
   give the owner the exact line from its output for the second computer, and
   wait for the background command to finish rather than for the owner.
3. **On the second computer,** someone runs that line. A Windows second
   computer runs the script in client mode, which also checks that ngrok links
   open there; copy the script to it first.
4. **Only if it failed without a clear cause** (the log could not be read, or
   the machine blocks inbound connections by default and has no rule for the
   port): ask the owner to run it once in an Administrator PowerShell with
   `-AddTemporaryRule`, which adds an inbound rule for the port and removes it
   at the end. That opens a port, so it needs the owner's approval. Give the
   exact command, with the full path to the script, and read the newest report
   on the Desktop yourself when the owner says it is done.

- Read the verdict with the owner. A `DROP` entry in the firewall log means the
  machine's firewall blocked it; if `AllowLocalFirewallRules` is `False`, IT
  policy ignores rules added on the machine, and the owner needs an inbound
  exception from IT for the port. No entry at all means the network or VPN
  dropped the request before it reached the machine, and no change on the
  machine helps.

**On a Linux or macOS host,** start a listener yourself as a background
command, `python3 -m http.server <port>`, and give the owner the line for the
second computer: `curl -m 5 http://<host address>:<port>/` (any HTTP reply
passes). The listener's own output shows whether the request arrived; stop it
afterwards. If it fails, check the host firewall before blaming the network: `sudo ufw status` or `sudo firewall-cmd --list-all`
on Linux; on macOS, `/usr/libexec/ApplicationFirewall/socketfilterfw --getglobalstate`,
which may ask the owner to allow Python. On EC2, the security group must allow
the port from the researchers' addresses.

If the test fails, stop. Report what failed and which layer stopped it, and go
back to the URL decision: ngrok needs no inbound connection, or the owner can
choose a host on a network that accepts incoming connections. A failed test
rules out the bridge on that network, and nothing has been installed yet.

## Step 3: Windows hosts: prepare WSL

The server runs inside WSL2 on Windows (decision 1). In Claude Code on Windows
itself, outside WSL, this session can only check and prepare; the server's own
checkout and the rest of this skill run inside WSL. Skip this step when you
are already inside WSL and Step 4 finds what it needs.

1. **Check, read-only:** the Windows build (`[Environment]::OSVersion.Version`;
   mirrored networking, which the bridge on a network needs, requires build
   22621 or later), whether WSL and a distribution are installed (Step 2's
   report lists both), whether virtualization is enabled
   (`(Get-CimInstance Win32_Processor).VirtualizationFirmwareEnabled`), free
   disk, and administrator rights. Run these yourself. Never run `wsl.exe` to
   find out whether WSL is installed: where it is missing, the built-in
   `wsl.exe` installs WSL on its own after a 60-second prompt. Check for
   `%ProgramFiles%\WSL\wsl.exe` first; only when it exists is `wsl -l -v` safe.
2. **Tell the owner what to install and the steps to take,** in this order.
   The owner runs them; installing WSL needs administrator rights and a
   restart, so ask before running any of them yourself:
   1. In an Administrator PowerShell: `wsl --install -d Ubuntu-24.04`, then
      restart Windows. Windows starts as usual; then open Ubuntu from the Start
      menu and create a Linux user name and password.
   2. For the bridge on a network: create `%UserProfile%\.wslconfig` with
      `[wsl2]` and `networkingMode=mirrored`, run `wsl --shutdown`, and reopen
      Ubuntu. Step 7 has the firewall settings that go with it.
   3. In Ubuntu: `sudo apt update && sudo apt install -y git python3.12-venv curl`.
   4. In Ubuntu, install Claude Code: `curl -fsSL https://claude.ai/install.sh | bash`.
   5. In Ubuntu, clone the repository into the Linux home folder, not under
      `/mnt/c`: `git clone <repo-url> opal`. A Git host that needs SSH needs a
      key first (`ssh-keygen -t ed25519`, then add `~/.ssh/id_ed25519.pub` to
      the Git host).
   6. In Ubuntu: `cd ~/opal && claude`, and ask it to continue the server
      setup.
3. **Hand over the decisions.** Before the owner leaves this session, write the
   Step 1 answers and the Step 2 result, with no secrets, to
   `%UserProfile%\mycelium-server-setup.md`. Inside WSL it is
   `/mnt/c/Users/<Windows user>/mycelium-server-setup.md`. When this skill
   starts inside WSL, look for that file first, show the owner what it says,
   and continue from it instead of asking again.

## Step 4: Preflight, read-only

Check before you change anything, and report what you find:

- OS and version, CPU, RAM, free disk, `python3 --version` (the reference
  environment uses 3.12), `git`.
- Whether the chosen port is already in use.
- Outbound access to the Claude provider, without a key and without an LLM
  call: `curl -sS -o /dev/null -w '%{http_code}\n' https://api.anthropic.com/`,
  or for Bedrock `https://bedrock-runtime.<region>.amazonaws.com/`. Any HTTP
  status, even 404, means the host answers; a timeout or connection error means
  the network or a proxy blocks it, and the server cannot work from here until
  that is solved. Check ngrok the same way if chosen (Step 2's Windows report
  already covers it).
- On EC2: the security group's inbound rules, the IAM role, and how the
  owner reaches the instance (SSH or SSM).

## Step 5: Install

On Linux, macOS or WSL2:

```bash
git clone <repo-url> opal && cd opal
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

Write the decided variables to `.env` at the repo root, mode 600:
`OPAL_LLM_PROVIDER` and `ANTHROPIC_API_KEY`, or `AWS_BEARER_TOKEN_BEDROCK` or
`AWS_PROFILE`, `NGROK_AUTHTOKEN`,
`OPAL_PUBLIC_BASE_URL`, `OPAL_UPLOAD_TOKEN_SECRET`, and region or model
overrides. Optional: `NCBI_EUTILS_EMAIL`. The owner enters the secret values
themselves; you check they are present without printing them.

If any workspace will use its own credential (decision 3), its keys go in
`~/.config/mycelium/credentials/` of the server's user; to keep them elsewhere,
set `OPAL_CREDENTIALS_DIR` in `.env` now. Each key is stored later, when its
workspace is set up, with `scripts/store_credential.py`, which creates the
folder at mode 700 and the key file at mode 600. The server refuses a key file
other accounts can read.

Only the systemd unit reads `.env`. `opalctl` and a manual `run_server.py`
do not, so export the variables in the shell that starts them
(`set -a; source .env; set +a`).

## Step 6: Keep it running

- **EC2 (Amazon Linux):** follow "First-time install" in `deploy/README.md`.
  The unit assumes `/home/ec2-user/opal` and user `ec2-user`, and its
  `ExecStart` passes `--port 8766`; change that for another port, because
  `OPAL_PORT` in `.env` does not reach it.
- **Other Linux, including WSL2:** copy `deploy/opal-server.service` and
  change `User`, `Group`, `WorkingDirectory`, `EnvironmentFile` and
  `ExecStart` to the local paths, with `--port <port>` in `ExecStart`. Then
  `sudo systemctl enable --now opal-server`. On WSL2, systemd must be
  enabled in `/etc/wsl.conf`, and WSL itself stops when Windows shuts it
  down. `wsl --shutdown` also stops the server and any agent session inside
  WSL, so save notes to a file before running it. Whether the server stays
  up with no Ubuntu window open, and starts after a Windows restart, is
  untested. Tell the owner this.
- **A manual `run_server.py --port <port>` started from your own shell:**
  detach it with `nohup setsid … < /dev/null &`, or it ends when your shell
  does.
  `opalctl` already does this.
- **macOS:** `OPAL_PORT=<port> scripts/opalctl start` (`--no-ngrok` if they
  aren't using ngrok; `OPAL_PORT` can be left out for 8766). Tell the owner it stops on reboot and logout, and stop the Mac
  sleeping (Energy settings or `caffeinate -s`). If it must survive a
  reboot, a launchd agent is new work: propose it, don't improvise one.
- **Native Windows:** the server does not start there (the `fcntl`
  imports). Use WSL2, or stop and discuss a port as new work.

## Step 7: The URL

- **ngrok:** `run_server.py` starts the tunnel and writes the URL to
  `store/opal-server.url`.
- **Own domain:** run with `--no-ngrok` and put the reverse proxy in front of
  `localhost:<port>`. Turn response buffering off, because SSE needs streaming
  (`flush_interval -1` in Caddy, `proxy_buffering off` in nginx). Write the
  public `/sse` URL to `store/opal-server.url` yourself; `opalctl status` and
  the release script read it.
- **No https (local bridge):** run with `--no-ngrok`. On the same machine,
  the bridge URL is `http://localhost:<port>/sse` and nothing else is needed.
  On a private network, open the port to that network in the host firewall,
  set `OPAL_PUBLIC_BASE_URL=http://<server address>:<port>` so upload links
  point to the server rather than `localhost`, and write
  `http://<server address>:<port>/sse` to `store/opal-server.url`.

  A server inside WSL2 is not reachable from other machines by default.
  Mirrored networking works (verified on Windows 11 build 26200), set up in
  Step 3: check that `wslinfo --networking-mode` prints `mirrored`. It needs
  Windows 11 22H2 (build 22621) or later; a `netsh portproxy` rule is the
  untested alternative on older builds. Then, in an Administrator PowerShell:

  ```powershell
  Get-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}'
  Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow
  New-NetFirewallRule -DisplayName "Mycelium <port>" -Direction Inbound -Protocol TCP -LocalPort <port> -Action Allow -Profile Domain,Private
  ```

  Record the `DefaultInboundAction` the first command prints (it may be
  `NotConfigured`, not `Block`), so the owner can restore it. That is the
  machine's own setting; IT policy can still override it, which the Step 2
  test shows. WSL adds its own firewall layer, which the Step 2 test on
  Windows did not cover, so repeat the test from inside WSL before starting
  the server: run `python3 -m http.server <port>` in Ubuntu and `curl` it from
  the second computer. From Windows, check the server on `localhost`; the
  machine's own network address may not answer from the same machine even
  when other computers can reach it.

## Step 8: Verify

1. The server is running: `systemctl status opal-server` or `opalctl status`.
2. The local endpoint answers: `curl -sN -m 3 http://localhost:<port>/sse`
   returns an `endpoint` event.
3. The URL researchers will use gives the same answer, from a machine other
   than the host (skip on the same-machine setup).
4. The server reaches Claude with its credentials: run
   `venv/bin/python scripts/check_llm.py`. It loads `.env` as the systemd unit
   does, prints the provider, the model and which credential variables are set
   (names only), checks that the provider's host answers, and sends one short
   request through the server's own `llm_call`. It ends with `OK` and the time
   taken, or `FAIL` with the likely cause: a missing variable, a rejected key
   or token, no access to the model or the model not enabled in the region, a
   refused request, or a blocked network. That request is a real, billed LLM
   call, so ask the owner first; `--reachability-only` checks the host without
   it. Fix a failure before going on: every investigation and session review
   depends on this. With `auth.require_workspace_credential: true` the script
   still checks the shared credential, which setup work uses. A workspace's own
   credential is checked later, when the workspace is set up, with
   `scripts/check_llm.py --workspace <workspace_id>`.

Checking a client connection is part of Step 9.

## Step 9: Build and test the client installer

Researchers connect with an installer built for this server. The scripts in
`client-install/` are the same for every server; `scripts/build_client_installer.py`
writes the server's details and the owner's gateway decision into
`client.conf` and zips the folder. Read `client-install/README.md` for what
the installer changes on a researcher's computer.

1. Build it, with the URL from Step 7 and the decision from Step 1.7:

   ```bash
   venv/bin/python scripts/build_client_installer.py --url <researchers' /sse URL> --no-gateway
   venv/bin/python scripts/build_client_installer.py --url <researchers' /sse URL> --gateway-url https://<gateway>
   ```

   The URL is the one researchers use, not `localhost`, unless the server and
   its only user share one machine. Keep the default names (`mycelium-mcp`,
   plugin `mycelium`), unless researchers also connect to another Mycelium
   server: then pass `--server-name` and `--plugin-name`, because a second
   package with the same names replaces the first server's connection. The zip
   lands in `dist/`, which Git ignores.
2. Check the contents: `client.conf` holds the URL, the names, `GATEWAY_URL`
   and the tool list, and no secret. A gateway API key is typed by each
   researcher; never put one in the package.
3. Test it on one researcher's computer, or the owner's, with the owner
   watching: first `--dry-run` (macOS) or `-DryRun` (Windows), then a real
   run. It should end with `connected with 33 tools` (the count of the
   server's public tools). Then make one tool call that needs no LLM, for
   example `workspace_files(op='list')` in a workspace that exists; a call on
   a new workspace id creates that workspace. In standard mode, set the tools
   to always allow on the page the installer opens.
4. If the installer stops, its log is in `~/Library/Logs/Mycelium/` (macOS) or
   `%LOCALAPPDATA%\Mycelium\Logs` (Windows). The first bridge start can take
   a minute.

The installer was tested end to end on macOS in all four combinations of
`http`/`https` and gateway/no gateway, and with a gateway set up on a clean
machine. The Windows scripts were tested on a Windows computer connecting to a
server running on Windows; other Windows combinations are untested, so test
on one researcher's Windows computer before sending the package widely.

## Step 10: Hand off

Report the host, the URL, how the server is kept running, which secrets are
present (names only), who pays for each workspace's LLM calls (decision 3),
the backup plan, and any decision that was deferred.
Then point the owner to:

- the workspace-setup skill, to create their first workspace and add any tool
  bundles;
- `bundles/README.md`, for bundles that call an external service. No
  credentials ship with the repository; such a bundle (for example `ttym`,
  which needs a BioCyc account) works only with the owner's own account in
  its `.env`;
- the client installer zip from Step 9, which the owner sends to the
  researchers: macOS researchers run `macos/install.sh`, Windows researchers
  double-click `windows\Install.cmd`. "Connecting without the installer" in
  `INSTALL.md` is the manual fallback.

## Never

- Reuse another deployment's URL, ngrok account, AWS credentials, store,
  workspaces or bundles.
- Publish the URL anywhere public, or commit it.
- Print, log or commit a secret, or copy one into the chat. A client
  installer package never holds one.
- Expose the server port directly to the internet without TLS.
- Run two launchers on one host.
- Present native Windows or an untested setup (launchd, `netsh portproxy`)
  as supported.
