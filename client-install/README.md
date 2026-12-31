# Mycelium client installer

Connects a researcher's Claude Desktop to one Mycelium server. The server's owner
builds this folder with `scripts/build_client_installer.py` and sends it to the
researchers. The owner also decides whether researchers use an AI gateway
(`--gateway-url <url>`) or sign in with claude.ai accounts (`--no-gateway`),
and the script writes that choice into `client.conf` with the server's
details. Researchers are never asked.

## For researchers

- **macOS:** open Terminal in this folder and run `macos/install.sh`.
- **Windows:** double-click `windows\Install.cmd`.

The installer checks that the server answers and shows a plan. It asks before
changing anything, restarts Claude Desktop after asking, and waits until the
server reports connected. With a gateway, it asks for your gateway API key,
unless that gateway is already set up on this computer. `--dry-run` (macOS) or
`-DryRun` (Windows) runs every step and changes nothing.

If this computer already uses a different gateway, the installer says so and
asks before switching, because the gateway serves all of Claude Desktop, not
only Mycelium. If the package has no gateway but this computer has one set up, it
warns and adds the claude.ai connection anyway.

You need:

- Claude Desktop, installed and signed in.
- **Without a gateway, or for an `http://` server:** Node.js 18 or later, from
  [nodejs.org](https://nodejs.org) (the macOS installer or the Windows
  `.msi`).
- **With a gateway:** your API key for that gateway, and administrator rights
  for one step.
- On macOS, Python 3 from Apple's command line tools (`xcode-select --install`).

## What it changes

Claude Desktop's mode decides how it reaches the server:

| | With a gateway (third-party mode) | Without a gateway (claude.ai account) |
|---|---|---|
| Connection | An organization plugin, installed for all users | An entry in your own `claude_desktop_config.json` that runs the `mcp-remote` bridge |
| `https://` server | The plugin connects by URL | The bridge connects by URL |
| `http://` server | The plugin runs the bridge | The bridge, with `--allow-http` |
| Tool permissions | Every Mycelium tool set to always allowed, by policy; the toggles are then locked | Set once by hand: Customize, Connectors, the server, **Always allow**. The installer opens that page |
| Administrator rights | Once, for the plugin | Not needed |

Files it writes:

| | macOS | Windows |
|---|---|---|
| Gateway profile | `~/Library/Application Support/Claude-3p/configLibrary/` | `%LOCALAPPDATA%\Claude-3p\configLibrary\` |
| Organization plugin | `/Library/Application Support/Claude/org-plugins/<plugin>/` | `C:\Program Files\Claude\org-plugins\<plugin>\` |
| Bridge entry | `~/Library/Application Support/Claude/claude_desktop_config.json` | `%APPDATA%\Claude\claude_desktop_config.json`, or the packaged app's `LocalCache\Roaming\Claude\` folder |
| Install log | `~/Library/Logs/Mycelium/` | `%LOCALAPPDATA%\Mycelium\Logs\` |

Every file it edits is copied to a timestamped `.backup-<time>` first, and
only the Mycelium entries change. The bridge is installed with
`npm install -g mcp-remote`; if that fails, the entry uses `npx -y mcp-remote`,
which fetches it at each start. Setting up a gateway also turns Claude
Desktop's telemetry off. The API key is typed hidden and is never written to
the install log.

## Undo

- **Connection:** `macos/connect.sh --mode 3p|standard --uninstall`, or
  `windows\connect.ps1 -Mode 3p|standard -Uninstall`.
- **Gateway and tool permissions:** copy the profile backup the installer
  printed back over the profile, then restart Claude Desktop.

## The scripts

`install` runs these in order. Each also runs on its own, with `--help`.

| Script | Does |
|---|---|
| `gateway` | Points Claude Desktop at an AI gateway (third-party mode) |
| `connect` | Adds the connection for the chosen mode |
| `permissions` | Sets the tool policy (third-party mode), or opens the connectors page |

They stay separate because they fail differently. A broken gateway setting
can stop Claude Desktop from starting at all; a broken connection only makes
Mycelium unavailable.

## Not supported

- A Claude Desktop data folder moved with `CLAUDE_USER_DATA_DIR`. The scripts
  stop without changing anything.
- claude.ai in a web browser. It needs an `https://` server, added by hand as
  a custom connector.
