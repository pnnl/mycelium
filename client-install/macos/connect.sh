#!/bin/bash
#
# Purpose: connect Claude Desktop to the Mycelium server named in client.conf.
#
# Strategy: how Desktop reaches a server depends on its mode. In third-party
# (3P) mode, the one with an AI gateway, the server is installed as an
# organization plugin under /Library, which Desktop installs on launch and
# which the tool-permission policy can cover; an https server goes in by URL,
# an http server through the local mcp-remote bridge. In standard mode the
# server is an entry in the user's claude_desktop_config.json that runs the
# bridge, for http and https alike, because a standard account accepts only
# https custom connectors and those cannot be added by script. The endpoint is
# checked before anything is written.
#
# Entry point: connect.sh --mode 3p|standard [--dry-run | --uninstall].
#
# Scope: 3P mode writes under /Library (sudo, one password prompt). Standard
# mode writes only the user's own Claude config, after a backup. Neither
# touches the AI gateway settings or any Cowork project.
#
set -euo pipefail
source "$(dirname "$0")/common.sh"

MODE=""
ACTION="install"
DRY_RUN=0

usage() {
  cat <<USAGE
Usage: $(basename "$0") --mode 3p|standard [options]

  --mode 3p         Desktop uses an AI gateway: install an organization plugin.
  --mode standard   Desktop uses a claude.ai account: add a config entry.
  --uninstall       Remove what this script installed in that mode.
  --dry-run         Print what would be written and change nothing.
  -h, --help        This message.
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)      MODE="${2:?--mode needs a value}"; shift 2 ;;
    --uninstall) ACTION="uninstall"; shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
case "$MODE" in 3p|standard) ;; *) usage >&2; exit 2 ;; esac

load_client_conf
assert_default_data_folder
PLUGIN_DIR="$ORG_PLUGINS/$PLUGIN_NAME"

# Merges or removes this server's entry in claude_desktop_config.json,
# keeping every other key. Prints the resulting file.
standard_config_json() {
  python3 - "$STANDARD_CONFIG" "$SERVER_NAME" "$1" "${2:-}" <<'MERGE'
import json, sys
path, name, action, entry = sys.argv[1:5]
try:
    with open(path) as handle:
        config = json.load(handle)
except FileNotFoundError:
    config = {}
servers = config.setdefault("mcpServers", {})
if action == "remove":
    servers.pop(name, None)
else:
    servers[name] = json.loads(entry)
print(json.dumps(config, indent=2))
MERGE
}

write_standard_config() {
  local merged="$1"
  if [ -f "$STANDARD_CONFIG" ]; then
    local backup="$STANDARD_CONFIG.backup-$(date +%Y%m%d-%H%M%S)"
    cp "$STANDARD_CONFIG" "$backup"
    echo "backed up -> $backup"
  fi
  mkdir -p "$(dirname "$STANDARD_CONFIG")"
  printf '%s\n' "$merged" > "$STANDARD_CONFIG"
  echo "wrote     -> $STANDARD_CONFIG"
}

# ------------------------------------------------------------------ uninstall

if [ "$ACTION" = uninstall ]; then
  if [ "$MODE" = standard ]; then
    merged="$(standard_config_json remove)"
    [ "$DRY_RUN" = 1 ] && { printf '%s\n' "$merged"; echo "--dry-run: nothing written"; exit 0; }
    write_standard_config "$merged"
  else
    if [ ! -e "$PLUGIN_DIR" ]; then echo "not installed: $PLUGIN_DIR"; exit 0; fi
    [ "$DRY_RUN" = 1 ] && { echo "would remove $PLUGIN_DIR"; exit 0; }
    sudo rm -rf "$PLUGIN_DIR"
    if [ -e "$PLUGIN_DIR" ]; then echo "FAILED to remove $PLUGIN_DIR" >&2; exit 1; fi
    echo "removed $PLUGIN_DIR"
  fi
  echo "Quit Claude Desktop (Cmd-Q) and reopen it."
  exit 0
fi

# ---------------------------------------------------------------- preflight

echo "preflight"
ctype="$(probe_content_type || true)"
printf '  endpoint      %s\n' "$SERVER_URL"
printf '  content-type  %s\n' "${ctype:-<no response>}"
case "$ctype" in
  text/event-stream*) echo "  -> the server answers" ;;
  "")
    echo "  -> the server is unreachable. Is it running, and are you on the right network or VPN?" >&2
    exit 1 ;;
  *)
    echo "  -> wrong content type; Claude Desktop would refuse this endpoint." >&2
    echo "     Check that the URL ends in /sse and that the Mycelium server is running." >&2
    exit 1 ;;
esac

# A bridge is needed everywhere except a 3P plugin for an https server.
if [ "$MODE" = standard ] || server_is_http; then
  INSTALL_BRIDGE=$([ "$DRY_RUN" = 1 ] && echo 0 || echo 1)
  resolve_bridge || exit 1
  SERVER_ENTRY="$(bridge_entry_json)"
else
  SERVER_ENTRY="$(python3 - "$SERVER_URL" "$NGROK_HEADER" <<'URL_ENTRY'
import json, sys
entry = {"type": "sse", "url": sys.argv[1]}
if sys.argv[2] == "1":
    entry["headers"] = {"ngrok-skip-browser-warning": "1"}
print(json.dumps(entry, indent=2))
URL_ENTRY
)"
fi

# ---------------------------------------------------------- standard mode

if [ "$MODE" = standard ]; then
  merged="$(standard_config_json set "$SERVER_ENTRY")"
  echo
  echo "will set mcpServers.$SERVER_NAME in $STANDARD_CONFIG:"
  printf '%s\n' "$SERVER_ENTRY" | sed 's/^/  /'
  if [ "$DRY_RUN" = 1 ]; then echo; echo "--dry-run: nothing written"; exit 0; fi
  echo
  write_standard_config "$merged"
  echo
  echo "Next: quit Claude Desktop (Cmd-Q) and reopen it."
  exit 0
fi

# ---------------------------------------------------------------- 3P mode

# A plugin at the same URL as an already-installed uploaded one is deduped by
# the app, and the loser's server is overridden with no-ops. Our own org
# install is not a conflict: re-running replaces it in place.
conflict="$(python3 - "$HOME/Library/Application Support/Claude-3p/local-agent-mode-sessions" "$PLUGIN_NAME" <<'FIND_CONFLICT'
import glob, json, os, sys
root, plugin_name = sys.argv[1], sys.argv[2].lower()
for registry in glob.glob(os.path.join(root, "*", "*", "cowork_plugins", "installed_plugins.json")):
    try:
        with open(registry) as handle:
            installed = json.load(handle).get("plugins", {})
    except (OSError, ValueError):
        continue
    for key in installed:
        name, _, marketplace = key.partition("@")
        if marketplace != "org-provisioned" and plugin_name in name.lower():
            print(key)
            sys.exit(0)
FIND_CONFLICT
)"
if [ -n "$conflict" ]; then
  echo "CONFLICT: $conflict is already installed as an uploaded plugin." >&2
  echo "Remove it from Customize > Plugins first, then run this again." >&2
  exit 1
fi

VERSION="$(date -u +%Y%m%d-%H%M%S)"
MCP_JSON="$(python3 - "$SERVER_NAME" "$SERVER_ENTRY" <<'MCP'
import json, sys
print(json.dumps({"mcpServers": {sys.argv[1]: json.loads(sys.argv[2])}}, indent=2))
MCP
)"
PLUGIN_JSON="$(python3 - "$PLUGIN_NAME" "$VERSION" <<'PLUGIN'
import json, sys
print(json.dumps({
    "name": sys.argv[1],
    "version": sys.argv[2],
    "description": "Mycelium AI data scientist. Connects Claude to a Mycelium workspace server.",
    "author": {"name": "Mycelium"},
    "installationPreference": "auto_install",
}, indent=2))
PLUGIN
)"

echo
echo "will write $PLUGIN_DIR"
echo "  .claude-plugin/plugin.json:"; printf '%s\n' "$PLUGIN_JSON" | sed 's/^/    /'
echo "  .mcp.json:";                  printf '%s\n' "$MCP_JSON" | sed 's/^/    /'
if [ "$DRY_RUN" = 1 ]; then echo; echo "--dry-run: nothing written"; exit 0; fi

# Staged as the user, then put in place by one sudo call, so the password is
# asked for once.
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT
mkdir -p "$STAGING/.claude-plugin"
printf '%s\n' "$PLUGIN_JSON" > "$STAGING/.claude-plugin/plugin.json"
printf '{"version": "%s"}\n' "$VERSION" > "$STAGING/version.json"
printf '%s\n' "$MCP_JSON" > "$STAGING/.mcp.json"

echo
sudo /bin/sh -c 'rm -rf "$1" && mkdir -p "$1" && cp -R "$2/." "$1/" && chown -R root:wheel "$1" && chmod -R go-w,a+rX "$1"' \
  sh "$PLUGIN_DIR" "$STAGING"
for f in .claude-plugin/plugin.json version.json .mcp.json; do
  if [ ! -f "$PLUGIN_DIR/$f" ]; then
    echo "FAILED to write $PLUGIN_DIR/$f (was the Mac password entered?)" >&2
    exit 1
  fi
done
echo "wrote $PLUGIN_DIR (version $VERSION)"
echo
echo "Next: quit Claude Desktop (Cmd-Q) and reopen it. The plugin installs and connects itself."
