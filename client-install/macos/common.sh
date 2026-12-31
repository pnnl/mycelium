# Purpose: the settings, paths and checks the macOS client scripts share.
#
# Strategy: every script sources this file. It reads the server details from
# client.conf at the package root (written by scripts/build_client_installer.py),
# names the folders Claude Desktop uses in each mode, and holds the checks that
# must run before anything is written. Third-party (3P) mode is the one with an
# AI gateway; standard mode is a plain claude.ai account. The server's owner
# chose the mode when building the package: GATEWAY_URL set means 3P.
#
# Entry points: load_client_conf, assert_default_data_folder, bridge_args_json,
# resolve_bridge.

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLIENT_CONF="$PACKAGE_ROOT/client.conf"

# 3P mode keeps per-user data in Claude-3p and reads org plugins from /Library;
# standard mode keeps its config in Claude.
CFG_DIR="$HOME/Library/Application Support/Claude-3p/configLibrary"
ORG_PLUGINS="/Library/Application Support/Claude/org-plugins"
STANDARD_CONFIG="$HOME/Library/Application Support/Claude/claude_desktop_config.json"
LOG_3P="$HOME/Library/Logs/Claude-3p/main.log"
LOG_STANDARD="$HOME/Library/Logs/Claude/main.log"

# Reads KEY=VALUE lines without executing them, so a damaged or edited
# client.conf can never run code.
load_client_conf() {
  if [ ! -f "$CLIENT_CONF" ]; then
    echo "client.conf not found at $CLIENT_CONF" >&2
    echo "This folder must come from scripts/build_client_installer.py." >&2
    exit 1
  fi
  local key value
  while IFS='=' read -r key value; do
    case "$key" in
      SERVER_NAME) SERVER_NAME="$value" ;;
      SERVER_URL) SERVER_URL="$value" ;;
      PLUGIN_NAME) PLUGIN_NAME="$value" ;;
      NGROK_HEADER) NGROK_HEADER="$value" ;;
      GATEWAY_URL) GATEWAY_URL="$value" ;;
      TOOLS) TOOLS="$value" ;;
    esac
  done < <(grep -E '^[A-Z_]+=' "$CLIENT_CONF")
  : "${SERVER_NAME:?client.conf has no SERVER_NAME}"
  : "${SERVER_URL:?client.conf has no SERVER_URL}"
  : "${PLUGIN_NAME:?client.conf has no PLUGIN_NAME}"
  : "${TOOLS:?client.conf has no TOOLS}"
  NGROK_HEADER="${NGROK_HEADER:-0}"
  GATEWAY_URL="${GATEWAY_URL:-}"
}

# Claude Desktop honours CLAUDE_USER_DATA_DIR, which moves its data and logs
# away from the default paths these scripts read and write. That setup is out
# of scope: stop, rather than write config the app will never read. The
# variable only reaches the app when set for GUI launches, so check launchctl
# as well as this shell.
assert_default_data_folder() {
  local custom="${CLAUDE_USER_DATA_DIR:-$(launchctl getenv CLAUDE_USER_DATA_DIR 2>/dev/null || true)}"
  if [ -n "$custom" ]; then
    echo "Claude Desktop is set to use a custom data folder:" >&2
    echo "  CLAUDE_USER_DATA_DIR=$custom" >&2
    echo "This installer supports only the default location. Nothing was changed." >&2
    exit 1
  fi
}

# /usr/bin/python3 on a Mac without Apple's command line tools is a stub that
# opens an install dialog, so probe the tools, never the stub.
python_available() {
  local python
  python="$(command -v python3 || true)"
  [ -n "$python" ] || return 1
  [ "$python" != /usr/bin/python3 ] && return 0
  xcode-select -p >/dev/null 2>&1
}

server_is_http() { case "$SERVER_URL" in http://*) return 0 ;; *) return 1 ;; esac; }

# The mcp-remote arguments for this server, as a JSON array.
bridge_args_json() {
  python3 - "$SERVER_URL" "$(server_is_http && echo 1 || echo 0)" "$NGROK_HEADER" <<'ARGS'
import json, sys
url, is_http, ngrok = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
args = [url, "--transport", "sse-only"]
if is_http:
    args.append("--allow-http")
if ngrok:
    args += ["--header", "ngrok-skip-browser-warning: 1"]
print(json.dumps(args))
ARGS
}

# Finds Node 18 or later and the mcp-remote bridge, and sets BRIDGE_COMMAND,
# BRIDGE_ARGS_PREFIX (JSON) and BRIDGE_PATH for the server entry. Claude Desktop
# does not see a login shell's PATH (nvm, Homebrew), so every path is absolute.
# With INSTALL_BRIDGE=1 it installs mcp-remote globally when missing; if that
# fails it falls back to npx, which fetches the bridge at each start.
resolve_bridge() {
  local node major prefix
  node="$(command -v node || true)"
  if [ -z "$node" ]; then
    echo "Node.js is not installed. Install the LTS version from https://nodejs.org," >&2
    echo "then run this again." >&2
    return 1
  fi
  major="$("$node" -p 'process.versions.node.split(".")[0]')"
  if [ "$major" -lt 18 ]; then
    echo "Node.js $("$node" --version) is too old; the bridge needs 18 or later." >&2
    return 1
  fi
  echo "node:       $node ($("$node" --version))"
  BRIDGE_PATH="$(dirname "$node"):/usr/bin:/bin"

  prefix="$(npm prefix -g 2>/dev/null || true)"
  if [ -n "$prefix" ] && [ ! -x "$prefix/bin/mcp-remote" ] && [ "${INSTALL_BRIDGE:-0}" = 1 ]; then
    echo "installing mcp-remote (npm install -g mcp-remote)"
    npm install -g mcp-remote >/dev/null 2>&1 || echo "  global install failed; using npx instead"
  fi
  if [ -n "$prefix" ] && [ -x "$prefix/bin/mcp-remote" ]; then
    BRIDGE_COMMAND="$prefix/bin/mcp-remote"
    BRIDGE_ARGS_PREFIX='[]'
    echo "bridge:     $BRIDGE_COMMAND"
  else
    BRIDGE_COMMAND="$(dirname "$node")/npx"
    BRIDGE_ARGS_PREFIX='["-y", "mcp-remote"]'
    echo "bridge:     $BRIDGE_COMMAND -y mcp-remote (fetched at each start)"
  fi
}

# The full stdio server entry for the bridge, as JSON.
bridge_entry_json() {
  python3 - "$BRIDGE_COMMAND" "$BRIDGE_ARGS_PREFIX" "$(bridge_args_json)" "$BRIDGE_PATH" <<'ENTRY'
import json, sys
command, prefix, args, path = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4]
print(json.dumps({"command": command, "args": prefix + args, "env": {"PATH": path}}, indent=2))
ENTRY
}

# Prints the content type the server answers with on its SSE endpoint, the way
# Claude Desktop's client sees it; empty when unreachable.
probe_content_type() {
  local extra=()
  [ "$NGROK_HEADER" = 1 ] && extra=(-H "ngrok-skip-browser-warning: 1")
  curl -s -o /dev/null -D - --max-time 10 \
    -H "Accept: text/event-stream" \
    -A "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36" \
    ${extra[@]+"${extra[@]}"} "$SERVER_URL" 2>/dev/null | tr -d '\r' \
    | awk 'tolower($1)=="content-type:"{print $2; exit}'
}
