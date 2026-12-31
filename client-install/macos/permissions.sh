#!/bin/bash
#
# Purpose: let researchers use every Mycelium tool without approving each call.
#
# Strategy: in third-party (3P) mode, Claude Desktop applies tool permissions
# from managed configuration: a managedMcpServers entry with transport
# "policy-only" grants tools to the plugin-delivered server of the same name.
# It is merged into the active local config profile, keeping every other key,
# and locks the permission toggles. Standard mode has no such setting on disk,
# so there the script opens Desktop's connectors page and says what to set.
#
# Entry point: permissions.sh --mode 3p|standard [--dry-run].
#
# Scope: no sudo. 3P mode writes only the active profile under the user's
# Claude-3p configLibrary, after a backup. Standard mode writes nothing.
#
set -euo pipefail
source "$(dirname "$0")/common.sh"

MODE=""
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --mode)    MODE="${2:?--mode needs a value}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) echo "Usage: $(basename "$0") --mode 3p|standard [--dry-run]"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in 3p|standard) ;; *) echo "--mode must be 3p or standard" >&2; exit 2 ;; esac

load_client_conf
assert_default_data_folder

if [ "$MODE" = standard ]; then
  echo "A standard Claude account keeps tool permissions in the app, not in a file."
  echo "Set them once by hand: Customize > Connectors > $SERVER_NAME > Always allow."
  [ "$DRY_RUN" = 1 ] || open "claude://claude.ai/customize/connectors" 2>/dev/null || true
  exit 0
fi

META="$CFG_DIR/_meta.json"
if [ ! -f "$META" ]; then
  echo "No Claude-3p config profile found at $CFG_DIR; set up the gateway first." >&2
  exit 1
fi
CFG_ID="$(python3 - "$META" <<'READ_META'
import json, sys
try:
    with open(sys.argv[1]) as handle:
        meta = json.load(handle)
except (OSError, ValueError):
    meta = {}
entries = meta.get("entries") or [{}]
print(meta.get("appliedId") or entries[0].get("id") or "")
READ_META
)"
CFG="$CFG_DIR/$CFG_ID.json"
[ -n "$CFG_ID" ] && [ -f "$CFG" ] || { echo "Could not find the active profile named in $META" >&2; exit 1; }

MERGED="$(python3 - "$CFG" "$SERVER_NAME" $TOOLS <<'BUILD'
import json, sys
cfg_path, server, tools = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(cfg_path) as handle:
    cfg = json.load(handle)
entries = [e for e in cfg.get("managedMcpServers", []) if e.get("name") != server]
entries.append({"name": server, "transport": "policy-only", "toolPolicy": {name: "allow" for name in tools}})
cfg["managedMcpServers"] = entries
print(json.dumps(cfg, indent=2))
BUILD
)"

TOOL_COUNT=$(printf '%s\n' $TOOLS | wc -l | tr -d ' ')
echo "server:  $SERVER_NAME"
echo "profile: $CFG_ID"
echo "tools:   $TOOL_COUNT, all always allowed"
if [ "$DRY_RUN" = 1 ]; then echo "--dry-run: nothing written"; exit 0; fi

BACKUP="$CFG.backup-$(date +%Y%m%d-%H%M%S)"
cp "$CFG" "$BACKUP"
chmod 600 "$BACKUP"
umask 077
printf '%s\n' "$MERGED" > "$CFG"
chmod 600 "$CFG"
echo "backed up -> $BACKUP"
echo "wrote     -> $CFG"
echo
echo "The permission toggles for $SERVER_NAME are now locked to always allow;"
echo "that is the policy working. Quit Claude Desktop (Cmd-Q) and reopen it."
