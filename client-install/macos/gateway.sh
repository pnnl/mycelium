#!/bin/bash
#
# Purpose: point one user's Claude Desktop at an AI gateway (third-party mode).
#
# Strategy: Claude Desktop reads third-party settings from a per-user JSON
# profile under its 3P support directory, selected by a sibling _meta.json.
# This script amends the active profile in place rather than writing a fresh
# one, so unrelated settings already present survive. The two telemetry
# disable flags are an exception: they are set true on every run regardless of
# what the profile held before. The API key is read at run time, hidden, and is
# never stored in this file, passed as an argument, or echoed. The gateway URL
# is the one the server's owner set in client.conf, unless --url overrides it.
#
# Entry point: run it with no arguments for the interactive path, or --dry-run
# to see the resulting profile without writing anything. --help lists options.
#
# Scope: no sudo, and nothing outside the invoking user's home -- the 3P
# configLibrary directory, plus ~/.local/bin and the login keychain only when
# --credential keychain is chosen.
#
set -euo pipefail
source "$(dirname "$0")/common.sh"
load_client_conf

DEFAULT_URL="$GATEWAY_URL"
KEYCHAIN_SERVICE="mycelium-claude-gateway"
HELPER_PATH="$HOME/.local/bin/mycelium-gateway-token"
CFG_DIR="$HOME/Library/Application Support/Claude-3p/configLibrary"

CREDENTIAL="static"
DRY_RUN=0
URL=""

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options]

  --url <url>              Gateway base URL (default: GATEWAY_URL in client.conf)
  --credential <kind>      static | keychain   (default: static)
                             static   - key stored in the config profile, the
                                        way Claude Desktop stores it natively
                             keychain - key stored in the login keychain and read
                                        at run time by a helper script, so no key
                                        is written to disk in plaintext
  --dry-run                Print the resulting config and change nothing
  -h, --help               This message

The API key is always prompted for, never passed as an argument, so it does not
land in your shell history or the process list.

Both telemetry disable flags are set true on every run, overriding whatever the
existing profile contained.
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --url)        URL="${2:?--url needs a value}"; shift 2 ;;
    --credential) CREDENTIAL="${2:?--credential needs a value}"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$CREDENTIAL" in
  static|keychain) ;;
  *) echo "--credential must be 'static' or 'keychain'" >&2; exit 2 ;;
esac

assert_default_data_folder

# ---------------------------------------------------------------- gather input

URL="${URL:-$DEFAULT_URL}"
[ -n "$URL" ] || { echo "no gateway URL given; nothing done" >&2; exit 1; }

case "$URL" in
  https://*) ;;
  *) echo "refusing a non-https gateway URL: $URL" >&2; exit 1 ;;
esac

printf 'Gateway API key (not echoed): '
read -rs API_KEY
printf '\n'
[ -n "$API_KEY" ] || { echo "no key entered; nothing done" >&2; exit 1; }

echo
echo "  gateway:    $URL"
echo "  credential: $CREDENTIAL"
echo "  config:     $CFG_DIR"
[ "$CREDENTIAL" = keychain ] && echo "  helper:     $HELPER_PATH"
echo

# ------------------------------------------------------- reachability (no key)

printf 'reachability: '
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 8 "$URL" 2>/dev/null || echo "000")
if [ "$code" = "000" ]; then
  echo "could not reach host (continuing anyway)"
else
  echo "HTTP $code (no credential sent)"
fi
echo

# -------------------------------------------------------------- resolve target

mkdir -p "$CFG_DIR"
META="$CFG_DIR/_meta.json"

# An unreadable _meta.json prints nothing and is treated as absent, so a
# truncated or hand-edited file starts a fresh profile instead of aborting.
if [ -f "$META" ]; then
  CFG_ID=$(python3 - "$META" <<'READ_META'
import json, sys
try:
    with open(sys.argv[1]) as handle:
        meta = json.load(handle)
except (OSError, ValueError):
    print("")
else:
    entries = meta.get("entries") or [{}]
    print(meta.get("appliedId") or entries[0].get("id") or "")
READ_META
)
  if [ -z "$CFG_ID" ]; then
    MALFORMED="$META.unreadable-$(date +%Y%m%d-%H%M%S)"
    cp "$META" "$MALFORMED"
    echo "WARNING: $META is unreadable or names no profile." >&2
    echo "         copied to $MALFORMED and starting a fresh profile." >&2
  fi
fi
if [ -z "${CFG_ID:-}" ]; then
  CFG_ID=$(uuidgen | tr 'A-Z' 'a-z')
  echo "no active profile found; creating one ($CFG_ID)"
else
  echo "amending active profile $CFG_ID"
fi
CFG="$CFG_DIR/$CFG_ID.json"

# ------------------------------------------------- build the merged config

MERGED=$(API_KEY="$API_KEY" python3 - "$CFG" "$URL" "$CREDENTIAL" "$HELPER_PATH" <<'PY'
import json, os, sys
cfg_path, url, kind, helper = sys.argv[1:5]

try:
    with open(cfg_path) as f:
        cfg = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    cfg = {}

cfg["inferenceProvider"] = "gateway"
cfg["inferenceGatewayBaseUrl"] = url

# Forced on every run, whatever the prior profile said. Opting back in is a
# deliberate act, so it does not happen by inheriting an older config.
cfg["disableEssentialTelemetry"] = True
cfg["disableNonessentialTelemetry"] = True

if kind == "static":
    cfg["inferenceCredentialKind"] = "static"
    cfg["inferenceGatewayApiKey"] = os.environ["API_KEY"]
    cfg.pop("inferenceCredentialHelper", None)
    cfg.pop("inferenceCredentialHelperTtlSec", None)
else:
    cfg["inferenceCredentialKind"] = "helper-script"
    cfg["inferenceCredentialHelper"] = helper
    cfg["inferenceCredentialHelperTtlSec"] = 3600
    cfg.pop("inferenceGatewayApiKey", None)

print(json.dumps(cfg, indent=2))
PY
)

redacted() {
  python3 -c "
import json,sys
c=json.loads(sys.stdin.read())
if 'inferenceGatewayApiKey' in c: c['inferenceGatewayApiKey']='<prompted value>'
print(json.dumps(c, indent=2))"
}

echo "resulting $CFG_ID.json:"
printf '%s\n' "$MERGED" | redacted | sed 's/^/  /'
echo

if [ "$DRY_RUN" = 1 ]; then
  echo "--dry-run: nothing written"
  exit 0
fi

# ------------------------------------------------------------------- write

if [ -f "$CFG" ]; then
  BACKUP="$CFG.backup-$(date +%Y%m%d-%H%M%S)"
  cp "$CFG" "$BACKUP"
  chmod 600 "$BACKUP"
  echo "backed up  -> $BACKUP"
fi

umask 077
printf '%s\n' "$MERGED" > "$CFG"
chmod 600 "$CFG"
echo "wrote      -> $CFG"

python3 - "$META" "$CFG_ID" <<'PY'
import json, sys
meta_path, cfg_id = sys.argv[1], sys.argv[2]
try:
    with open(meta_path) as f:
        meta = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    meta = {}
entries = meta.get("entries") or []
if not any(e.get("id") == cfg_id for e in entries):
    entries.append({"id": cfg_id, "name": "Default"})
meta["entries"] = entries
meta["appliedId"] = cfg_id
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)
print(f"active     -> {cfg_id}")
PY

if [ "$CREDENTIAL" = keychain ]; then
  security add-generic-password -U \
    -s "$KEYCHAIN_SERVICE" -a "$USER" -w "$API_KEY" >/dev/null
  echo "keychain   -> service '$KEYCHAIN_SERVICE', account '$USER'"

  mkdir -p "$(dirname "$HELPER_PATH")"
  cat > "$HELPER_PATH" <<HELPER
#!/bin/bash
# Prints the Claude gateway API key from the login keychain.
# Read by Claude Desktop as inferenceCredentialHelper.
exec security find-generic-password -s "$KEYCHAIN_SERVICE" -a "$USER" -w
HELPER
  chmod 700 "$HELPER_PATH"
  echo "helper     -> $HELPER_PATH"

  if ! "$HELPER_PATH" >/dev/null 2>&1; then
    echo "WARNING: helper did not return a key. Claude will fail to authenticate." >&2
    echo "         Check: $HELPER_PATH" >&2
  else
    echo "helper check: returns a key"
  fi
fi

unset API_KEY

cat <<NEXT

Done. Fully quit Claude Desktop (Cmd-Q) and reopen it.

Verify with:
  grep -iE "inference|gateway|credential" ~/Library/Logs/Claude-3p/main.log | tail -20

To revert, restore the backup printed above over $CFG_ID.json and relaunch.
NEXT
