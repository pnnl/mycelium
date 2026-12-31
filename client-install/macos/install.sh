#!/bin/bash
#
# Purpose: one guided installer that connects a researcher's Claude Desktop to
# the Mycelium server named in client.conf.
#
# Strategy: the server's owner decided, when building this package, whether
# researchers use an AI gateway; that sets Claude Desktop's mode and so how it
# connects. With a gateway (third-party mode) the researcher types only their
# API key, and the server becomes an organization plugin with every tool
# pre-allowed; without one (a claude.ai account) it becomes a bridge entry in
# the user's Claude config, and tool permissions are set once by hand. The standalone scripts beside this one -- gateway.sh, connect.sh,
# permissions.sh -- do the writing; this file gathers input up front, runs each
# one with its output captured to a log, restarts Desktop, and checks that the
# server actually connected. Pure bash and ANSI.
#
# Entry point: run it. --dry-run runs every step in its own dry-run mode and
# changes nothing. --help lists options.
#
# Scope: macOS. Asks for the Mac password once, only in third-party mode, for
# the plugin under /Library. Quits and reopens Claude Desktop only after asking.
#
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/common.sh"
CLAUDE_BUNDLE_ID="com.anthropic.claudefordesktop"
LOG_DIR="$HOME/Library/Logs/Mycelium"
CONNECT_TIMEOUT_SEC=120
STAGE_CURRENT=0
DRY_RUN=0
DRY_ARGS=()

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options]

  --dry-run    Run every step in its own dry-run mode. Nothing is written,
               no password is asked for, and Claude Desktop is left alone.
  -h, --help   This message.

Connects Claude Desktop to the Mycelium server in client.conf, setting up the AI
gateway first when the server's owner chose one. See README.md for details.
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; DRY_ARGS=(--dry-run); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# ------------------------------------------------------------------ UI pieces

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  ACCENT=$'\033[38;2;46;196;160m'
  MUTED=$'\033[38;2;110;118;140m'
  SUCCESS=$'\033[38;2;46;196;160m'
  WARN=$'\033[38;2;255;176;32m'
  ERROR=$'\033[38;2;230;57;70m'
  BOLD=$'\033[1m'
  NC=$'\033[0m'
else
  ACCENT="" MUTED="" SUCCESS="" WARN="" ERROR="" BOLD="" NC=""
fi

ui_banner() {
  # Box lines stay ASCII so byte-counted padding lines up under bash 3.2.
  local lines=("Mycelium Installer" "Connects Claude Desktop to your Mycelium server")
  [ "$DRY_RUN" = 1 ] && lines+=("dry run: nothing will be changed")
  local width=54 line
  printf '%s╭%s╮%s\n' "$ACCENT" "$(printf '─%.0s' $(seq 1 $width))" "$NC"
  printf '%s│%s%*s%s│%s\n' "$ACCENT" "$NC" $width "" "$ACCENT" "$NC"
  for line in "${lines[@]}"; do
    if [ "$line" = "${lines[0]}" ]; then
      printf '%s│%s  %s%-*s%s%s│%s\n' "$ACCENT" "$NC" "$ACCENT$BOLD" $((width - 2)) "$line" "$NC" "$ACCENT" "$NC"
    else
      printf '%s│%s  %s%-*s%s%s│%s\n' "$ACCENT" "$NC" "$MUTED" $((width - 2)) "$line" "$NC" "$ACCENT" "$NC"
    fi
  done
  printf '%s│%s%*s%s│%s\n' "$ACCENT" "$NC" $width "" "$ACCENT" "$NC"
  printf '%s╰%s╯%s\n\n' "$ACCENT" "$(printf '─%.0s' $(seq 1 $width))" "$NC"
}

ui_section() { printf '\n%s%s%s\n' "$ACCENT$BOLD" "$1" "$NC"; }

ui_stage() {
  STAGE_CURRENT=$((STAGE_CURRENT + 1))
  ui_section "[$STAGE_CURRENT/$STAGE_TOTAL] $1"
}

ui_kv()      { printf '  %s%-18s%s %s%s%s\n' "$MUTED" "$1" "$NC" "$BOLD" "$2" "$NC"; }
ui_info()    { printf '  %s·%s %s\n' "$MUTED" "$NC" "$*"; }
ui_success() { printf '  %s✓%s %s\n' "$SUCCESS$BOLD" "$NC" "$*"; }
ui_warn()    { printf '  %s!%s %s\n' "$WARN$BOLD" "$NC" "$*"; }
ui_error()   { printf '  %s✗%s %s\n' "$ERROR$BOLD" "$NC" "$*"; }

ui_ask_yes() {
  local answer
  printf '  %s?%s %s %s[Y/n]%s ' "$ACCENT$BOLD" "$NC" "$1" "$MUTED" "$NC"
  read -r answer </dev/tty
  case "$answer" in [nN]*) return 1 ;; *) return 0 ;; esac
}

ui_ask_no() {
  local answer
  printf '  %s?%s %s %s[y/N]%s ' "$ACCENT$BOLD" "$NC" "$1" "$MUTED" "$NC"
  read -r answer </dev/tty
  case "$answer" in [yY]*) return 0 ;; *) return 1 ;; esac
}

ui_panel() {
  local line
  printf '\n'
  for line in "$@"; do printf '  %s│%s %s\n' "$MUTED" "$NC" "$line"; done
}

# Runs a command with a spinner, its output appended to the log. Standard input
# is passed through explicitly, because a background job would otherwise read
# from /dev/null. On failure, prints the tail of what this step logged.
run_step() {
  local title="$1"; shift
  local log_start frames=(⠋ ⠙ ⠹ ⠸ ⠼ ⠴ ⠦ ⠧ ⠇ ⠏) i=0 status=0
  log_start=$(($(wc -l <"$LOG") + 1))
  printf '== %s\n' "$title" >>"$LOG"
  "$@" <&0 >>"$LOG" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    [ -t 1 ] && printf '\r  %s%s%s %s' "$ACCENT" "${frames[i]}" "$NC" "$title"
    i=$(((i + 1) % ${#frames[@]}))
    sleep 0.1
  done
  wait "$pid" || status=$?
  [ -t 1 ] && printf '\r\033[K'
  [ "$status" -eq 0 ] || show_step_failure "$title" "$log_start"
  return "$status"
}

# Same as run_step but without a spinner, for a step that may prompt on the
# terminal itself (sudo writes its password prompt straight to /dev/tty), so
# the prompt is never drawn over.
run_prompting_step() {
  local title="$1"; shift
  local log_start status=0
  log_start=$(($(wc -l <"$LOG") + 1))
  printf '== %s\n' "$title" >>"$LOG"
  "$@" >>"$LOG" 2>&1 || status=$?
  [ "$status" -eq 0 ] || show_step_failure "$title" "$log_start"
  return "$status"
}

show_step_failure() {
  ui_error "$1"
  tail -n +"$2" "$LOG" | tail -n 12 | sed "s/^/      ${MUTED}│${NC} /"
}

stop_install() {
  printf '\n'
  ui_error "Install stopped at step [$STAGE_CURRENT/$STAGE_TOTAL]. Later steps were not run."
  ui_panel "Full log: $LOG" "Send that file to your Mycelium server's owner if you need help."
  exit 1
}

# --------------------------------------------------------- state inspection

claude_app_path() {
  local found
  found="$(mdfind "kMDItemCFBundleIdentifier == '$CLAUDE_BUNDLE_ID'" 2>/dev/null | head -n 1)"
  if [ -z "$found" ]; then
    for found in "/Applications/Claude.app" "$HOME/Applications/Claude.app"; do
      [ -d "$found" ] && break
      found=""
    done
  fi
  printf '%s' "$found"
}

# Prints the gateway URL when the active 3P profile already holds a usable
# gateway credential, and nothing otherwise.
configured_gateway_url() {
  [ -f "$CFG_DIR/_meta.json" ] || return 0
  python3 - "$CFG_DIR" <<'READ_PROFILE'
import json, os, sys
cfg_dir = sys.argv[1]
try:
    with open(os.path.join(cfg_dir, "_meta.json")) as handle:
        applied = json.load(handle).get("appliedId") or ""
    with open(os.path.join(cfg_dir, f"{applied}.json")) as handle:
        profile = json.load(handle)
except (OSError, ValueError):
    sys.exit(0)
has_credential = profile.get("inferenceGatewayApiKey") or profile.get("inferenceCredentialHelper")
if profile.get("inferenceProvider") == "gateway" and has_credential:
    print(profile.get("inferenceGatewayBaseUrl", ""))
READ_PROFILE
}

claude_running() { pgrep -x Claude >/dev/null 2>&1; }

# The connection line each mode logs once the server is up, with the tool
# count as its only number: third-party mode logs plugin servers through
# custom3p-mcp, standard mode logs local servers through LocalMcpServerManager.
connection_pattern() {
  if [ "$MODE" = 3p ]; then
    printf "connected { name: '%s', toolCount: [0-9]*" "$SERVER_NAME"
  else
    printf 'Connected to %s ([0-9]* tools)' "$SERVER_NAME"
  fi
}

# Where this launch's log lines start: the byte offset taken before relaunch,
# or 0 once Desktop has rotated main.log on quit, which shows as a different
# file (inode) at the same path.
log_start() {
  local offset="$1" inode="$2"
  if [ "$(stat -f %i "$CLAUDE_LOG" 2>/dev/null)" = "$inode" ]; then echo "$offset"; else echo 0; fi
}

# Polls the Claude log, from where this launch starts, until it logs a
# connection. A first timeout while the bridge starts is normal and is
# waited through.
wait_for_connection() {
  local offset="$1" inode="$2" waited=0
  while [ "$waited" -lt "$CONNECT_TIMEOUT_SEC" ]; do
    if tail -c +"$(($(log_start "$offset" "$inode") + 1))" "$CLAUDE_LOG" 2>/dev/null \
        | grep -q "$(connection_pattern)"; then
      return 0
    fi
    sleep 2
    waited=$((waited + 2))
  done
  return 1
}

connected_tool_count() {
  tail -c +"$(($(log_start "$1" "$2") + 1))" "$CLAUDE_LOG" 2>/dev/null | grep -o "$(connection_pattern)" \
    | tail -n 1 | tr -cd '0-9 ' | awk '{print $NF}'
}

# ======================================================================= run

mkdir -p "$LOG_DIR"
chmod 700 "$LOG_DIR"
LOG="$LOG_DIR/install-$(date +%Y%m%d-%H%M%S).log"
: >"$LOG"
chmod 600 "$LOG"

load_client_conf
ui_banner

# ---------------------------------------------------------------- checks

ui_section "Checking this Mac"

if [ "$(uname)" != Darwin ]; then
  ui_error "This installer is for macOS only."
  exit 1
fi
ui_success "macOS $(sw_vers -productVersion)"

CLAUDE_APP="$(claude_app_path)"
if [ -z "$CLAUDE_APP" ]; then
  ui_error "Claude Desktop is not installed. Install it first, then run this again."
  exit 1
fi
ui_success "Claude Desktop found at $CLAUDE_APP"

if ! python_available; then
  ui_error "Python 3 is missing. It comes with Apple's command line tools."
  ui_info "Run:  xcode-select --install   then run this installer again."
  exit 1
fi
ui_success "Python 3 available"

ctype="$(probe_content_type || true)"
case "$ctype" in
  text/event-stream*) ui_success "Mycelium server reachable at $SERVER_URL" ;;
  *)
    ui_error "The Mycelium server at $SERVER_URL is not answering."
    ui_info "Check that you are on the right network or VPN, then run this again."
    exit 1 ;;
esac

# ------------------------------------------------------------ mode

# The server's owner chose the mode when building this package: a gateway URL
# in client.conf means third-party mode. The researcher is never asked.
EXISTING_GATEWAY="$(configured_gateway_url)"
SETUP_GATEWAY=0
if [ -n "$GATEWAY_URL" ]; then
  MODE=3p
  if [ "${EXISTING_GATEWAY%/}" = "${GATEWAY_URL%/}" ]; then
    ui_success "AI gateway already set up: $EXISTING_GATEWAY"
  elif [ -n "$EXISTING_GATEWAY" ]; then
    ui_warn "This Mac uses a different AI gateway: $EXISTING_GATEWAY"
    ui_info "Mycelium is set up for $GATEWAY_URL. Switching changes how Claude Desktop"
    ui_info "works for everything, not only Mycelium."
    ui_ask_no "Switch to $GATEWAY_URL?" || { ui_info "Nothing was changed. Ask your Mycelium server's owner."; exit 0; }
    SETUP_GATEWAY=1
  else
    SETUP_GATEWAY=1
  fi
  CLAUDE_LOG="$LOG_3P"
else
  MODE=standard
  if [ -n "$EXISTING_GATEWAY" ]; then
    ui_warn "This Mac has an AI gateway set up ($EXISTING_GATEWAY), but this Mycelium"
    ui_warn "server is set up for claude.ai accounts. Mycelium will appear when Claude"
    ui_warn "Desktop runs on your claude.ai account."
  fi
  CLAUDE_LOG="$LOG_STANDARD"
fi

# The bridge needs Node; check it now, before anything is changed.
if [ "$MODE" = standard ] || server_is_http; then
  if ! run_step "Checking Node.js" resolve_bridge </dev/null; then
    ui_info "Install Node.js LTS from https://nodejs.org (the macOS installer), then run this again."
    exit 1
  fi
  ui_success "Node.js available for the bridge"
fi

# ------------------------------------------------------------------ plan

ui_section "Install plan"
if [ "$MODE" = standard ]; then
  ui_kv "Claude account" "your claude.ai account"
  ui_kv "Connection" "$SERVER_NAME, a bridge entry in your Claude config"
  ui_kv "Tool permissions" "you set them once, on a page this opens"
else
  if [ "$SETUP_GATEWAY" = 1 ]; then ui_kv "AI gateway" "$GATEWAY_URL (needs your API key)"
  else ui_kv "AI gateway" "$GATEWAY_URL (already set up)"; fi
  ui_kv "Connection" "$SERVER_NAME, an organization plugin for all users"
  ui_kv "Tool permissions" "every Mycelium tool always allowed"
  [ "$DRY_RUN" = 1 ] || ui_kv "Mac password" "asked once, for the plugin"
fi
[ "$DRY_RUN" = 1 ] && ui_kv "Mode" "dry run, nothing is changed"
printf '\n'
ui_ask_yes "Continue?" || { ui_info "Nothing was changed."; exit 0; }

if [ "$MODE" = 3p ]; then STAGE_TOTAL=4; else STAGE_TOTAL=3; fi

# ---------------------------------------------------------- 1: AI gateway

if [ "$MODE" = 3p ]; then
  ui_stage "AI gateway"
  if [ "$SETUP_GATEWAY" = 0 ]; then
    ui_success "Keeping the current gateway"
  else
    ui_info "Your organization gives you an API key for $GATEWAY_URL."
    printf '  %s?%s Gateway API key %s(hidden as you type)%s ' "$ACCENT$BOLD" "$NC" "$MUTED" "$NC"
    read -rs API_KEY </dev/tty
    printf '\n'
    [ -n "$API_KEY" ] || { ui_error "No API key entered."; stop_install; }

    # printf is a shell builtin, so the key never appears in a process list.
    printf '%s\n' "$API_KEY" \
      | run_step "Configuring the AI gateway" "$HERE/gateway.sh" \
          --url "$GATEWAY_URL" ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
      || stop_install
    unset API_KEY
    ui_success "AI gateway configured"
  fi
fi

# ----------------------------------------------------------- 2: connection

ui_stage "Connect to the Mycelium server"
if [ "$MODE" = 3p ]; then
  if [ "$DRY_RUN" = 0 ]; then
    ui_info "The plugin is installed for all users, so macOS asks for your Mac"
    ui_info "password once. Nothing shows as you type it."
    export SUDO_PROMPT="  ${ACCENT}${BOLD}?${NC} Mac password: "
  fi
  run_prompting_step "Installing the Mycelium plugin" "$HERE/connect.sh" --mode 3p \
    ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} </dev/null || stop_install
else
  run_step "Adding the Mycelium bridge to your Claude config" "$HERE/connect.sh" --mode standard \
    ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} </dev/null || stop_install
fi
ui_success "$SERVER_NAME set up"

# ----------------------------------------------------- 3: tool permissions

if [ "$MODE" = 3p ]; then
  ui_stage "Tool permissions"
  # On a fresh Mac a dry run has written no gateway profile for the policy to
  # amend, so there is nothing to preview yet.
  if [ "$DRY_RUN" = 1 ] && [ ! -f "$CFG_DIR/_meta.json" ]; then
    ui_info "Dry run: skipped until the gateway step has created a profile."
  else
    run_step "Setting tool permissions" "$HERE/permissions.sh" --mode 3p \
      ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} </dev/null || stop_install
    ui_success "Every Mycelium tool is always allowed"
  fi
fi

# ------------------------------------------------- restart and verify

ui_stage "Start Mycelium"

if [ "$DRY_RUN" = 1 ]; then
  ui_info "Dry run: Claude Desktop left alone."
  ui_panel "Dry run finished. Nothing was changed." "Log: $LOG"
  exit 0
fi

if claude_running && ! ui_ask_yes "Claude Desktop must restart to load Mycelium. Restart it now?"; then
  ui_warn "Quit Claude Desktop (Cmd-Q) and reopen it to finish."
  ui_panel "Log: $LOG"
  exit 0
fi

LOG_OFFSET=$(wc -c <"$CLAUDE_LOG" 2>/dev/null || echo 0)
LOG_INODE=$(stat -f %i "$CLAUDE_LOG" 2>/dev/null || echo none)
if claude_running; then
  osascript -e 'quit app id "'"$CLAUDE_BUNDLE_ID"'"' >/dev/null 2>&1 || true
  for _ in $(seq 1 30); do claude_running || break; sleep 0.5; done
fi
open -b "$CLAUDE_BUNDLE_ID"

if run_step "Waiting for Mycelium to connect" wait_for_connection "$LOG_OFFSET" "$LOG_INODE" </dev/null; then
  ui_success "$SERVER_NAME connected with $(connected_tool_count "$LOG_OFFSET" "$LOG_INODE") tools"
else
  ui_warn "$SERVER_NAME has not connected yet. It can take a minute on first launch."
  ui_panel "If it still isn't listed under Customize > Connectors in a few minutes," \
           "send this log to your Mycelium server's owner: $LOG"
  exit 1
fi

if [ "$MODE" = standard ]; then
  "$HERE/permissions.sh" --mode standard >>"$LOG" 2>&1 || true
  ui_panel "One last step: on the Connectors page that just opened, choose" \
           "$SERVER_NAME and set its tools to Always allow."
fi

printf '\n  %sMycelium is ready.%s\n' "$SUCCESS$BOLD" "$NC"
ui_panel "Next: open Claude Desktop > Cowork, create your project, and paste" \
         "the project instructions you were sent." \
         "" \
         "Install log: $LOG"
printf '\n'
