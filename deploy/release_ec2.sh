#!/usr/bin/env bash
set -euo pipefail

# Release the EC2 systemd deployment in-place.
#
# Intended use:
#   ssh / ssm into the EC2 host, then run:
#     /home/ec2-user/opal/deploy/release_ec2.sh
#
# Defaults match deploy/opal-server.service. Override with env vars only when
# testing a nonstandard checkout:
#   OPAL_REPO_DIR=/path/to/opal OPAL_RELEASE_BRANCH=main deploy/release_ec2.sh

RELEASE_USER="${OPAL_RELEASE_USER:-ec2-user}"
if [[ "$(id -un)" != "$RELEASE_USER" ]]; then
  echo "ERROR: run this release as $RELEASE_USER, not $(id -un)." >&2
  echo "From an SSM/root shell: runuser -u $RELEASE_USER -- /home/ec2-user/opal/deploy/release_ec2.sh" >&2
  exit 1
fi

REPO_DIR="${OPAL_REPO_DIR:-/home/ec2-user/opal}"
REMOTE="${OPAL_RELEASE_REMOTE:-origin}"
BRANCH="${OPAL_RELEASE_BRANCH:-main}"
SERVICE="${OPAL_RELEASE_SERVICE:-opal-server}"
URL_FILE="${OPAL_RELEASE_URL_FILE:-$REPO_DIR/store/opal-server.url}"

cd "$REPO_DIR"

RUNTIME_BACKUP_DIR=""

cleanup_runtime_backup() {
  if [[ -n "$RUNTIME_BACKUP_DIR" && -d "$RUNTIME_BACKUP_DIR" ]]; then
    rm -rf "$RUNTIME_BACKUP_DIR"
  fi
}
trap cleanup_runtime_backup EXIT

is_runtime_generated_path() {
  local path="$1"
  [[ "$path" == store/*/knowledge_store.jsonl ]] && return 0
  [[ "$path" == schemas/*.json ]] && return 0
  [[ "$path" == schemas/*/*.json ]] && return 0
  return 1
}

protect_runtime_dirty_paths() {
  local dirty_paths=()
  local line path

  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    path="${line:3}"
    if [[ "$path" == *" -> "* ]]; then
      echo "ERROR: rename/copy change present, not safe to auto-clean: $line" >&2
      exit 1
    fi
    dirty_paths+=("$path")
  done < <(git status --porcelain --untracked-files=no)

  [[ "${#dirty_paths[@]}" -eq 0 ]] && return 0

  local runtime_paths=()
  local other_paths=()
  for path in "${dirty_paths[@]}"; do
    if is_runtime_generated_path "$path"; then
      runtime_paths+=("$path")
    else
      other_paths+=("$path")
    fi
  done

  if [[ "${#other_paths[@]}" -gt 0 ]]; then
    echo "ERROR: tracked working tree changes are present in $REPO_DIR." >&2
    echo "Commit, stash, or discard them before releasing:" >&2
    printf '  %s\n' "${other_paths[@]}" >&2
    exit 1
  fi

  RUNTIME_BACKUP_DIR="$(mktemp -d)"
  echo "==> Preserving runtime/generated tracked changes before pull"
  for path in "${runtime_paths[@]}"; do
    echo "    $path"
    if [[ -f "$path" ]]; then
      mkdir -p "$RUNTIME_BACKUP_DIR/$(dirname "$path")"
      cp -p "$path" "$RUNTIME_BACKUP_DIR/$path"
    fi
  done

  git checkout -- "${runtime_paths[@]}"
}

restore_runtime_dirty_paths() {
  [[ -n "$RUNTIME_BACKUP_DIR" && -d "$RUNTIME_BACKUP_DIR" ]] || return 0
  echo "==> Restoring preserved runtime/generated files"
  while IFS= read -r -d '' backup_file; do
    local rel="${backup_file#"$RUNTIME_BACKUP_DIR"/}"
    mkdir -p "$(dirname "$rel")"
    cp -p "$backup_file" "$rel"
    echo "    $rel"
  done < <(find "$RUNTIME_BACKUP_DIR" -type f -print0)
}

echo "==> OPAL release: $REPO_DIR"
echo "    remote:  $REMOTE"
echo "    branch:  $BRANCH"
echo "    service: $SERVICE"

protect_runtime_dirty_paths

before_sha="$(git rev-parse --short HEAD)"
echo "==> Current SHA: $before_sha"

echo "==> Fetching $REMOTE/$BRANCH"
git fetch "$REMOTE" "$BRANCH"

echo "==> Fast-forward pulling $REMOTE/$BRANCH"
git pull --ff-only "$REMOTE" "$BRANCH"

restore_runtime_dirty_paths

after_sha="$(git rev-parse --short HEAD)"
echo "==> Deployed SHA: $after_sha"

echo "==> Installing application requirements"
"$REPO_DIR/venv/bin/python" -m pip install -r "$REPO_DIR/requirements.txt"

echo "==> Installing repository-local provider bundles"
"$REPO_DIR/venv/bin/python" "$REPO_DIR/bundles/install.py"

echo "==> Restarting $SERVICE"
sudo systemctl restart "$SERVICE"

echo "==> Service status"
sudo systemctl status "$SERVICE" --no-pager --lines=20

if [[ -f "$URL_FILE" ]]; then
  echo "==> Current MCP SSE URL"
  cat "$URL_FILE"
else
  echo "WARNING: URL file not found at $URL_FILE" >&2
fi
