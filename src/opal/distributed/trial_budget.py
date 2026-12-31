"""Charge a receiving site's UTC trial budget when a durable investigation task exists.

A site lock serializes admission across workspaces in the same installation.
An owner-only intent pins the workspace, operation, question/input key and day
before publication. Recovery inspects that exact publication and repairs both
indexes, including an interrupted workspace append. Start with admit_once.
"""
from contextlib import contextmanager
from datetime import date, timezone
import fcntl
import json
import os
from pathlib import Path

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.imported_trial_queue import _private_bytes, _private_directory
from opal.knowledge.knowledge_append import has_pending_append
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_protocol import canonical, digest
from opal.workspace import validate_workspace_id


def _site_directory(ctx):
    validate_workspace_id(ctx.workspace_id)
    root = Path(ctx.root).resolve()
    data_root = root.parents[len(Path(ctx.workspace_id).parts) - 1]
    if data_root / ctx.workspace_id != root:
        raise ValueError("wrong_workspace_root")
    vault = _private_directory(data_root / ".imported-trial-budgets")
    return data_root, _private_directory(vault / digest(ctx.store.hub_id.encode()))


def _charge(directory, intent):
    raw = canonical(intent)
    for name in ("on-" + intent["day"], "key-" + intent["identity"]):
        path = directory / name
        if path.exists() and _private_bytes(path, 4096) != raw:
            raise ValueError("conflicting_trial_admission")
        atomic_write(path, raw)


def _recover(ctx, data_root, directory):
    path = directory / "publishing"
    if not path.exists():
        return
    intent = json.loads(_private_bytes(path, 4096))
    workspace = intent["workspace"]
    validate_workspace_id(workspace)
    source = data_root / workspace / "knowledge_store.jsonl"
    if not source.is_file() or source.resolve() != source:
        raise ValueError("admission_workspace_unavailable")
    store = ctx.store if workspace == ctx.workspace_id else KnowledgeStore(str(source), hub_id=ctx.store.hub_id)
    with store.locked():
        if has_pending_append(source):
            store.recover_pending_append()
        if store.get_publication(intent["operation"], "task") is not None:
            _charge(directory, intent)
    path.unlink()


@contextmanager
def _locked_budget(ctx):
    data_root, directory = _site_directory(ctx)
    descriptor = os.open(directory / "lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _recover(ctx, data_root, directory)
        yield directory


def recover_trial_charge(ctx):
    """Finish interrupted charges before claiming a queued trial. Take the site lock before workspace locks."""
    with _locked_budget(ctx):
        pass


def verify_trial_charge(ctx, identity, operation):
    """Require both immutable site receipts for this exact workspace, operation and work key."""
    _, directory = _site_directory(ctx)
    raw = _private_bytes(directory / ("key-" + identity), 4096)
    day = date.fromisoformat(json.loads(raw)["day"]).isoformat()
    expected = dict(day=day, identity=identity, workspace=ctx.workspace_id, operation=operation)
    if raw != canonical(expected) or raw != _private_bytes(directory / ("on-" + day), 4096):
        raise ValueError("unverified_trial_charge")


def admit_once(ctx, identity, operation, now, publish):
    """Serialize a new UTC-day admission. A crash before task publication spends no budget."""
    with _locked_budget(ctx) as directory:
        if ctx.store.get_publication(operation, "task") is not None:
            return "already_admitted"
        previous = directory / ("key-" + identity)
        if previous.exists():
            return "duplicate"
        day = now().astimezone(timezone.utc).date().isoformat()
        if (directory / ("on-" + day)).exists():
            return "daily_budget"
        intent = dict(day=day, identity=identity, workspace=ctx.workspace_id, operation=operation)
        pending = directory / "publishing"
        atomic_write(pending, canonical(intent))
        task_id = publish()
        if task_id != ctx.store.publication_entry_id(operation, "task"):
            raise ValueError("wrong_trial_task")
        _charge(directory, intent)
        pending.unlink()
        return "admitted"
