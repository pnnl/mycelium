"""Enforce one owning writer process for each workspace knowledge file.

Instances in one process share a reentrant lock and an advisory file lease.
Other processes may read, but their first mutation fails while a writer owns
that workspace. The operating system releases leases when the owner exits.
Use writer_for to obtain the shared guard; call claim before mutations.
"""

import fcntl
import os
import threading
import weakref
from pathlib import Path

_guards = weakref.WeakValueDictionary()
_registry_lock = threading.Lock()


class WorkspaceWriter:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()
        self.lease = None
        self.pid = os.getpid()

    def claim(self):
        if self.pid != os.getpid():
            raise RuntimeError('Reopen the workspace after fork; inherited writers are unsupported')
        if self.lease is not None:
            return
        lease = self.path.with_suffix(self.path.suffix + '.writer.lock').open('a')
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lease.close()
            raise RuntimeError('Workspace already has an owning writer process') from exc
        self.lease = lease


def writer_for(path: Path) -> WorkspaceWriter:
    """Share the in-process guard, leaving the process lease lazy for readers."""
    key = (os.getpid(), str(path.resolve()))
    with _registry_lock:
        guard = _guards.get(key)
        if guard is None:
            guard = WorkspaceWriter(path)
            _guards[key] = guard
        return guard
