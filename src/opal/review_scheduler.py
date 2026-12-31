"""Bound automatic conversation review across owned clients and workspaces.

A shared four-slot executor limits both active calls and queued work. A daemon
sweep keeps only weak references to opted-in managers and asks each to schedule
bounded recorded work. Session logs remain the recoverable queue.
Use enable_capture for owned clients and submit_review for explicit flushes.
"""

import logging
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix='opal-review')
_SLOTS = threading.BoundedSemaphore(4)
_MANAGERS = weakref.WeakSet()
_LOCK = threading.Lock()
_THREAD = None
log = logging.getLogger(__name__)


def submit_review(function, *args):
    """Submit only when capacity exists; rejected work remains in recorded logs."""
    if not _SLOTS.acquire(blocking=False):
        return None
    try:
        future = _POOL.submit(function, *args)
    except BaseException:
        _SLOTS.release()
        raise
    future.add_done_callback(lambda _: _SLOTS.release())
    return future


def enable_capture(manager):
    """Enable quiet-period reviews for an OPAL-owned client or server workspace."""
    global _THREAD
    with _LOCK:
        _MANAGERS.add(manager)
        if _THREAD is None:
            _THREAD = threading.Thread(target=_sweep, name='opal-review-sweep', daemon=True)
            _THREAD.start()


def _sweep():
    timer = threading.Event()
    while not timer.wait(5):
        with _LOCK:
            managers = list(_MANAGERS)
        for manager in managers:
            try:
                manager.schedule_recorded_reviews()
            except Exception:
                log.exception('Automatic recorded-turn review scheduling failed')
        managers.clear()
