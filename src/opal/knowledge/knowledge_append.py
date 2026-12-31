"""Recover interrupted journaled record appends without altering earlier knowledge records.

An owner-only intent binds the intended row to its original inode, byte offset and
preceding bytes. Readers may ignore an exact unfinished prefix of that row. The
owning writer can finish the same append and sync it before clearing its intent.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def _intent_path(source):
    return source.with_suffix(source.suffix + '.append-intent')


def has_pending_append(source):
    """Return whether the owning workspace has a durable append to reconcile."""
    return _intent_path(source).exists()


def _sync_parent(path):
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _boundary(stream, offset):
    stream.seek(max(0, offset - 4096))
    end = stream.read(min(offset, 4096))
    if offset and (len(end) != min(offset, 4096) or not end.endswith(b'\n')):
        raise ValueError('Unterminated record before append intent')
    return hashlib.sha256(end).hexdigest()


def prepare_append(source: Path, payload: bytes):
    """Persist the append intent under writer ownership before touching the authoritative log."""
    path = _intent_path(source)
    if path.exists():
        raise ValueError('An unfinished append requires reconciliation')
    with source.open('rb') as stream:
        stat = os.fstat(stream.fileno())
        header = dict(device=stat.st_dev, inode=stat.st_ino, offset=stat.st_size,
                      boundary=_boundary(stream, stat.st_size), sha256=hashlib.sha256(payload).hexdigest())
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
            temp_path = Path(target.name)
            target.write(json.dumps(header).encode() + b'\n' + payload)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_path, path)
        _sync_parent(path)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


def _matching_intent(source, stream):
    try:
        data = _intent_path(source).read_bytes()
    except FileNotFoundError:
        return None
    header_bytes, payload = data.split(b'\n', 1)
    header = json.loads(header_bytes)
    stat = os.fstat(stream.fileno())
    offset = header['offset']
    if (type(offset) is not int or not 0 <= offset <= stat.st_size <= offset + len(payload)
            or not payload.endswith(b'\n') or b'\n' in payload[:-1]
            or (stat.st_dev, stat.st_ino) != (header['device'], header['inode'])
            or hashlib.sha256(payload).hexdigest() != header['sha256']
            or _boundary(stream, offset) != header['boundary']):
        raise ValueError('Append intent conflicts with the knowledge log')
    stream.seek(offset)
    tail = stream.read(len(payload) + 1)
    if not payload.startswith(tail):
        raise ValueError('Append intent conflicts with the knowledge log tail')
    return offset, payload, len(tail)


def is_pending_tail(source, stream, offset):
    """Recognize only the final fragment of a durable intent; never change the log on reads."""
    intent = _matching_intent(source, stream)
    return intent is not None and offset == intent[0] and intent[2] < len(intent[1])


def finish_pending_append(source: Path, verify_prior_records):
    """Roll forward a byte-matched interrupted append under the owning writer lease."""
    if not _intent_path(source).exists():
        return
    verify_prior_records()
    with source.open('r+b') as stream:
        intent = _matching_intent(source, stream)
        if intent is None:
            return
        _, payload, written = intent
        stream.seek(0, os.SEEK_END)
        remainder = payload[written:]
        if remainder and stream.write(remainder) != len(remainder):
            raise OSError('Incomplete recovery write')
        stream.flush()
        os.fsync(stream.fileno())
    clear_intent(source)


def clear_intent(source):
    path = _intent_path(source)
    path.unlink()
    _sync_parent(path)
