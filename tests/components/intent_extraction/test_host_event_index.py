"""Test contract: host retry identities remain durable without replaying old session bodies.

How: append to real session logs, discard the disposable index, and replace a log
while checking exact event hashes. Semantic extraction and host delivery are out
of scope.
"""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import opal.host_event_index as event_index

pytestmark = pytest.mark.gate


def _turn(event_id, content):
    return json.dumps(dict(event='turn', event_id=event_id, role='user', content=content)) + '\n'


def _measure_reads(monkeypatch):
    """A list that receives the size of every later read from a file opened through Path.open."""
    sizes = []

    class MeasuredFile(io.FileIO):
        def readinto(self, buffer):
            size = super().readinto(buffer)
            sizes.append(size)
            return size

        def readall(self):
            content = super().readall()
            sizes.append(len(content))
            return content

    monkeypatch.setattr(Path, 'open', lambda path, mode, **options: io.BufferedReader(MeasuredFile(path, mode)))
    return sizes


def test_warm_host_lookup_reads_only_new_log_bytes(tmp_path, monkeypatch):
    """After a thousand recorded events with different contents, finding an appended event reads exactly that
    event's bytes and parses JSON once. It returns the hash of the appended content, not of the event before
    it, and returns the same after cache deletion."""
    path = tmp_path / 'session.jsonl'
    path.write_text(json.dumps(dict(event='session_start', conversation_id='one')) + '\n'
                    + ''.join(_turn(str(number), f'result {number}') for number in range(1000)))
    previous = event_index.event_digest('user', 'result 999', [])
    expected = event_index.event_digest('user', 'result 1000', [])
    assert event_index.find_host_event(tmp_path, 'one', '999') == previous
    appended = _turn('1000', 'result 1000')
    with path.open('a') as target:
        target.write(appended)
    parsed = []
    monkeypatch.setattr(event_index, 'json', SimpleNamespace(dumps=json.dumps,
                        loads=lambda value: parsed.append(value) or json.loads(value)))
    read_sizes = _measure_reads(monkeypatch)

    actual = event_index.find_host_event(tmp_path, 'one', '1000')
    warm_parses = len(parsed)
    warm_bytes = sum(read_sizes)
    (tmp_path / 'host_events.sqlite').unlink()
    rebuilt = event_index.find_host_event(tmp_path, 'one', '1000')

    assert actual == rebuilt == expected != previous
    assert warm_parses == 1
    assert warm_bytes == len(appended.encode())


def test_replaced_log_invalidates_old_event_identity(tmp_path):
    """Replacing a log removes its old conversation/event projection before lookup."""
    path = tmp_path / 'session.jsonl'
    header = json.dumps(dict(event='session_start', conversation_id='one')) + '\n'
    path.write_text(header + _turn('old', 'old content'))
    event_index.find_host_event(tmp_path, 'one', 'old')
    replacement = tmp_path / 'replacement'
    replacement.write_text(header + _turn('new', 'new content'))
    replacement.replace(path)

    old = event_index.find_host_event(tmp_path, 'one', 'old')
    new = event_index.find_host_event(tmp_path, 'one', 'new')

    assert old is None
    assert new == event_index.event_digest('user', 'new content', [])
