"""Test contract: host retry identities remain durable without replaying old session bodies.

How: append to real session logs, discard the disposable index, and replace a log
while checking exact event hashes. Semantic extraction and host delivery are out
of scope.
"""

import json
from types import SimpleNamespace

import pytest

import opal.host_event_index as event_index

pytestmark = pytest.mark.gate


def _turn(event_id, content):
    return json.dumps(dict(event='turn', event_id=event_id, role='user', content=content)) + '\n'


def test_warm_host_lookup_reads_only_new_log_bytes(tmp_path, monkeypatch):
    """After a thousand recorded events, an appended event needs only one new JSON parse and survives cache deletion."""
    path = tmp_path / 'session.jsonl'
    path.write_text(json.dumps(dict(event='session_start', conversation_id='one')) + '\n'
                    + ''.join(_turn(str(number), 'result') for number in range(1000)))
    expected = event_index.event_digest('user', 'result', [])
    assert event_index.find_host_event(tmp_path, 'one', '999') == expected
    parsed = []
    monkeypatch.setattr(event_index, 'json', SimpleNamespace(dumps=json.dumps,
                        loads=lambda value: parsed.append(value) or json.loads(value)))
    with path.open('a') as target:
        target.write(_turn('1000', 'result'))

    actual = event_index.find_host_event(tmp_path, 'one', '1000')
    warm_parses = len(parsed)
    (tmp_path / 'host_events.sqlite').unlink()
    rebuilt = event_index.find_host_event(tmp_path, 'one', '1000')

    assert actual == rebuilt == expected
    assert warm_parses == 1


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
