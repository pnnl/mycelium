"""Verify durable append interruption, earlier record reads and notebook availability.

Inject a short write into the actual browser publisher. Read the store afresh,
exercise subsequent writes and compare the authoritative bytes at the recorded offset.
"""
from pathlib import Path
import json
import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.optimization.browser_reader import BrowserReader
from tests.components.optimization.browser_queue.test_result_publication import _stage
from opal.background_worker import BackgroundWorker
from types import SimpleNamespace

pytestmark = pytest.mark.gate


def _interrupt_browser_append(root, monkeypatch):
    path = root / 'knowledge_store.jsonl'
    original = Path.open

    def open_path(file, mode='r', *args, **kwargs):
        stream = original(file, mode, *args, **kwargs)
        if mode == 'ab' and file == path:
            write = stream.write

            def write_half(payload):
                if json.loads(payload)['entry_type'] == 'finding':
                    return write(payload[:len(payload) // 2])
                return write(payload)
            stream.write = write_half
        return stream

    with monkeypatch.context() as patches:
        patches.setattr(Path, 'open', open_path)
        with pytest.raises(OSError, match='Incomplete knowledge append'):
            _stage(root)
    return path


def test_exact_torn_append_rolls_forward_once(tmp_path, monkeypatch):
    """Readers retain earlier rows before recovery, and a later writer closes only the authorized partial row."""
    path = _interrupt_browser_append(tmp_path, monkeypatch)
    initial = path.read_bytes()
    manifest = path.with_suffix('.jsonl.append-intent')
    header, row = manifest.read_bytes().split(b'\n', 1)
    boundary = json.loads(header)['offset']
    saved = json.loads(initial.splitlines()[0])
    store = KnowledgeStore(str(path))
    assert store.get_entry(saved['entry_id']).content == saved['content']
    assert path.read_bytes() == initial and not store.read_entries(entry_type='finding')

    store.write_entry('observation', 'Subsequent result.', 'owner')
    completed = path.read_bytes()
    assert completed[:boundary] == initial[:boundary]
    assert completed[boundary:].startswith(row) and completed.count(row) == 1
    assert not manifest.exists() and store.get_entry(saved['entry_id']).content == saved['content']


@pytest.mark.parametrize('fault', ['tail', 'inode', 'interior'])
def test_conflicting_append_is_never_rewritten(tmp_path, monkeypatch, fault):
    """An unexpected suffix, replaced inode or corrupt interior rejects the write and preserves both forensic files."""
    if fault == 'interior':
        KnowledgeStore(str(tmp_path / 'knowledge_store.jsonl')).write_entry('observation', 'x' * 8192, 'owner')
    path = _interrupt_browser_append(tmp_path, monkeypatch)
    intent = path.with_suffix('.jsonl.append-intent')
    if fault == 'tail':
        with path.open('ab') as stream:
            stream.write(b'foreign')
    elif fault == 'inode':
        replacement = path.with_suffix('.replacement')
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
    else:
        with path.open('r+b') as stream:
            stream.write(b'!')
    previous = path.read_bytes(), intent.read_bytes()
    store = KnowledgeStore(str(path))
    with pytest.raises(ValueError):
        store.write_entry('finding', 'Later result.', 'owner')
    assert previous == (path.read_bytes(), intent.read_bytes())


def test_unavailable_notebook_has_no_browser_link(tmp_path):
    """Removing or changing the published notebook leaves the valid historical text accessible without a dead link."""
    ctx, task, result, directory = _stage(tmp_path)
    worker = BackgroundWorker(SimpleNamespace(reload_project_config=lambda _: ctx.project_config), lambda _: None)
    assert worker.run_browser_task(ctx, task) == 'completed'
    reader = BrowserReader(ctx, 'peer')
    assert reader.record(result)['record']['artifacts']
    notebook = directory / 'notebook.ipynb'
    notebook.write_bytes(b'changed')
    assert reader.record(result)['record']['artifacts'] == []
    notebook.unlink()
    assert reader.record(result)['record']['artifacts'] == []
