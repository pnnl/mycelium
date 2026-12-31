"""Test contract: recipient delivery has one owner and bounded retry attempts.

How: race claimers against one durable task, start a second process against
the same store, and reconstruct a store after a recorded interruption. These
tests cover ownership after model decisions; they do not establish recipient
selection or message quality.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_delivery_work import _claim_delivery, queue_deliveries

pytestmark = pytest.mark.gate


def _queued_task(tmp_path):
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    organization = store.write_entry('relationship', 'Prepared organization', 'system')
    task_id = queue_deliveries(store, organization, ['alice'])[0]
    return store, task_id


def _race_claims(store, task_id):
    barrier = Barrier(4)

    def claim():
        barrier.wait(timeout=5)
        return _claim_delivery(store, task_id)

    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(claim) for _ in range(4)]
        return [future.result(timeout=10) for future in futures]


def _claim_in_another_process(store, task_id):
    script = ("import sys; from opal.knowledge.knowledge_store import KnowledgeStore; "
              "from opal.networking.pollinate_delivery_work import _claim_delivery; "
              "_claim_delivery(KnowledgeStore(sys.argv[1]), sys.argv[2])")
    return subprocess.run([sys.executable, '-c', script, str(store.store_path), task_id], capture_output=True,
                          text=True, env={**os.environ, 'PYTHONPATH': 'src'})


def test_concurrent_workers_claim_one_delivery_attempt(tmp_path):
    """Four simultaneous workers produce one owner and consume only one attempt.

    While that owner's process is alive, a claim from a second process fails on
    the workspace's writer lease and leaves the recorded owner in place.
    """
    store, task_id = _queued_task(tmp_path)

    results = _race_claims(store, task_id)
    task = store.get_entry(task_id)
    intruder = _claim_in_another_process(store, task_id)

    assert sum(result is not None for result in results) == 1
    assert task.metadata['delivery_status'] == 'executing'
    assert task.metadata['delivery_attempts'] == 1
    assert 'owning writer process' in intruder.stderr
    assert store.get_entry(task_id).metadata == task.metadata


def test_restarted_owner_resumes_attempt_without_replacing_prepared_messages(tmp_path):
    """An interrupted third attempt resumes once and keeps its durable message publication."""
    store, task_id = _queued_task(tmp_path)
    prepared_id = store.publish('delivery-messages:' + task_id,
        [dict(output_id='messages', entry_type='relationship', content='[]')], source_user='system')[0]
    store.update_entry_metadata_fields(task_id, dict(delivery_status='executing',
        delivery_owner='prior-process', delivery_attempts=3))
    recovered = KnowledgeStore(str(store.store_path))

    claim = _claim_delivery(recovered, task_id)
    second_claim = _claim_delivery(recovered, task_id)
    prepared = recovered.get_publication('delivery-messages:' + task_id, 'messages')

    assert claim is not None and claim[1] == 3
    assert second_claim is None
    assert prepared.entry_id == prepared_id and prepared.content == '[]'


def test_exhausted_or_delayed_delivery_cannot_be_claimed(tmp_path):
    """A failed third attempt stops, and a future retry deadline blocks an earlier attempt."""
    store, task_id = _queued_task(tmp_path)
    store.update_entry_metadata_fields(task_id, dict(delivery_status='failed', delivery_attempts=3))
    exhausted = _claim_delivery(store, task_id)
    store.update_entry_metadata_fields(task_id, dict(delivery_attempts=1,
        delivery_retry_at='2999-01-01T00:00:00+00:00'))

    delayed = _claim_delivery(store, task_id)

    assert exhausted is None and delayed is None
    assert store.get_entry(task_id).metadata['delivery_attempts'] == 1
