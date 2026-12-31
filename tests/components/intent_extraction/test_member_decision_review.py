"""Verify that the production review model recognizes an explicit authenticated sensor ruling.

Use the normal session reviewer after an actual tool read and inspect the written
decision, its exact condition, private binding and completion record. Other kinds
of change, such as a reversal, require distinct real input and are evaluated separately.
"""
import hashlib
import json
import pytest

from evals.conftest import skip_no_llm
from opal.knowledge.browser_basis import canonical
from tests.components.intent_extraction.decision_support import (
    CHAT, MEMBER, RULING, member_client, open_sensor_record, post, workspace,
)

pytestmark = [pytest.mark.regression, pytest.mark.eval_core]


@skip_no_llm
@pytest.mark.parametrize('scope', ['workspace', 'private'])
def test_member_ruling_reaches_real_review(tmp_path, scope):
    """The actual reviewer must preserve the sensor condition and attribute the ruling to its signed-in author.

    The private binding must name the written record, its review operation and the SHA-256 of the record's
    canonical form as written.
    """
    ctx = workspace(tmp_path)
    open_sensor_record(ctx, scope)
    with member_client(ctx) as client:
        message = post(client, RULING, 'ruling')
        assert message.status_code == 200
        ctx.manager.end_session(MEMBER, conversation_id=CHAT)
        ctx.manager.wait_for_reviews(raise_errors=True)
    journal, = (tmp_path/'sessions'/MEMBER).glob('*.jsonl')
    events = [json.loads(line) for line in journal.read_bytes().splitlines()]
    result, = [event for event in events if event['event'] == 'review_completed']
    record_id, = result['result']['decision_ids']
    record = ctx.store.get_entry(record_id)
    assert record.entry_type == 'decision' and record.source_user == MEMBER and record.share_scope == scope
    assert record.metadata['effective_text'] == RULING and record.metadata['decision_state'] == 'active'
    assert 'calibration is complete' in record.metadata['condition'].casefold()
    assert record.metadata['intended_people'] == ['workspace'] and record.metadata['decision_version'] == 1
    binding_path, = (tmp_path/'statement-release').glob('*.json')
    binding = json.loads(binding_path.read_bytes())
    assert binding['record'] == record_id and binding['operation'] == result['operation_id']
    assert binding['record_version'] == hashlib.sha256(canonical(record.to_dict())).hexdigest()
    assert record.metadata['session_review_operation'] == result['operation_id']
