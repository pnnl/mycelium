"""Check the protected handoff from a prepared session review to an exact decision edition.

Exercise recorded session reads, a prepared user quotation, and a saved ruling using
local fictional evidence. These post-review contracts do not assess model interpretation.
"""
import json
from types import SimpleNamespace

import pytest

from opal.knowledge.browser_basis import canonical, sha256
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.release_basis import eligibility_for_finding, eligibility_for_statement
from opal.review_journal import SessionReviewJournal
from opal.session_integration import SessionManager, _load_referenced_store_entries
from opal.distributed.session_release_basis import review_capture
from opal.distributed.statement_release import bind_review_statement, statement_edition

pytestmark = pytest.mark.gate

QUOTE = 'Pause camera summaries until Friday.'
FIELDS = dict(effective_text=QUOTE, condition='Until Friday', decision_state='active', limitations='One camera only.',
              rationale='A calibration is scheduled.', audience=['operator'])
RELEASED = dict(type='decision', author='member', text=QUOTE, condition='Until Friday', limitations='One camera only.',
                decision=dict(state='active', audience=['operator'], rationale='A calibration is scheduled.'))
MODEL = 'fictional-provider'


def _setup(root, scope):
    settings = SimpleNamespace(users={'member': {'role': 'lead'}}, raw={})
    store = KnowledgeStore(str(root / 'knowledge_store.jsonl'), browser_config=lambda: settings)
    source = store.write_entry('observation', 'Fictional camera record.', 'member', share_scope=scope)
    version = sha256(canonical(store.get_entry(source).to_dict()))
    edition = statement_edition(SimpleNamespace(metadata=FIELDS, source_user='member'))
    settings.raw['release_destinations'] = {'local': dict(approval_id='local-contract', actors=['member'],
        statement_roles=['lead'], inputs=[['record', source, version]], model=MODEL,
        statement_editions=[sha256(edition)])}
    manager = SessionManager(store, {}, [], root / 'sessions', settings)
    manager.start_session('member')
    manager.record_user_turn('member', QUOTE)
    return SimpleNamespace(root=root, store=store), manager, settings, source


def _prepare(ctx, config, prior=(), referenced=(), injections=()):
    path, = (ctx.root / 'sessions' / 'member').glob('*.jsonl')
    journal = SessionReviewJournal(path)
    operation = journal.next_interval(user_id='member', session_id=path.stem)
    request = dict(model=MODEL, system='reviewer', messages=[dict(role='user', content=QUOTE)])
    review_capture(journal, config, ctx.store, 'member', prior, referenced, None, request,
                   injections=injections, expected_prompt=QUOTE, expected_system='reviewer')
    journal.append(dict(event='review_prepared', operation_id=operation['operation_id'], parsed={}))
    return journal


def _save(ctx, journal, fields=FIELDS):
    metadata = dict(**fields, session_id=journal.path.stem, session_review_operation=journal.pending['operation_id'])
    record = ctx.store.write_entry('decision', QUOTE, 'member', metadata=metadata)
    bind_review_statement(journal, ctx.store, 'member', record, source_excerpt=QUOTE)
    journal.complete({})
    return record


def _read(manager, store, source):
    response = json.dumps(store.get_entry(source).to_dict())
    manager.log_tool_call('member', 'get_finding', {'entry_id': source}, response, 1)


@pytest.mark.parametrize('scope,eligible', [('workspace', True), ('private', False)])
def test_session_frontier_and_restarted_decision(tmp_path, scope, eligible):
    """A read after the 24th prompt turn remains part of the named release decision after restart. An eligible
    decision releases every authored field, including its condition and limitations."""
    ctx, manager, config, source = _setup(tmp_path, scope)
    for index in range(23):
        manager.record_user_turn('member', f'Fictional camera check {index}.')
    _read(manager, ctx.store, source)
    journal = _prepare(ctx, config)
    assert len(journal.pending['transcript']) == 24
    record = _save(ctx, journal)
    ctx.store = KnowledgeStore(str(ctx.store.store_path), browser_config=lambda: config)
    decision = eligibility_for_statement(ctx, 'member', record, 'local')
    assert decision.eligible is eligible
    if eligible:
        receipt = json.loads(decision.decision_path.read_bytes())
        assert receipt['role'] == 'lead' and receipt['edition_sha256'] == sha256(statement_edition(ctx.store.get_entry(record)))
        edition = json.loads(receipt['edition_utf8'])
        assert {name: edition[name] for name in RELEASED} == RELEASED
    else:
        assert decision.reason == 'private'


def test_declared_reference_requires_bytes_from_the_selection_snapshot(tmp_path):
    """A projected note that differs from the original selected projection marks the review unknown."""
    ctx, _, config, source = _setup(tmp_path, 'workspace')
    receipts = []
    with ctx.store.locked():
        item, = _load_referenced_store_entries(ctx.store, {source}, 'member', capture=receipts)
    journal = _prepare(ctx, config, referenced=[dict(item, content_head='Different wording.')], injections=receipts)
    decision = eligibility_for_statement(ctx, 'member', _save(ctx, journal), 'local')
    assert decision.reason == 'unknown'


@pytest.mark.parametrize('change,reason', [
    ('role', 'no_destination_approval'), ('approval', 'unverified_capture_or_policy'),
    ('edition', 'edition_not_approved'), ('source', 'input_changed'), ('destination', 'no_destination_approval'),
    ('unfinished', 'unverified_basis_or_edition'), ('opaque', 'unknown'), ('uncaptured', 'missing_capture'),
])
def test_incomplete_or_changed_statement_is_held(tmp_path, change, reason):
    """An incomplete binding, unclassified exposure, changed source or changed approval prevents release for its own
    reason. The edition case saves a rationale nobody approved while the captured policy stays unchanged."""
    ctx, manager, config, source = _setup(tmp_path, 'workspace')
    _read(manager, ctx.store, source)
    if change == 'opaque':
        manager.log_tool_call('member', 'custom_tool', {}, 'Fictional software output.', 1)
    journal = _prepare(ctx, config)
    fields = dict(FIELDS, rationale='The camera is unreliable.') if change == 'edition' else FIELDS
    record = _save(ctx, journal, fields)
    if change == 'role':
        config.users['member']['role'] = 'observer'
    elif change == 'approval':
        config.raw['release_destinations']['local']['statement_editions'] = []
    elif change == 'source':
        ctx.store.update_entry_metadata(source, 'annotation', 'Newer camera annotation.')
    elif change == 'unfinished':
        path = journal.path
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b''.join(lines[:-1]))
    elif change == 'uncaptured':
        record = ctx.store.write_entry('decision', QUOTE, 'member', metadata=FIELDS)
    destination = 'other' if change == 'destination' else 'local'
    decision = eligibility_for_statement(ctx, 'member', record, destination)
    assert (decision.eligible, decision.reason) == (False, reason)


def test_uninstrumented_investigation_stays_local(tmp_path):
    """A general finding without a bounded worker ledger has no export basis."""
    ctx, _, _, _ = _setup(tmp_path, 'workspace')
    finding = ctx.store.write_entry('finding', 'Fictional camera measurement.', 'member')
    assert eligibility_for_finding(ctx, 'member', finding, 'local').reason == 'missing_capture'


def test_source_change_after_projection_preserves_original_version(tmp_path):
    """A note revised after selection keeps its original version in the receipt and blocks a current export."""
    ctx, _, config, source = _setup(tmp_path, 'workspace')
    receipts = []
    with ctx.store.locked():
        item, = _load_referenced_store_entries(ctx.store, {source}, 'member', capture=receipts)
    original_version = receipts[0]['sources'][0]['version']
    ctx.store.update_entry_metadata(source, 'summary_text', 'Revised fictional camera record.')
    journal = _prepare(ctx, config, referenced=[item], injections=receipts)
    decision = eligibility_for_statement(ctx, 'member', _save(ctx, journal), 'local')
    ledger, = (journal.path.parent / '.review-exposure').glob('*.json')
    assert ['record', source, original_version] in json.loads(ledger.read_bytes())['items']
    assert decision.reason == 'input_changed'


def test_private_prepared_task_is_part_of_the_greeting(tmp_path):
    """Two private investigations are captured, one still active and one named only as the task behind a shared result."""
    from opal.distributed.session_release_basis import prepared_receipt
    from opal.session_updates import SessionUpdate
    ctx, _, _, _ = _setup(tmp_path, 'workspace')
    key = ctx.store.write_entry('background_task', 'Fictional active camera check.', 'member', share_scope='private')
    finished = ctx.store.write_entry('background_task', 'Fictional finished camera check.', 'member', share_scope='private')
    result = ctx.store.write_entry('finding', 'Fictional camera result.', 'member')
    active, task, finding = [ctx.store.get_entry(item) for item in (key, finished, result)]
    updates = [
        SessionUpdate('active_investigation', key, active.timestamp, 'member', active.content, task_entry_id=key),
        SessionUpdate('investigation_result', result, finding.timestamp, 'member', finding.content, task_entry_id=finished),
    ]
    with ctx.store.locked():
        receipt = prepared_receipt(ctx.store, 'member', [active, task, finding], updates, None, 'Fictional greeting.')
    scopes = {source['id']: source['scope'] for source in receipt['sources']}
    assert scopes == {key: 'private', finished: 'private', result: 'workspace'}


def test_imported_execution_claim_requires_pinned_receipt(tmp_path):
    """A completed local task with no private admission and broker receipt cannot qualify for result clearance."""
    from opal.distributed.release_basis import verified_trial_capture
    ctx, _, _, _ = _setup(tmp_path, 'workspace')
    key = ctx.store.write_entry('background_task', 'Fictional camera trial.', 'member',
                                metadata=dict(investigation_status='completed', capture_status='complete'))
    assert verified_trial_capture(ctx, 'member', key, 'local') is None
