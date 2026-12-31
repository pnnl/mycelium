"""Verify the deterministic publication of an already-prepared member decision.

Use local authenticated turns and the production command and session journal to
exercise eligibility, exact target versions and repeatable outcomes. These cases
start at the review boundary and do not assess model selection or interpretation.
"""
import json
from types import SimpleNamespace
import yaml
import pytest

from opal import intent_review, session_integration
from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.browser_basis import canonical, sha256
from opal.distributed.release_basis import eligibility_for_statement
from opal.review_journal import SessionReviewJournal
from opal.optimization.session_decisions import apply_prepared_decision, prepare_context
from opal.distributed.session_release_basis import review_capture
from opal.distributed.statement_release import statement_edition
from tests.components.intent_extraction.decision_support import (
    CHAT, MEMBER, RULING, WORKSPACE, member_client, open_sensor_record, post, workspace,
)

pytestmark = pytest.mark.gate
MODEL = 'fictional-post-review-contract'


@pytest.fixture
def automatic_review(monkeypatch):
    """Keep managers off the shared five-second review sweep, and record which opt in and any model request."""
    seen = SimpleNamespace(opted_in=[], model_requests=[])

    def refuse(**request):
        seen.model_requests.append(request)
        raise AssertionError('These cases must not request a model review')

    monkeypatch.setattr(session_integration, 'enable_capture', seen.opted_in.append)
    monkeypatch.setattr(intent_review, 'llm_call', refuse)
    return seen


def _record(ctx, text, *, actor=MEMBER, authenticated=True, chat=None):
    chat = chat or str(len(list((ctx.root/'sessions').rglob('*.jsonl'))))
    if authenticated:
        ctx.manager.record_member_message(actor, text, 'ruling', conversation_id=chat)
    else:
        ctx.manager.record_user_turn(actor, text, conversation_id=chat)
    path = ctx.root/'sessions'/actor/(ctx.manager.active_session_id(actor, conversation_id=chat)+'.jsonl')
    journal = SessionReviewJournal(path)
    journal.next_interval(user_id=actor, session_id=path.stem)
    return journal


def _proposal(action='create', target=None, anchor='', condition='', exceptions='', rationale='', audience=None):
    return dict(action=action, turn=0, target=target, anchor=anchor, condition=condition,
                exceptions=exceptions, rationale=rationale, audience=audience or [])


def _prepare(ctx, journal, proposal):
    config = ctx.project_config.reload()
    context = prepare_context(ctx.store, config, MEMBER, WORKSPACE, journal)
    quote = journal.pending['transcript'][0]['content']
    request = dict(model=MODEL, system='fictional reviewer', messages=[dict(role='user', content=quote)])
    review_capture(journal, config, ctx.store, MEMBER, [], [], None, request, decision_context=context,
                   expected_prompt=quote, expected_system=request['system'])
    journal.append(dict(event='review_prepared', operation_id=journal.pending['operation_id'],
                        decision_context=context, parsed={'decision_actions':[proposal]}))
    return context


def _apply(ctx, journal):
    return apply_prepared_decision(ctx.store, ctx.project_config, MEMBER, WORKSPACE, journal)


def _write(ctx, text, proposal, *, chat=None):
    journal = _record(ctx, text, chat=chat)
    _prepare(ctx, journal, proposal)
    record = _apply(ctx, journal)
    journal.complete({'decision_ids':[record] if record else []})
    return record


def _decisions(ctx):
    return [entry.to_dict() for entry in ctx.store.read_entries(entry_type='decision')]


def _policy(ctx, editions):
    path = ctx.root / 'project.yaml'
    config = yaml.safe_load(path.read_text())
    config['release_destinations'] = {'local': dict(approval_id='contract-fixture', actors=[MEMBER],
        statement_roles=['lead'], model=MODEL, inputs=[], statement_editions=editions)}
    path.write_text(yaml.safe_dump(config))
    ctx.project_config.reload()


def _edition(text, state, condition, reason, limitation=''):
    record = SimpleNamespace(source_user=MEMBER, metadata=dict(effective_text=text, condition=condition,
        limitations=limitation, decision_state=state, audience='workspace', rationale=reason))
    return sha256(statement_edition(record))


def test_exact_ruling_and_reversal_survive_restart(tmp_path):
    """Reverse one precisely named ruling, retain its original applicability, and leave a distinct decision active."""
    ctx = workspace(tmp_path)
    condition = 'until calibration is complete'
    reason = 'No rationale recorded.'
    undo = 'I hereby reverse the pause on sensor B summaries.'
    other = 'I have decided to pause archive indexing.'
    _policy(ctx, [_edition(RULING, 'active', condition, reason), _edition(undo, 'reversed', condition, reason)])
    first = _write(ctx, RULING, _proposal(condition=condition))
    initial = ctx.store.get_entry(first)
    assert eligibility_for_statement(ctx, MEMBER, first, 'local').eligible
    separate = _write(ctx, other, _proposal())
    other_edition = effective_version(ctx.store.get_entry(separate))
    journal = _record(ctx, undo)
    proposal = _proposal('reverse', first, 'sensor B summaries')
    _prepare(ctx, journal, proposal)
    assert _apply(ctx, journal) == _apply(ctx, journal) == first
    journal.complete({'decision_ids':[first]})
    current = ctx.store.get_entry(first)
    assert current.metadata['replaces_version'] == effective_version(initial)
    assert current.metadata['decision_version'] == 2 and current.metadata['decision_state'] == 'reversed'
    assert effective_version(ctx.store.get_entry(separate)) == other_edition
    from opal.knowledge.knowledge_store import KnowledgeStore
    ctx.store = KnowledgeStore(str(ctx.store.store_path), browser_config=ctx.project_config.reload)
    disposition = eligibility_for_statement(ctx, MEMBER, first, 'local')
    assert disposition.eligible


def test_reversal_over_an_approved_prior_has_an_exact_new_edition(tmp_path):
    """A verified local prior and its successor must each pass the same named policy and release as distinct bytes."""
    ctx = workspace(tmp_path)
    condition = 'until calibration is complete'
    reason = 'No rationale recorded.'
    undo = 'I reverse the pause on sensor B summaries.'
    _policy(ctx, [_edition(RULING, 'active', condition, reason), _edition(undo, 'reversed', condition, reason)])
    key = _write(ctx, RULING, _proposal(condition=condition))
    old = eligibility_for_statement(ctx, MEMBER, key, 'local')
    assert old.eligible and _write(ctx, undo, _proposal('reverse', key, 'sensor B summaries')) == key
    current = eligibility_for_statement(ctx, MEMBER, key, 'local')
    assert current.eligible and current.digest != old.digest


@pytest.mark.parametrize('text', ['Maybe we should pause summaries.', 'I prefer to pause summaries.',
                                  'Jon said “I have decided to pause summaries.”', 'I have decided to quote another ruling.'])
def test_unasserted_or_quoted_preferences_do_not_write(tmp_path, text):
    """A prepared create proposal without the speaker's own direct ruling produces zero decisions."""
    ctx = workspace(tmp_path)
    assert _write(ctx, text, _proposal()) is None and not ctx.store.read_entries(entry_type='decision')


def test_unbound_member_field_has_no_authority(tmp_path):
    """A plain MCP user turn cannot become an authoritative ruling just by naming the configured member."""
    ctx = workspace(tmp_path)
    journal = _record(ctx, RULING, authenticated=False)
    assert prepare_context(ctx.store, ctx.project_config, MEMBER, WORKSPACE, journal) is None


def test_revoked_actor_is_rechecked_before_write(tmp_path):
    """A member whose role was revoked after model preparation cannot write the prepared edition."""
    ctx = workspace(tmp_path)
    journal = _record(ctx, RULING)
    _prepare(ctx, journal, _proposal())
    path = ctx.root/'project.yaml'
    config = yaml.safe_load(path.read_text())
    config['users'][MEMBER]['role'] = 'observer'
    path.write_text(yaml.safe_dump(config))
    assert _apply(ctx, journal) is None and not ctx.store.read_entries(entry_type='decision')


def test_ambiguous_and_late_conditions_are_preserved(tmp_path):
    """An exception past the 500-character preview is shown in full, and a reversal that fits two active rules changes neither."""
    ctx = workspace(tmp_path)
    tail = 'except archived frames.'
    rule = 'I have decided to pause camera records for ' + ('north ' * 90) + tail
    first = _write(ctx, rule, _proposal(exceptions=tail))
    second = _write(ctx, 'I have decided to pause camera records for east only.', _proposal())
    before = _decisions(ctx)
    journal = _record(ctx, 'I reverse the pause on camera records.')
    context = _prepare(ctx, journal, _proposal('reverse', first, 'camera records'))
    shown = {item['id']: item for item in context['block']['prior_decisions']}
    assert shown[first]['text'].endswith(tail) and shown[first]['exceptions'] == tail and second in shown
    assert _apply(ctx, journal) is None and _decisions(ctx) == before


def test_authentication_and_idempotency_on_http_entrypoint(tmp_path, automatic_review):
    """The server takes identity from the cookie and handles duplicate messages without adding a second turn.
    Accepting a message opts its workspace into quiet-period review and requests no review itself."""
    ctx = workspace(tmp_path)
    with member_client(ctx) as client:
        assert post(client, RULING, 'one', actor=MEMBER).status_code == 422
        reply = post(client, RULING, 'one')
        assert reply.status_code == 200 and post(client, RULING, 'one').json()['duplicate']
        assert post(client, 'A different local message.', 'one').status_code == 422
    path = ctx.root/'sessions'/MEMBER/(reply.json()['session_id']+'.jsonl')
    turns = [e for e in map(json.loads,path.read_bytes().splitlines()) if e['event']=='turn']
    assert len(turns) == 1 and turns[0]['authenticated_member']['actor'] == MEMBER
    ctx.manager.wait_for_reviews()
    assert ctx.manager in automatic_review.opted_in and not automatic_review.model_requests


def test_stale_or_wrong_author_target_cannot_be_changed(tmp_path):
    """A proposal prepared against an old version or another member's ruling never changes its target."""
    ctx = workspace(tmp_path)
    key = _write(ctx, RULING, _proposal(condition='until calibration is complete'))
    journal = _record(ctx, 'I reverse the pause on sensor B summaries.')
    _prepare(ctx, journal, _proposal('reverse', key, 'sensor B summaries'))
    ctx.store.update_entry_metadata(key, 'effective_text', 'An independently amended camera rule.')
    amended = _decisions(ctx)
    assert _apply(ctx, journal) is None and _decisions(ctx) == amended
    peer = ctx.store.write_entry('decision', RULING, 'peer', metadata=dict(effective_text=RULING, decision_state='active'))
    before = _decisions(ctx)
    journal = _record(ctx, 'I reverse the pause on sensor B summaries.')
    context = _prepare(ctx, journal, _proposal('reverse', peer, 'sensor B summaries'))
    assert peer not in {row['id'] for row in context['block']['prior_decisions']}
    assert _apply(ctx, journal) is None and _decisions(ctx) == before


@pytest.mark.parametrize('scope, ruling, people', [
    ('workspace', RULING, []),
    ('private', 'I have decided to pause sensor B summaries for lead until calibration is complete.', [MEMBER]),
], ids=['workspace', 'private'])
def test_revision_preserves_scope_and_prior_version(tmp_path, scope, ruling, people):
    """An explicit amendment preserves the same owned record, its sharing scope and audience, the latest condition
    and the precise previous version. The member reads a record of the given scope before ruling, so the ruling takes
    that scope, and the amendment names no audience of its own."""
    ctx = workspace(tmp_path)
    open_sensor_record(ctx, scope)
    key = _write(ctx, ruling, _proposal(condition='until calibration is complete', audience=people), chat=CHAT)
    original = ctx.store.get_entry(key)
    prior = effective_version(original)
    text = 'I amend the pause on sensor B summaries until the cover is dry, except archived frames.'
    revised = _write(ctx, text, _proposal('revise', key, 'sensor B summaries',
                                           'until the cover is dry', 'except archived frames'))
    current = ctx.store.get_entry(key)
    assert revised == key and current.metadata['replaces_version'] == prior and current.metadata['decision_version'] == 2
    assert current.metadata['condition'] == 'until the cover is dry' and current.metadata['limitations'] == 'except archived frames'
    assert current.share_scope == original.share_scope == scope
    assert current.metadata['audience'] == original.metadata['audience']
    assert current.metadata['intended_people'] == (people or ['workspace'])


def test_omitted_exception_holds_the_proposal(tmp_path):
    """A recognized direct ruling with an unrepresented final exception produces no persisted decision."""
    ctx = workspace(tmp_path)
    text = 'I have decided to pause sensor B summaries except archived frames.'
    assert _write(ctx, text, _proposal()) is None and not _decisions(ctx)


def test_browser_projection_is_captured_before_member_authors_a_ruling(tmp_path, automatic_review):
    """Reading a private browser record stores its exact input version and prevents workspace publication."""
    from opal.optimization.browser_http import PREFIX
    ctx = workspace(tmp_path)
    key = ctx.store.write_entry('observation', 'Fictional private camera note.', MEMBER, share_scope='private')
    version = sha256(canonical(ctx.store.get_entry(key).to_dict()))
    with member_client(ctx) as client:
        response = client.get(f'{PREFIX}/workspaces/{WORKSPACE}/records/{key}')
        assert response.status_code == 200
        reply = post(client, RULING, 'after-private-view')
    journal = SessionReviewJournal(ctx.root/'sessions'/MEMBER/(reply.json()['session_id']+'.jsonl'))
    journal.next_interval(user_id=MEMBER, session_id=journal.path.stem)
    _prepare(ctx, journal, _proposal(condition='until calibration is complete'))
    saved = ctx.store.get_entry(_apply(ctx, journal))
    ledger, = journal.path.parent.glob('.review-exposure/*.json')
    state = json.loads(ledger.read_bytes())
    assert ['record', key, version] in state['items']
    assert state['private'] and state['unknown'] and saved.share_scope == 'private'
    assert not automatic_review.model_requests
