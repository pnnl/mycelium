"""Verify that a receiver's ordinary scientific operators use only entitled released advice and acquisition evidence.

Read actual Git editions through distinct grants and exercise Germinate, Signal and the measurement provenance
reader. These checks measure their deterministic inputs and routing; they make no claim about model judgment.
"""
from datetime import datetime, timezone
import json

import pytest
import yaml

from opal.distributed.federation_science import configured_direction, directions, measurement_basis
from opal.networking.session_direction import direction
from opal.networking.inbox import InboxItem, InboxStore
from opal.project_config import ProjectConfig
from opal.knowledge.project_memory import build_project_memory_view
from opal.distributed.relay_protocol import ADDRESS, canonical, digest
from opal.networking.signal_stage import current_inbox_item
from tests.components.distributed.multisite.test_federation_readers import publish_thread, shared_planner_prompt
from tests.components.distributed.multisite.test_federation_subscriptions import Exchange, notice, question

pytestmark = pytest.mark.gate
APPLIES = 'Orion paired runs only.'
MEMBER = 'local-jeff'
OTHER = 'other-jeff'


def _release(kind, key, text, **changes):
    header, raw = question(key, text)
    page = dict(json.loads(raw), type=kind, condition=APPLIES, **changes)
    packet = canonical(page)
    return dict(header, version=digest(packet), **{k:page[k] for k in ('deps','links','file_hashes')}), packet


def _ref(release):
    return {key:release[0][key] for key in ADDRESS}


def _operator_config(x, tmp_path):
    path = tmp_path / 'operator'
    path.mkdir()
    raw = dict(x.ctx.project_config.raw, users={MEMBER:dict(role='methods-lead'),OTHER:dict(role='reader')},
               project=dict(objectives=[]))
    (path / 'project.yaml').write_text(yaml.safe_dump(raw))
    config = ProjectConfig(str(path))
    x.ctx.project_config = config
    x.ctx.store._browser_config = lambda: config
    x.ctx.store._index._browser_config = lambda: config
    return config


def _strategy():
    return dict(owner='source-author', applicability=APPLIES, action='route_method_question',
                recipient_role='methods-lead', expires_at='2099-01-01T00:00:00Z')


def test_local_adoption_and_source_scope_govern_both_germinate_inputs(tmp_path, monkeypatch):
    """Peer aims and questions are visible only to their authorized reader; an approved config row alone makes the aim a local objective."""
    x = Exchange(tmp_path, monkeypatch)
    config = _operator_config(x, tmp_path)
    x.follow()
    objective = _release('objective','O1','Validate Orion scale.',objective=dict(owner='source-author',applicability=APPLIES))
    q = _release('question', 'Q1', 'Are its readings comparable?')
    s = _release('communication_strategy', 'S1', 'Route calculation questions.', communication_strategy=_strategy())
    x.push('restricted', [objective, q, s])
    x.receive(2)
    local = lambda who: direction(x.ctx.store, objectives=list(config.project_objectives), user_id=who, referenced_entry_ids=[])
    first = local(MEMBER)
    assert not first['objectives'] and {r['type'] for r in first['peer_directions']} == {'question','objective','communication_strategy'}
    assert 'Validate Orion scale.' not in shared_planner_prompt(x.ctx) and 'peer_directions' not in local(OTHER)
    adopted = next(row for row in first['peer_directions'] if row['type'] == 'objective')
    config.raw['project']['objectives'].append(dict(id='local-aim', outcome='Compare the locally approved calibration.',
        owner=MEMBER, adopted_from=dict(approved_by=MEMBER, scope='workspace', edition=adopted['edition'])))
    assert [r['id'] for r in local(MEMBER)['objectives']] == ['local-aim']
    assert not local(OTHER)['objectives'] and 'locally approved calibration' not in shared_planner_prompt(x.ctx)
    assert build_project_memory_view(x.ctx.store, MEMBER)['peer_directions']
    # A separate approved public release makes that exact source available to the shared operator.
    x.push('cleared', [objective])
    x.receive(2)
    shared = shared_planner_prompt(x.ctx)
    assert 'Validate Orion scale.' in shared and 'locally approved calibration' in shared
    assert 'Are its readings comparable?' not in shared and 'Route calculation questions.' not in shared
    config.raw['project']['objectives'][0]['adopted_from']['approved_by'] = OTHER
    with pytest.raises(ValueError, match='explicit local owner'):
        local(MEMBER)


def _ordinary_item(ctx, inbox):
    local = ctx.store.write_entry('finding', 'Check the independent lamp.', MEMBER)
    thread = publish_thread(ctx.store, 'lamp', 'Review the lamp check.', local)
    authoring = ctx.store.write_entry('relationship', 'Prepare local lamp check.', 'system',
                                      metadata=dict(federation_reader_version=1, federation_input_ids=[thread]))
    for user in (MEMBER, OTHER):
        inbox.enqueue(InboxItem.create(workspace_id=ctx.workspace_id, recipient_user_id=user,
                      thread_id='lamp', source_entry_id=thread, material_version='lamp', message='Review the lamp check.',
                      authoring_id=authoring, evidence_entry_ids=(local,), reason='local review', target_advanced='', utility=0.7))


def test_current_strategy_routes_only_eligible_question_and_recipient(tmp_path, monkeypatch):
    """The entitled methods lead gets one inbox row; an expired, withdrawn, misclassified or ambiguously staffed policy loses its effect."""
    x = Exchange(tmp_path, monkeypatch)
    config = _operator_config(x, tmp_path)
    x.follow()
    q = _release('question','Q1','Which Orion calculation applies?')
    s = _release('communication_strategy','S1','Send calculation questions to the methods lead.',communication_strategy=_strategy())
    x.push('restricted', [q, s])
    x.receive(2)
    peer = directions(x.ctx.store, MEMBER)
    ids = {row['type']:row for row in peer}
    inbox = InboxStore(x.ctx.root)
    pull = lambda who: current_inbox_item(x.ctx.store, inbox, who, workspace_id=x.ctx.workspace_id)
    _ordinary_item(x.ctx, inbox)
    assert pull(MEMBER).reason == 'local review'
    rule = dict(owner=MEMBER, question=ids['question']['edition'], strategy=ids['communication_strategy']['edition'],
                action='route_method_question', applicability=APPLIES)
    config.raw['signal'] = dict(method_question_rules=[rule])
    item = pull(MEMBER)
    assert item.message.startswith('source-author at org-a asks: Which Orion calculation applies?')
    assert pull(MEMBER).delivery_id == item.delivery_id and len(inbox.prepared_items(MEMBER)) == 2
    assert pull(OTHER).reason == 'local review' and len(inbox.prepared_items(OTHER)) == 1
    rule['applicability'] = 'Other instrument.'
    assert pull(MEMBER).reason == 'local review'
    rule['applicability'] = APPLIES
    config.users[OTHER]['role'] = 'methods-lead'
    assert pull(MEMBER).reason == 'local review' and pull(OTHER).reason == 'local review'
    config.users[OTHER]['role'] = 'reader'
    from opal.distributed import federation_signal
    with monkeypatch.context() as clock:
        clock.setattr(federation_signal, 'configured_direction', lambda store, edition, viewer: configured_direction(
            store, edition, viewer, now=datetime(2100, 1, 1, tzinfo=timezone.utc)))
        assert pull(MEMBER).reason == 'local review'
    x.push('restricted', [notice(s, 'withdrawn', reason='withdrawn')])
    x.receive(2)
    assert pull(MEMBER).reason == 'local review'


def test_routes_and_paraphrases_count_once_and_independent_acquisitions_stay_distinct(tmp_path, monkeypatch):
    """One file on two feeds and an explicitly cited paraphrase share its one acquisition and source edition; another file
    from the same site has its own single acquisition and edition."""
    x = Exchange(tmp_path, monkeypatch)
    config = _operator_config(x, tmp_path)
    h1, h2 = digest(b'acquisition one'), digest(b'acquisition two')
    config.raw['enterprise_federation']['reviewed_acquisitions'] = {h1:'run-01',h2:'run-02'}
    first = _release('finding','F1','First acquisition.',file_hashes=[h1])
    echo = _release('finding','echo','Paraphrase of first acquisition.',deps=[_ref(first)])
    second = _release('finding','F2','Another acquisition from this instrument.',file_hashes=[h2])
    x.follow()
    x.push('restricted', [first, echo, second])
    x.push('cleared', [first])
    x.receive(2)
    ctx = x.ctx
    entries = ctx.store.read_entries(user='remote_import', viewer=MEMBER)
    assert len(entries) == 3
    facts = {r.content:measurement_basis(ctx.store,r,MEMBER) for r in entries}
    original, repeat, independent = [facts[text] for text in ('First acquisition.', 'Paraphrase of first acquisition.',
                                                               'Another acquisition from this instrument.')]
    assert all(row['ancestry_complete'] for row in facts.values())
    assert original['acquisition_groups'] == repeat['acquisition_groups'] and original['source_editions'] == repeat['source_editions']
    assert len(original['acquisition_groups']) == len(independent['acquisition_groups']) == 1
    assert original['acquisition_groups'] != independent['acquisition_groups']
    assert [edition[3:] for edition in original['source_editions']] == [['F1', first[0]['version']]]
    assert [edition[3:] for edition in independent['source_editions']] == [['F2', second[0]['version']]]


def test_withdrawal_qualifies_only_members_who_lost_their_last_eligible_route(tmp_path, monkeypatch):
    """The public reader loses support first; the project reader keeps the same method until that route is withdrawn too."""
    from opal.knowledge.scientific_premises import premise_state
    from tests.components.distributed.multisite.test_federation_subscriptions import _queue_investigation

    x = Exchange(tmp_path, monkeypatch)
    first = _release('finding', 'M1', 'The earlier reference reading.')
    claim = _release('finding', 'F1', 'Claim using the earlier reference.', deps=[_ref(first)])
    x.follow()
    x.push('cleared', [first, claim])
    x.push('restricted', [first])
    x.receive(2)
    ctx = x.ctx
    rows = {r.content:r.entry_id for r in ctx.store.read_entries(viewer=MEMBER)}
    claim_id = rows['Claim using the earlier reference.']
    decision = ctx.store.write_entry('decision', 'Follow the reference measurement.', MEMBER, derived_from=[claim_id])
    queued = _queue_investigation(ctx, 'Inspect the claim', ['ctx:' + decision])
    unrelated = ctx.store.write_entry('observation', 'Independent run.', MEMBER)
    x.push('cleared', [notice(first, 'withdrawn', reason='withdrawn')])
    x.receive(2)
    state = premise_state(ctx.store)
    expected = dict(basis_changed=True, reasons=[dict(kind='released_premise_changed')])
    for key in (claim_id, decision, queued):
        assert not state.qualification(key, MEMBER) and state.qualification(key, OTHER) == expected
    x.push('restricted', [notice(first, 'withdrawn', reason='withdrawn')])
    x.receive(2)
    state = premise_state(ctx.store)
    assert ctx.store.get_visible_entry(claim_id, MEMBER)
    assert all(state.qualification(key, MEMBER) == expected for key in (claim_id, decision, queued))
    assert not state.qualification(unrelated, MEMBER)


def test_project_supersession_does_not_change_public_record_until_public_notice(tmp_path, monkeypatch):
    """An entitled reader sees the predecessor retire immediately; its public record stays identical until the
    separately cleared qualification. The public reader's memory lists that record and the local result based on it throughout."""
    from types import SimpleNamespace
    from starlette.testclient import TestClient
    from opal.optimization.browser_http import PREFIX, create_browser_app
    from opal.optimization.browser_http_auth import LocalSessions, Principal
    from opal.distributed.federation_dispatch import task_ready
    from opal.distributed.federation_origin import visible_origins
    from opal.distributed.federation_subscriptions import journal
    from opal.knowledge.scientific_premises import premise_state

    x = Exchange(tmp_path, monkeypatch)
    _operator_config(x, tmp_path)
    ctx = x.ctx
    old = _release('finding', 'feature', 'Initial shared acquisition.')
    new = _release('finding', 'feature', 'Protected recalibrated acquisition.', links=[dict(relation='refines', target=_ref(old))])
    x.follow()
    x.push('cleared', [old])
    x.push('restricted', [old])
    x.receive(2)
    source, = ctx.store.read_entries(viewer=MEMBER)
    child_id = ctx.store.write_entry('finding', 'Local result based on the initial acquisition.', MEMBER, derived_from=[source.entry_id])
    origin = 'http://127.0.0.1:8992'
    sessions = LocalSessions(tmp_path / 'cookie', origin)
    catalog = SimpleNamespace(context=lambda _:ctx, member=lambda ws,user:ws == ctx.workspace_id and user in ctx.project_config.users)
    url = PREFIX + '/workspaces/lab/records/' + source.entry_id
    with TestClient(create_browser_app(sessions, catalog), base_url=origin) as client:
        def record(who):
            grant = sessions.issue(Principal(who, 'lab'))
            client.post(PREFIX + '/session/exchange', data={'grant': grant}, headers={'Origin':origin})
            response = client.get(url)
            assert response.status_code == 200, response.text
            return response.json()['record']

        before = record(OTHER)
        memory = build_project_memory_view(ctx.store, OTHER)
        listed = {'ctx:' + source.entry_id, 'ctx:' + child_id}
        assert {row['context_id'] for row in memory['records']} == listed
        x.push('restricted', [new, notice(old, 'superseded', replacement=_ref(new))])
        x.receive(2)
        assert record(OTHER) == before and build_project_memory_view(ctx.store, OTHER) == memory
        assert visible_origins(ctx, OTHER, source.entry_id)[0]['historical'] is False
        assert not premise_state(ctx.store).qualification(child_id, OTHER)
        member = record(MEMBER)
        assert member['stale'] and member['basis_changed'] and premise_state(ctx.store).qualification(child_id, MEMBER)
        assert visible_origins(ctx, MEMBER, source.entry_id)[0]['historical']
        assert not task_ready(ctx, source, viewer=MEMBER) and task_ready(ctx, source, viewer=OTHER)

        # Simulate a retained workspace written by a receiver that copied
        # every supersession into the common mirror, then restart its worker.
        ctx.store.flag_stale(source.entry_id, 'Origin superseded this edition', source.entry_id)
        ctx.store.update_entry_metadata(source.entry_id, 'basis_changed', True)
        with journal(ctx, 'enterprise') as (_, db):
            with db:
                db.execute("DELETE FROM schedule WHERE kind='scoped-corrections-v2'")
        assert record(OTHER) == before and build_project_memory_view(ctx.store, OTHER) == memory
        assert record(MEMBER)['stale']
        x.receive(2)
        restored = ctx.store.get_entry(source.entry_id)
        assert not restored.stale and 'basis_changed' not in restored.metadata
        assert record(OTHER) == before and build_project_memory_view(ctx.store, OTHER) == memory
        assert not premise_state(ctx.store).qualification(child_id, OTHER)
        assert premise_state(ctx.store).qualification(child_id, MEMBER)['reasons'] == [
            dict(kind='released_premise_changed', source_id=source.entry_id, version=old[0]['version'])]

        x.push('cleared', [notice(old, 'qualified', review='approved', reason='basis_changed')])
        x.receive(2)
        public = record(OTHER)
        assert public['basis_changed'] and not public['stale'] and new[0]['version'] not in json.dumps(public)
        current = build_project_memory_view(ctx.store, OTHER)
        assert {row['context_id'] for row in current['records']} == listed
        assert all(row['basis_changed'] for row in current['records']) and new[0]['version'] not in json.dumps(current)
        assert not task_ready(ctx, source, viewer=OTHER) and record(MEMBER)['stale']


def _retain_original_imports(x, releases):
    import base64
    from evals.multisite.upgrade import _alias
    from opal.distributed.federation_access import bind_aliases
    from opal.distributed.relay_import import import_selected_page

    pin = x.push('restricted', releases)
    feed = x.rules['feeds']['restricted']
    ids, aliases = [], []
    for seq, (header, raw) in enumerate(releases, 1):
        event = dict(header, seq=seq)
        row = dict(commit=pin, seq=seq, digest=digest(canonical(event)), event=event)
        selected = dict(row, status='selected', reasons=['file_match'], body_b64=base64.b64encode(raw))
        entry_id = import_selected_page(x.ctx, 'enterprise', feed, row, selected, confirmed_releases=[])
        entry = x.ctx.store.get_entry(entry_id)
        operation = entry.metadata['publication_operation']
        manifest = x.ctx.root / 'relay-imports' / (operation.removeprefix('relay-import:') + '.json')
        aliases.append(_alias(json.loads(manifest.read_bytes()), entry.to_dict(), operation, 'enterprise', feed))
        ids.append(entry_id)
    bind_aliases(x.ctx.root, aliases)
    return ids


def test_repair_restores_retained_relay_search_and_preserves_legacy_notices(tmp_path, monkeypatch):
    """The worker restores an aliased public search result and preserves exact withdrawals and qualifications from its original relay."""
    from opal.distributed.federation_subscriptions import journal
    from opal.knowledge.network_context import discover
    from opal.distributed.relay_premises import record_notice
    from opal.distributed.relay_receiver import _notice

    x = Exchange(tmp_path, monkeypatch)
    ctx = x.ctx
    releases = [_release('finding', name, 'Spectrometer acquisition ' + name) for name in ('archived', 'retired', 'qualified')]
    archived, retired, qualified = _retain_original_imports(x, releases)
    held = {canonical(_ref(item)): (_ref(item), ctx.store.get_entry(entry_id))
            for item, entry_id in zip(releases, (archived, retired, qualified))}
    legacy = [notice(releases[1], 'withdrawn', reason='withdrawn'),
              notice(releases[2], 'qualified', review='approved', reason='basis_changed')]
    for seq, (header, _) in enumerate(legacy, len(releases) + 1):
        event = dict(header, seq=seq)
        record_notice(ctx, event)
        _notice(ctx, event, held, ctx.root)
    x.follow()
    x.push('cleared', releases)
    x.receive(2)
    successors = [_release('finding', item[0]['page'], 'Recalibrated ' + item[0]['page'],
                           links=[dict(relation='refines', target=_ref(item))]) for item in releases]
    x.push('restricted', [*successors, *(notice(old, 'superseded', replacement=_ref(new))
                                         for old, new in zip(releases, successors))])
    x.receive(2)
    for entry_id in (archived, qualified):
        ctx.store.flag_stale(entry_id, 'Origin superseded this edition', entry_id)
    for entry_id in (archived, retired, qualified):
        ctx.store.update_entry_metadata(entry_id, 'basis_changed', True)
    with journal(ctx, 'enterprise') as (_, db):
        with db:
            db.execute("DELETE FROM schedule WHERE kind='scoped-corrections-v2'")
            db.execute("INSERT OR REPLACE INTO schedule VALUES('scoped-corrections-v1','done')")
    def search():
        result = discover(ctx.store, OTHER, 'Spectrometer acquisition', mode='network')
        return {r['entry_id'] for r in result['entries']}
    assert archived not in search()
    x.receive(2)
    assert archived in search() and retired not in search()
    current = ctx.store.get_visible_entry(archived, OTHER)
    assert not current.stale and 'basis_changed' not in current.metadata and ctx.store.get_visible_entry(archived, MEMBER).stale
    historical = ctx.store.get_visible_entry(retired, OTHER)
    assert historical.stale and historical.stale_reason.startswith('Origin withdrawn')
    changed = ctx.store.get_visible_entry(qualified, OTHER)
    assert changed.metadata['basis_changed'] and not changed.stale
