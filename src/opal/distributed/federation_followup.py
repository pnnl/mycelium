"""Apply a received method to authorized local readings and record the owner's follow-up decision.

The configured rule fixes the dataset, columns, run and threshold before either calculation.
The initial action needs the exact claim and private answer from the answered peer request.
Reconsideration needs a confirmed successor to the method and identical local inputs.
Start with followup_state and decide_followup.
"""
import csv
import io
import json
import re
from decimal import Decimal
from fractions import Fraction

from opal.optimization.browser_queue import _allowed_file, _open_input
from opal.distributed.federation_access import can_read, edition_key
from opal.distributed.federation_registry_schema import identifier
from opal.distributed.federation_release_sources import pinned_enterprise_method
from opal.distributed.relay_protocol import canonical, digest, require
from opal.knowledge.scientific_premises import premise_state


def _rules(config):
    section = config.raw.get('enterprise_federation', {})
    rules = section.get('followup_rules', {}) if section.get('enabled') is True else {}
    require(isinstance(rules, dict) and len(rules) <= 64, 'invalid_followup_rules')
    return rules


def _rule(config, viewer, key):
    rule = _rules(config).get(key)
    require(viewer in config.users and isinstance(rule, dict) and rule.get('owner') == viewer,
            'followup_rule_unavailable')
    require(set(rule) == {'owner', 'dataset', 'columns', 'run', 'unit', 'threshold', 'comparison'}
            and rule['comparison'] == 'strictly_above'
            and all(isinstance(rule[k], str) and 0 < len(rule[k]) <= 256 for k in ('dataset', 'run', 'unit')),
            'invalid_followup_rule')
    columns = rule['columns']
    require(isinstance(columns, dict) and set(columns) == {'run', 'reading', 'unit'}
            and all(isinstance(value, str) and value for value in columns.values())
            and len(set(columns.values())) == 3, 'invalid_followup_columns')
    return rule


def _quantity(value):
    text = str(value)
    require(len(text) <= 40 and re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', text),
            'invalid_local_quantity')
    return Fraction(Decimal(text))


def _local_measurement(ctx, viewer, rule, parameters):
    name, _ = _allowed_file(ctx.store.current_browser_config(), viewer, rule['dataset'])
    with _open_input(ctx.data_dir, name) as stream:
        raw = stream.read(1024 * 1024 + 1)
    require(len(raw) <= 1024 * 1024, 'local_reading_limit')
    n = parameters.get('readings_per_run')
    require(set(parameters) == {'statistic', 'readings_per_run', 'subtract_blank_units', 'unit'}
            and parameters['statistic'] == 'arithmetic_mean' and type(n) is int and 1 <= n <= 256
            and type(parameters['subtract_blank_units']) is int and parameters['unit'] == rule['unit'],
            'unsupported_released_method')
    columns = rule['columns']
    rows = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), strict=True)
    require(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames)
            and set(columns.values()) <= set(rows.fieldnames), 'local_columns_unavailable')
    readings = []
    for row in rows:
        if row[columns['run']] == rule['run']:
            require(None not in row and row[columns['unit']] == rule['unit'] and len(readings) < n,
                    'unexpected_run_readings')
            readings.append(_quantity(row[columns['reading']]))
    require(len(readings) == n, 'missing_run_readings')
    value = sum(readings) / n - parameters['subtract_blank_units']
    threshold = _quantity(rule['threshold'])
    return dict(value=str(value), unit=rule['unit'], selected=value > threshold, readings=list(map(str, readings)),
                threshold=str(threshold), comparison=rule['comparison'], dataset_sha256=digest(raw),
                dataset=rule['dataset'], path=str(name), run=rule['run'])


def _current(store, key, viewer):
    row = store.get_visible_entry(key, viewer)
    require(row and not row.stale and not row.metadata.get('pending_review') and not row.metadata.get('revoked')
            and not row.metadata.get('basis_changed') and not premise_state(store).is_affected(key, viewer),
            'scientific_basis_unavailable')
    return row


def _answered_inputs(ctx, viewer, method, claim_id, answer_id):
    from opal.distributed.federation_dispatch import task_ready
    from opal.distributed.federation_origin import visible_origins
    from opal.distributed.federation_requester import _outbox_row

    claim = _current(ctx.store, claim_id, viewer)
    require(claim.entry_type == 'finding' and claim.source_user == 'remote_import'
            and claim.metadata['remote']['review'] == 'approved' and task_ready(ctx, claim, viewer=viewer),
            'claim_unavailable')
    require(any(row['mirror'] == method.entry_id for row in visible_origins(ctx, viewer, claim_id)),
            'unrelated_method')
    answer = _current(ctx.store, answer_id, viewer)
    require(answer.source_user == viewer and answer.share_scope == 'private'
            and answer.metadata.get('federation_private_reply')
            and answer.metadata.get('method_edition') == method.metadata['federation_edition'],
            'wrong_private_answer')
    request = _outbox_row(ctx, viewer, answer.metadata['peer_request'])
    require((request['status'], request['trigger_id'], request['mirror'], request['answer_id']) ==
            ('answered', claim_id, method.entry_id, answer_id), 'unrelated_private_answer')
    received = dict(text=answer.content, author=answer.metadata['author'], method=answer.metadata['method_edition'],
                    limitation=answer.metadata['limitation'])
    require(digest(canonical(received)) == request['answer_hash'], 'changed_private_answer')
    return [claim_id, method.entry_id, answer_id]


def _prior(ctx, viewer, prior_id, rule_id, rule_hash, edition, page, measure):
    prior = ctx.store.get_visible_entry(prior_id, viewer)
    require(prior and prior.source_user == viewer and prior.metadata.get('followup_rule') == rule_id
            and prior.metadata.get('rule_sha256') == rule_hash
            and prior.metadata.get('publication_output') == 'decision'
            and prior.metadata.get('measurement', {}).get('dataset_sha256') == measure['dataset_sha256'],
            'wrong_prior_decision')
    earlier = prior.metadata['method_edition']
    links = page['links']
    require(len(links) == 1 and links[0]['relation'] == 'refines' and edition[:3] == earlier[:3]
            and [links[0]['target']['page'], links[0]['target']['version']] == earlier[3:]
            and premise_state(ctx.store).is_affected(prior_id, viewer), 'unrelated_method_correction')


def _publish(ctx, viewer, rule_id, rule_hash, measure, inputs, edition, prior):
    operation = 'federation-followup:' + digest(canonical([viewer, rule_id, rule_hash, edition]))
    common = dict(followup_rule=rule_id, rule_sha256=rule_hash, method_edition=edition, local_owner=viewer)
    value = f"{measure['value']} {measure['unit']}"
    result = dict(output_id='measurement', entry_type='observation', content=f"The local value for {measure['run']} is {value}.",
                  derived_from=inputs, metadata=dict(common, measurement=measure))
    store = ctx.store
    measured, = store.publish(operation, [result], source_user=viewer, share_scope='private')
    action = 'Select for follow-up' if measure['selected'] else 'Exclude from follow-up'
    description = (f"{action} {measure['run']}. The local value is {value}. "
                   f"The rule requires strictly above {measure['threshold']} {measure['unit']}.")
    decision = dict(output_id='decision', entry_type='decision', content=description, derived_from=[measured],
                    metadata=dict(common, measurement=measure, reconsiders=prior, decision_state='active',
                                  federation_input_ids=[prior] if prior else []))
    key, = store.publish(operation, [decision], source_user=viewer, share_scope='private')
    return dict(decision_id=key, measurement_id=measured, **measure)


def decide_followup(ctx, viewer, rule_id, method_id, *, claim_id=None, answer_id=None, prior_decision=None):
    """Compute and commit the owner's decision using an answered request or its exact corrected method."""
    require(identifier(rule_id) and identifier(method_id), 'invalid_followup_selection')
    with ctx.store.locked():
        rule = _rule(ctx.store.current_browser_config(), viewer, rule_id)
        method = _current(ctx.store, method_id, viewer)
        require(method.source_user == 'remote_import' and method.metadata.get('remote', {}).get('review') == 'approved',
                'unreviewed_method')
        _, _, raw = pinned_enterprise_method(ctx, method, viewer=viewer)
        page = json.loads(raw)
        edition = method.metadata['federation_edition']
        try:
            measure = _local_measurement(ctx, viewer, rule, page['method']['parameters'])
        except (csv.Error, UnicodeError) as error:
            raise ValueError('invalid_local_readings') from error
        rule_hash = digest(canonical(rule))
        if prior_decision is not None:
            require(identifier(prior_decision) and claim_id is None and answer_id is None, 'invalid_followup_selection')
            _prior(ctx, viewer, prior_decision, rule_id, rule_hash, edition, page, measure)
            inputs = [method_id]
        else:
            require(identifier(claim_id) and identifier(answer_id), 'initial_followup_requires_claim_and_answer')
            inputs = _answered_inputs(ctx, viewer, method, claim_id, answer_id)
        return _publish(ctx, viewer, rule_id, rule_hash, measure, inputs, edition, prior_decision)


def _visible_successor(ctx, viewer, previous):
    from opal.distributed.federation_subscriptions import journal
    with journal(ctx, previous[0]) as (_, db):
        matches = db.execute("""
            SELECT e.mirror,e.edition,e.body,n.feed,n.header FROM receipts n
              JOIN receipts p ON n.feed=p.feed AND p.kind='page' AND
                json_extract(n.header,'$.replacement.site')=json_extract(p.header,'$.site') AND
                json_extract(n.header,'$.replacement.workspace')=json_extract(p.header,'$.workspace') AND
                json_extract(n.header,'$.replacement.page')=json_extract(p.header,'$.page') AND
                json_extract(n.header,'$.replacement.version')=json_extract(p.header,'$.version')
              JOIN editions e ON e.edition=p.edition
              JOIN feeds f ON f.feed=p.feed AND f.present AND f.current AND f.fault IS NULL
            WHERE n.edition=? AND n.kind='superseded' LIMIT 65
        """, (edition_key(previous),)).fetchall()
    if len(matches) > 64:
        return None
    selected = set()
    for row in matches:
        if not can_read(ctx.root, row['edition'], viewer, feed=row['feed']):
            continue
        page, notice = json.loads(row['body']), json.loads(row['header'])
        old = {k:notice[k] for k in ('site','workspace','page','version')}
        entry = ctx.store.get_visible_entry(row['mirror'], viewer)
        if (entry and not entry.stale and not premise_state(ctx.store).is_affected(entry.entry_id, viewer)
                and entry.metadata.get('remote', {}).get('review') == 'approved'
                and page['method'] and page['links'] == [dict(relation='refines', target=old)]):
            selected.add(entry.entry_id)
    return next(iter(selected)) if len(selected) == 1 else None


def followup_state(ctx, viewer):
    """List only this owner's visible decisions and the exact changed premises that require reconsideration."""
    config = ctx.store.current_browser_config()
    require(viewer in config.users, 'followup_rule_unavailable')
    rules = [key for key, row in _rules(config).items() if isinstance(row, dict) and row.get('owner') == viewer]
    decisions = []
    with ctx.store.locked():
        state = premise_state(ctx.store)
        for row in ctx.store.read_entries(user=viewer, entry_type='decision', viewer=viewer):
            md = row.metadata
            if md.get('followup_rule') not in rules or not md.get('publication_operation', '').startswith('federation-followup:'):
                continue
            decisions.append(dict(id=row.entry_id, rule=md['followup_rule'], owner=viewer, method=md['method_edition'],
                                  measurement_id=row.derived_from[0], **md['measurement'], reconsiders=md['reconsiders'],
                                  **state.qualification(row.entry_id, viewer)))
    reconsidered = {row['reconsiders'] for row in decisions}
    for row in decisions:
        row['needs_decision'] = bool(row.get('basis_changed') and row['id'] not in reconsidered)
        if row['needs_decision']:
            row['correction_id'] = _visible_successor(ctx, viewer, row['method'])
    return dict(rules=rules, decisions=decisions)
