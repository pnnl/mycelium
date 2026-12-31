"""Select a local methods lead for an approved peer calculation question in Signal.

A workspace owner classifies exact released questions under the strategy's action and applicability. The source owns the strategy, its expiry and feed audience.
Signal resolves the proposed role against the local roster, checks visibility and writes the
ordinary per-member inbox. It repeats the selection before showing a prepared item.
"""
from opal.distributed.federation_science import configured_direction
from opal.networking.inbox import InboxItem
from opal.distributed.relay_protocol import canonical, digest


METHOD_QUESTION = 'peer_method_question'


def _select(store, workspace, viewer):
    if not store._index.has_federation_editions():
        return []
    try:
        config = store.current_browser_config()
    except LookupError:
        return []
    users = config.users
    rules = config.raw.get('signal', {}).get('method_question_rules', [])
    if viewer not in users or not isinstance(rules, list) or len(rules) > 128:
        return []
    choices = {}
    for rule in rules:
        if not isinstance(rule, dict) or rule.get('owner') not in users or rule.get('action') != 'route_method_question':
            continue
        strategy = configured_direction(store, rule.get('strategy'), viewer)
        if (not strategy or strategy['type'] != 'communication_strategy' or strategy['action'] != rule['action']
                or strategy['applicability'] != rule.get('applicability')):
            continue
        question = configured_direction(store, rule.get('question'), viewer)
        if question and question['type'] == 'question' and question['edition'][:3] == strategy['edition'][:3]:
            choices.setdefault(question['id'], {})[strategy['id']] = question, strategy
    result = []
    for routes in choices.values():
        if len(routes) != 1:
            continue
        (question, strategy), = routes.values()
        roster = [user for user, profile in users.items() if profile.get('role') == strategy['recipient_role']]
        if roster != [viewer]:
            continue
        message = (f"{question['author']} at {question['edition'][1]} asks: {question['text']} "
                   f"Applies to: {strategy['applicability']}. {question['limitations']}")
        ids = (question['id'], strategy['id'])
        result.append(InboxItem.create(workspace_id=workspace, recipient_user_id=viewer,
                      thread_id='peer-question/' + question['id'], source_entry_id=question['id'],
                      material_version=question['edition'][4], message=message, reason=METHOD_QUESTION,
                      target_advanced=strategy['action'], evidence_entry_ids=ids, utility=1.0,
                      identity='peer-method-question/' + digest(canonical(ids))))
    return result


def prepare_signals(store, inbox, workspace, viewer):
    """Enqueue each eligible message once and return exactly those still authorized for this pull."""
    current = {}
    for item in _select(store, workspace, viewer):
        inbox.enqueue(item)
        current[item.delivery_id] = item
    return current
