"""Apply explicit conversational rulings under current member and workspace authority.

Only a whole authenticated user turn can authorize a decision. The reviewer selects
an action and verbatim conditions from that turn, and sees exact bounded prior
decisions for follow-up work. A protected prepared journal drives the same versioned
command as the browser. Start with prepare_context and apply_prepared_decision.
"""
import json
import re
from types import SimpleNamespace

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.browser_basis import canonical, sha256
from opal.optimization.browser_command_validation import digest
from opal.optimization.browser_record_reader import record_token

INSTRUCTIONS = """An authenticated member may state a binding decision directly in an ordinary message.
Return an additional array named decision_actions, containing at most one item. Use [] for a suggestion,
question, personal preference, quotation, report of another person's rule, delegated instruction or unclear target.
Only a whole direct ruling in one of the numbered authenticated user turns qualifies. Keep other intent categories
unchanged. Choose create for a new ruling, revise for an explicit amendment of a current ruling, or reverse when the
speaker expressly lifts or rescinds a current ruling. A revision or reversal must identify exactly one prior decision.
Return {"action":"create|revise|reverse","turn":integer,"target":null or exact prior id,"anchor":"","condition":"",
"exceptions":"","rationale":"","audience":[]}. All nonempty strings except action/target are verbatim excerpts.
For a changed target, anchor is its distinguishing phrase appearing both in the user's current ruling and in the prior
decision. Include each stated condition and exception in full, even the last clause. Use empty strings when absent.
Audience lists only exact member IDs explicitly named by this speaker, or [] for the workspace. Do not invent a
reason or extend the scope of the user's words. Do not propose other people's or speculative views as rulings."""

FIELDS = {'action', 'turn', 'target', 'anchor', 'condition', 'exceptions', 'rationale', 'audience'}
# Accept direct performatives conservatively. Quoted or conditional framing does not confer authority.
DIRECT = re.compile(r"^(?:(?:I|we) (?:hereby |now )?(?:have decided|decide|rule|am deciding|am reversing|reverse|"
                    r"rescind|withdraw|lift|revise|amend|authorize|direct|require)|"
                    r"(?:my|our) (?:decision|ruling) is|(?:effective immediately,? )?(?:please )?"
                    r"(?:pause|suspend|hold|stop|resume|reinstate|revoke|rescind|require|exclude|do not use|do not run))\b",
                    re.IGNORECASE)
INDIRECT = re.compile(r'\b(?:if I (?:decide|were)|might|maybe|hypothetically|suppose|would prefer|'
                      r'I prefer|for example|as an example|quot(?:e|ing|ed)|someone said)\b', re.I)
REVERSE = re.compile(r'\b(?:reverse|reversing|rescind|withdraw|lift|cancel|end|resume|reinstate|revoke)\b', re.I)
REVISE = re.compile(r'\b(?:revise|amend|change|replace|modify)\b', re.I)


def member_authority(config, viewer, workspace):
    """Resolve the member's configured role now; unconfigured workspaces have no conversational decision writer."""
    section = getattr(config, 'raw', {}).get('session_decisions')
    if not isinstance(section, dict) or section.get('enabled') is not True:
        return None
    roles = section.get('roles')
    if (not isinstance(roles, list) or not all(isinstance(item, str) and item.strip() for item in roles)
            or viewer in ('system', 'agent', 'remote_import') or viewer not in config.users):
        return None
    role = config.users[viewer].get('role')
    if not role or role not in roles:
        return None
    return dict(actor=viewer, workspace=workspace, role=role, policy=digest(section))


def prepare_context(store, config, viewer, workspace, journal):
    """Return authenticated turn indices and full relevant decision editions without truncating a condition."""
    from opal.distributed.session_release_basis import snapshot_receipt
    authority = member_authority(config, viewer, workspace)
    if not authority or not journal or not journal.pending:
        return None
    request = journal.pending
    turns = [int(index) for index, identity in request.get('authenticated_turns', {}).items() if identity == authority]
    if not turns:
        return None
    material = ' '.join(request['transcript'][idx]['content'] for idx in turns)
    terms = _terms(material)
    with store.locked():
        records = store._index.rows("type='decision' AND user=? AND active=1", (viewer,), 65, newest=True)
        candidates = []
        for row in records[:64]:
            entry = store.get_visible_entry(row['id'], viewer)
            if (not entry or entry.stale or entry.metadata.get('remote') or entry.metadata.get('revoked')
                    or entry.metadata.get('decision_state') != 'active'):
                continue
            md = entry.metadata
            item = dict(id=entry.entry_id, version=effective_version(entry), token=record_token(workspace, entry),
                        text=md.get('effective_text') or entry.content, condition=md.get('condition', ''),
                        exceptions=md.get('limitations', ''), audience=md.get('intended_people') or md.get('audience'),
                        rationale=md.get('rationale', ''), scope=entry.share_scope)
            overlap = terms & _terms(_target_text(item))
            if overlap:
                candidates.append((len(overlap), item, entry))
        candidates.sort(key=lambda hit: -hit[0])
        prior = []
        sources = {}
        used = 0
        for _, item, entry in candidates[:6]:
            size = len(canonical(item))
            if size + used <= 18000:
                prior.append(item)
                sources[entry.entry_id] = entry
                used += size
        block = dict(authenticated_turns=turns, prior_decisions=prior,
                     omitted=len(records) > 64 or len(prior) != len(candidates))
        receipt = snapshot_receipt(store, viewer, sources, canonical(block))
    return dict(authority=authority, block=block, receipt=receipt)


def _terms(text):
    return set(re.findall(r"[\w-]+", text.casefold())) - {
        'i', 'have', 'decided', 'the', 'to', 'of', 'for', 'a', 'is', 'this', 'and', 'my', 'our',
        'decision', 'ruling', 'rule', 'pause', 'suspend', 'reverse', 'lift', 'rescind', 'on', 'prior', 'hereby', 'until', 'we', 'will', 'now', 'in'}


def _target_text(item):
    return ' '.join([item['text'], item['condition'], item['exceptions']])


def decision_prompt(context):
    return '\n\n' + INSTRUCTIONS + '\n' + canonical(context['block']).decode()


def _selected_target(action, quote, proposal, block):
    target = proposal['target']
    if action == 'create':
        if target is not None or proposal['anchor'] or REVERSE.search(quote) or REVISE.search(quote):
            return None, False
        return None, True
    trigger = REVERSE if action == 'reverse' else REVISE
    anchor = proposal['anchor']
    if (not trigger.search(quote) or block['omitted'] or not isinstance(anchor, str)
            or not _terms(anchor) or anchor.casefold() not in quote.casefold()):
        return None, False
    matches = [item for item in block['prior_decisions'] if anchor.casefold() in _target_text(item).casefold()]
    if len(matches) != 1 or matches[0]['id'] != target:
        return None, False
    return matches[0], True


def _validated_proposal(proposals, context, request, config):
    if not isinstance(proposals, list) or len(proposals) != 1:
        return None
    proposal = proposals[0]
    if not isinstance(proposal, dict) or set(proposal) != FIELDS:
        return None
    block = context['block']
    idx = proposal['turn']
    if (type(idx) is not int or idx not in block['authenticated_turns']
            or request['authenticated_turns'].get(str(idx)) != context['authority']):
        return None
    turn = request['transcript'][idx]
    quote = turn['content'].strip()
    action = proposal['action']
    if (turn['role'] != 'user' or action not in ('create', 'revise', 'reverse') or not DIRECT.match(quote)
            or INDIRECT.search(quote) or any(mark in quote for mark in ('"', '“', '”', '`', '?', '\n>'))
            or len(quote) > 6000):
        return None
    for key in ('condition', 'exceptions', 'rationale'):
        excerpt = proposal[key]
        if not isinstance(excerpt, str) or excerpt not in quote:
            return None
    if action != 'reverse':
        for pattern, field in ((r'\b(?:except|unless)\b', 'exceptions'), (r'\b(?:until|provided that)\b', 'condition')):
            marker = re.search(pattern, quote, re.I)
            if marker:
                clause = re.split(r'[.;]|\b(?:except|unless|because)\b', quote[marker.end():], maxsplit=1, flags=re.I)[0]
                if not clause.strip(' ,') or clause.strip(' ,') not in proposal[field]:
                    return None
    people = proposal['audience']
    if (not isinstance(people, list) or len(people) > 16 or not all(isinstance(person, str) for person in people)
            or len(set(people)) != len(people)
            or any(person not in config.users or not re.search(r'(?<!\w)' + re.escape(person) + r'(?!\w)', quote, re.I)
                   for person in people)):
        return None
    if not people and re.search(r'\b(?:myself only|only for me|for me only|privately)\b', quote, re.I):
        return None
    target, valid = _selected_target(action, quote, proposal, block)
    if not valid:
        return None
    if target and (action == 'reverse' or not people):
        saved = target['audience']
        people = [saved] if isinstance(saved, str) else saved
    return quote, target, people or ['workspace']


def _capture_scope(journal):
    from opal.distributed.session_release_basis import review_state_for_operation
    state = review_state_for_operation(journal)
    if (not state or state.get('complete') is not True or state.get('provider_bound') is not True
            or any(state.get(flag) is not False for flag in ('private', 'unknown', 'overflow'))):
        return 'private'
    return 'workspace'


def apply_prepared_decision(store, config, viewer, workspace, journal):
    """Apply at most one authenticated proposal idempotently and bind its resulting edition to the review."""
    from opal.optimization.browser_commands import apply_session_decision
    from opal.distributed.statement_release import bind_review_statement
    prepared = journal.prepared
    context = prepared.get('decision_context') if prepared else None
    if not context:
        return None
    config = config.reload()
    if context['authority'] != member_authority(config, viewer, workspace):
        return None
    proposals = prepared['parsed'].get('decision_actions')
    validated = _validated_proposal(proposals, context, journal.pending, config)
    if not validated:
        return None
    quote, target, audience = validated
    proposal = proposals[0]
    action = proposal['action']
    operation = prepared['operation_id']
    if operation != journal.pending['operation_id']:
        return None
    ctx = SimpleNamespace(store=store, root=store.store_path.parent, project_config=config, workspace_id=workspace)
    with store.locked():
        scope = _capture_scope(journal)
        if target and target['scope'] == 'workspace' and scope == 'private':
            return None
        if target:
            scope = target['scope']
        request_id = 'session-ruling-' + digest([workspace, viewer, operation])
        commands = {'create': 'decision.create', 'revise': 'decision.revise', 'reverse': 'decision.resolve'}
        rationale = proposal['rationale'] or (target or {}).get('rationale') or 'No rationale recorded.'
        condition = proposal['condition'] or (target or {}).get('condition', '')
        limitations = proposal['exceptions'] or (target or {}).get('exceptions', '')
        payload = dict(action=commands[action], request_id=request_id, rationale=rationale)
        if action != 'reverse':
            payload.update(text=quote, condition=condition, scope=scope,
                           audience='workspace' if scope == 'workspace' else 'self')
        if target:
            payload.update(target_id=target['id'], record_token=target['token'])
        if target and not _save_prior_edition(ctx, target, operation):
            already = store.get_entry(target['id']).metadata.get('session_review_operation') == operation
            if not already:
                return None
        proof = dict(session_id=journal.path.stem, session_review_operation=operation, source_excerpt=quote,
                     intended_people=audience, limitations=limitations, ruling_actor=viewer,
                     ruling_role=context['authority']['role'])
        status, result = apply_session_decision(ctx, viewer, payload, proof)
        if status != 200:
            return None
        key = result['record_id']
        if store.get_entry(key).metadata.get('session_review_operation') != operation:
            return None
        bind_review_statement(journal, store, viewer, key, source_excerpt=quote)
        return key



def _save_prior_edition(ctx, target, operation):
    from opal.knowledge.browser_basis import atomic_write
    current = ctx.store.get_entry(target['id'])
    if effective_version(current) != target['version'] or record_token(ctx.workspace_id, current) != target['token']:
        return False
    path = ctx.root / 'statement-release'
    if path.resolve() != path.absolute():
        return False
    path.mkdir(exist_ok=True, mode=0o700)
    data = canonical(current.to_dict())
    name = sha256(canonical([current.entry_id, sha256(data), operation]))
    atomic_write(path / (name + '.prior.json'), data)
    return True


def evaluate_statement_destinations(store, config, viewer, record_id):
    """Recheck each configured local edition after the journal has durably completed the authoring review."""
    from opal.knowledge.browser_basis import atomic_write
    from opal.distributed.release_basis import configured_destinations, eligibility_for_statement
    ctx = SimpleNamespace(store=store, root=store.store_path.parent)
    with store.locked():
        for destination in configured_destinations(config.reload()):
            decision = eligibility_for_statement(ctx, viewer, record_id, destination)
            if decision.eligible:
                continue
            directory = ctx.root / 'release-decisions'
            if directory.resolve() != directory.absolute():
                continue
            directory.mkdir(mode=0o700, exist_ok=True)
            path = directory / (digest([record_id, destination]) + '.json')
            atomic_write(path, canonical(dict(record=record_id, destination=destination, eligible=False, reason=decision.reason)))
