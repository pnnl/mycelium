"""Admit a scoped peer question and release a separately approved private answer.

The peer transport verifies the requester and exact published edition. A local
SQLite journal binds one request to one caller and payload before work begins.
The source can answer from its released method or invoke one explicitly approved
model call. A lost provider outcome stays quarantined. Start with
handle_peer_request, work_next_question and answer_for_review.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from opal.distributed.federation_access import edition_key
from opal.distributed.federation_exchange_policy import current_approval, exchange_settings
from opal.distributed.federation_registry import private_directory
from opal.distributed.federation_registry_schema import identifier
from opal.distributed.relay_protocol import canonical, digest, require


MODEL = 'us.anthropic.claude-opus-5'
SYSTEM = ('Answer the given question using only the released method. Explain its calculation and '
          'applicability. Return JSON with exactly two strings, text and limitation.')
TERMINAL = {'answered', 'declined', 'expired', 'outcome_unknown'}
DENIAL = (OSError, LookupError, ValueError, PermissionError)
SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    caller TEXT, request_id TEXT, binding TEXT NOT NULL, principal TEXT NOT NULL,
    question TEXT NOT NULL, deadline INTEGER NOT NULL, admitted INTEGER NOT NULL,
    status TEXT NOT NULL, claimed INTEGER, basis TEXT, draft TEXT, disclosed INTEGER NOT NULL DEFAULT 0,
    delivered_at INTEGER,
    PRIMARY KEY(caller,request_id)
);
CREATE INDEX IF NOT EXISTS peer_queue ON questions(status,admitted);
"""


@contextmanager
def database(ctx):
    root = private_directory(Path(ctx.root) / 'peer-exchange')
    db = sqlite3.connect(root / 'requests.sqlite', timeout=3)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        with db:
            db.execute('BEGIN IMMEDIATE')
            if 'delivered_at' not in {r[1] for r in db.execute('PRAGMA table_info(questions)')}:
                db.execute('ALTER TABLE questions ADD COLUMN delivered_at INTEGER')
                db.execute('UPDATE questions SET delivered_at=? WHERE disclosed>0', (int(time.time()),))
        yield db
        db.commit()
    finally:
        db.close()


def principal_key(principal):
    fields = ('organization_id', 'workspace_id', 'service_identity', 'subject_id')
    require(all(identifier(principal.get(k)) for k in ('registry_id', 'projection_id', 'feed_id', *fields)),
            'invalid_peer_principal')
    require(principal['projection_id'] != 'public' and principal['edition'][0] == principal['registry_id'],
            'invalid_peer_principal')
    edition_key(principal['edition'])
    return digest(canonical([principal['registry_id'], *(principal[k] for k in fields)]))


def validate_peer_reply(reply, request_id, edition):
    """Accept only the disposition and strictly bounded scientific answer for the selected edition."""
    status = reply.get('status') if isinstance(reply, dict) else None
    require(status in TERMINAL | {'pending', 'conflict', 'retry'} and reply.get('request_id') == request_id,
            'invalid_peer_reply')
    keys = {'request_id','status'}
    if status == 'answered':
        keys.add('answer')
        if 'edition_status' in reply:
            require(reply['edition_status'] in ('current','historical'), 'invalid_method_status')
            keys.add('edition_status')
        answer = reply.get('answer')
        require(isinstance(answer, dict) and set(answer) == {'text','author','method','limitation'}
                and identifier(answer['author']) and answer['method'] == edition
                and all(isinstance(answer[k], str) and answer[k].strip() and len(answer[k]) <= n
                        for k, n in [('text',2048), ('limitation',512)]), 'invalid_peer_answer')
    require(set(reply) == keys, 'invalid_peer_reply')
    return reply


def compute_inputs(ctx, principal, request, page):
    """Describe every input and destination for a local method answer or one isolated provider request."""
    _, settings = exchange_settings(ctx)
    mode = settings.get('answer_mode', 'method')
    author = settings.get('answer_author')
    require(mode in ('method','model') and identifier(author), 'unavailable_answer_method')
    method = page.get('method')
    require(isinstance(method, dict) and isinstance(method.get('procedure'), list) and method['procedure'],
            'unavailable_answer_method')
    inputs = dict(question=request['question'], method=method, text=page['text'], condition=page['condition'],
                  limitations=page['limitations'])
    require(len(canonical(inputs)) <= 16384, 'answer_input_limit')
    content = dict(mode=mode, author=author, edition=principal['edition'], inputs=inputs,
                   request_id=request['request_id'], deadline=request['deadline'])
    if mode == 'model':
        content.update(provider='bedrock', model=MODEL, system=SYSTEM, region='us-east-1', max_output_tokens=800,
                       credential_owner=ctx.workspace_id, endpoint='https://bedrock-runtime.us-east-1.amazonaws.com')
    return content


def _published_page(ctx, principal):
    from opal.distributed.federation_peer import revalidate_request
    return revalidate_request(ctx, principal)


def _approved_computation(ctx, principal, request):
    source = _published_page(ctx, principal)
    inputs = compute_inputs(ctx, principal, request, source)
    current_approval(ctx, 'compute', principal, inputs)
    return inputs


def _generate(inputs):
    evidence = inputs['inputs']
    if inputs['mode'] == 'model':
        import os
        import httpx
        from anthropic import AnthropicBedrock
        from opal import core_utils, llm_credentials
        from opal.distributed.federation_registry import private_json
        owner = inputs['credential_owner']
        require(identifier(owner), 'unknown_credential_owner')
        folder = Path(os.environ['CREDENTIALS_DIRECTORY'])
        credential = private_json(folder / ('peer-bedrock-' + owner + '.json'))
        require(credential.get('workspace') == owner and isinstance(credential.get('token'), str)
                and bool(credential['token'].strip()), 'wrong_credential_owner')
        name = 'peer-bedrock-' + owner
        selected = llm_credentials.WorkspaceLLM(owner, 'bedrock', name, inputs['region'], credential['token'])
        scope = llm_credentials.LLMScope(owner, selected)
        with llm_credentials.bind(scope), core_utils.llm_usage_context(workspace_id=owner, credential=name), \
                httpx.Client(trust_env=False, follow_redirects=False, timeout=90) as transport:
            client = AnthropicBedrock(api_key=credential['token'], aws_region=inputs['region'],
                base_url=inputs['endpoint'], max_retries=0, http_client=transport)
            result = core_utils.llm_call(canonical(evidence).decode(), SYSTEM, parse_json=True,
                max_output_tokens=inputs['max_output_tokens'], model=inputs['model'], client=client, log_prompt=False)
        require(isinstance(result, dict) and set(result) == {'text','limitation'}, 'invalid_peer_answer')
    else:
        result = dict(text=' '.join(evidence['method']['procedure']),
                      limitation=evidence['limitations'] or ' '.join(evidence['method']['limits']))
    return dict(result, author=inputs['author'], method=inputs['edition'])


def _bounded_limit(settings, key, default, ceiling):
    value = settings.get(key, default)
    require(type(value) is int and 1 <= value <= ceiling, 'invalid_peer_budget')
    return value


def _decline_content(row):
    return dict(request_id=row['request_id'], binding=row['binding'], question=row['question'])


def _declined(ctx, row, principal):
    try:
        current_approval(ctx, 'decline', principal, _decline_content(row))
    except DENIAL:
        return False
    return True


def _admit(db, ctx, caller, principal, payload, now):
    _, settings = exchange_settings(ctx)
    recent = db.execute("SELECT count(*) FROM questions WHERE caller=? AND admitted>?", (caller, now-86400)).fetchone()[0]
    queued = db.execute("SELECT count(*) FROM questions WHERE status IN ('pending','executing','review')").fetchone()[0]
    if recent >= _bounded_limit(settings, 'requests_per_caller_day', 8, 128) or queued >= 128:
        return False
    question, deadline = payload['question'], payload['deadline']
    _published_page(ctx, principal)
    binding = digest(canonical([principal, payload]))
    db.execute("""INSERT INTO questions(caller,request_id,binding,principal,question,deadline,admitted,status)
                  VALUES(?,?,?,?,?,?,?,'pending')""", (caller,payload['request_id'],binding,canonical(principal).decode(),
                    question,deadline,now))
    return True


def work_next_question(ctx, *, caller=None, request_id=None, immediate_only=False):
    """Claim and perform one approved calculation; ambiguous completion cannot trigger a second call."""
    now = int(time.time())
    with database(ctx) as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("UPDATE questions SET status='outcome_unknown' WHERE status='executing' AND claimed<=?", (now-300,))
        db.execute("UPDATE questions SET status='expired' WHERE status IN ('pending','review') AND deadline<=?", (now,))
        row = db.execute("""SELECT * FROM questions WHERE status='pending' AND (? IS NULL OR caller=?)
                            AND (? IS NULL OR request_id=?) ORDER BY COALESCE(claimed,0),admitted,request_id LIMIT 1""",
                         (caller,caller,request_id,request_id)).fetchone()
        if not row:
            return False
        key = (row['caller'], row['request_id'])
        principal = json.loads(row['principal'])
        if _declined(ctx, row, principal):
            db.execute("UPDATE questions SET status='declined' WHERE caller=? AND request_id=?", key)
            return False
        try:
            inputs = _approved_computation(ctx, principal, row)
        except FileNotFoundError:
            db.execute('UPDATE questions SET claimed=? WHERE caller=? AND request_id=?', (time.time(),*key))
            return False
        except (OSError, LookupError, ValueError, RuntimeError) as error:
            from opal.distributed.federation_origin import temporary_peer_failure
            if temporary_peer_failure(error):
                db.execute('UPDATE questions SET claimed=? WHERE caller=? AND request_id=?', (time.time(),*key))
                return False
            db.execute("UPDATE questions SET status='declined' WHERE caller=? AND request_id=?", key)
            return False
        if immediate_only and inputs['mode'] != 'method':
            return False
        db.execute("UPDATE questions SET status='executing',claimed=?,basis=? WHERE caller=? AND request_id=?",
                   (now,digest(canonical(inputs)),*key))
    try:
        draft = _generate(inputs)
        validate_peer_reply(dict(status='answered',request_id=key[1],answer=draft), key[1], principal['edition'])
    except Exception:
        with database(ctx) as db:
            db.execute("UPDATE questions SET status='outcome_unknown' WHERE caller=? AND request_id=? AND status='executing'", key)
        return False
    with database(ctx) as db:
        db.execute("UPDATE questions SET status='review',draft=? WHERE caller=? AND request_id=? AND status='executing'",
                   (canonical(draft).decode(),*key))
    return True


def drain_questions(ctx):
    """Run one authorized pending request on an enabled workspace's ordinary background tick."""
    root = getattr(ctx, 'root', None)
    if not root or not (Path(root) / 'peer-exchange' / 'requests.sqlite').is_file():
        return False
    try:
        exchange_settings(ctx)
        return work_next_question(ctx)
    except DENIAL:
        return False


def _answer_decision(row):
    return dict(request_id=row['request_id'], basis=row['basis'], question=row['question'], answer=json.loads(row['draft']))


def computation_for_review(ctx, caller, request_id, *, decline=False):
    """Read the authenticated request as received and bind a proposed computation to its exact evidence."""
    with database(ctx) as db:
        row = db.execute('SELECT * FROM questions WHERE caller=? AND request_id=?', (caller,request_id)).fetchone()
    require(row and row['status'] == 'pending' and row['deadline'] > time.time(), 'no_pending_question')
    principal = json.loads(row['principal'])
    page = _published_page(ctx, principal)
    if decline:
        return dict(subject=principal, content=_decline_content(row))
    return dict(subject=principal, content=compute_inputs(ctx, principal, row, page))


def answer_for_review(ctx, caller, request_id):
    """Return the exact locally retained draft and its inputs for the accountable source reviewer."""
    with database(ctx) as db:
        row = db.execute('SELECT * FROM questions WHERE caller=? AND request_id=?', (caller,request_id)).fetchone()
        require(row and row['draft'] and row['status'] in ('review','answered'), 'no_reviewable_answer')
        principal = json.loads(row['principal'])
        inputs = _approved_computation(ctx, principal, row)
        require(digest(canonical(inputs)) == row['basis'], 'changed_answer_basis')
        return dict(subject=principal, content=_answer_decision(row), inputs=inputs)


def _deliver(ctx, db, row, principal, now):
    key = (row['caller'], row['request_id'])
    reply = dict(request_id=key[1], status='pending')
    if row['status'] in ('declined','expired','outcome_unknown'):
        return dict(reply, status=row['status'])
    if _declined(ctx,row,principal):
        db.execute("UPDATE questions SET status='declined' WHERE caller=? AND request_id=?", key)
        return dict(reply,status='declined')
    if row['deadline'] <= now and row['status'] != 'answered':
        state = 'outcome_unknown' if row['status'] == 'executing' else 'expired'
        db.execute("UPDATE questions SET status=? WHERE caller=? AND request_id=?", (state,*key))
        return dict(reply,status=state)
    if row['status'] not in ('review','answered'):
        return reply
    inputs = _approved_computation(ctx, principal, row)
    require(row['basis'] == digest(canonical(inputs)), 'changed_answer_basis')
    decision = _answer_decision(row)
    try:
        clearance = current_approval(ctx, 'answer', principal, decision)
    except FileNotFoundError:
        return dict(reply, status='declined') if row['status'] == 'answered' else reply
    answer = decision['answer']
    require(clearance['reviewer'] == answer['author'], 'wrong_answer_reviewer')
    reply = validate_peer_reply(dict(reply,status='answered',answer=answer), key[1], principal['edition'])
    if not row['disclosed']:
        _, settings = exchange_settings(ctx)
        used = db.execute('SELECT COALESCE(SUM(disclosed),0) FROM questions WHERE caller=? AND delivered_at>?',
                          (key[0], now-86400)).fetchone()[0]
        size = len(canonical(answer))
        if used + size > _bounded_limit(settings, 'answer_bytes_per_caller_day', 8192, 131072):
            db.execute("UPDATE questions SET status='declined' WHERE caller=? AND request_id=?", key)
            return dict(request_id=key[1],status='declined')
        db.execute("UPDATE questions SET status='answered',disclosed=?,delivered_at=? WHERE caller=? AND request_id=?", (size,now,*key))
    return reply


def handle_peer_request(ctx, principal, operation, payload):
    """Accept an authenticated single-hop submission or poll belonging to this exact caller and edition."""
    caller = principal_key(principal)
    require(operation in ('ask_about_record','get_question_status') and isinstance(payload, dict), 'invalid_peer_request')
    ask = operation == 'ask_about_record'
    require(set(payload) == ({'request_id','question','deadline'} if ask else {'request_id'})
            and identifier(payload.get('request_id')), 'invalid_peer_request')
    key = (caller,payload['request_id'])
    now = int(time.time())
    declined = dict(request_id=key[1], status='declined')
    admitted = False
    if ask:
        require(isinstance(payload['question'],str) and 0 < len(payload['question'].strip()) <= 2048
                and type(payload['deadline']) is int and payload['deadline'] <= now + 86400, 'invalid_peer_request')
    try:
        exchange_settings(ctx)
        with database(ctx) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM questions WHERE caller=? AND request_id=?', key).fetchone()
            if row and row['principal'] != canonical(principal).decode():
                return declined
            if ask and row and row['binding'] != digest(canonical([principal,payload])):
                return dict(request_id=key[1], status='conflict')
            if not row:
                if not ask:
                    return declined
                if payload['deadline'] <= now:
                    return dict(request_id=key[1],status='expired')
                if not _admit(db,ctx,caller,principal,payload,now):
                    return declined
        admitted = True
        if ask:
            work_next_question(ctx, caller=caller, request_id=key[1], immediate_only=True)
        with database(ctx) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM questions WHERE caller=? AND request_id=?', key).fetchone()
            return _deliver(ctx, db, row, principal, int(time.time()))
    except (OSError, LookupError, ValueError, RuntimeError) as error:
        from opal.distributed.federation_origin import temporary_peer_failure
        if temporary_peer_failure(error) and not isinstance(error, FileNotFoundError):
            return dict(request_id=key[1], status='pending' if admitted else 'retry')
        return declined
