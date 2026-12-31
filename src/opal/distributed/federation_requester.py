"""Send a cleared scientific question and retain the answer for its authenticated requester.

A local member selects a triggering record and an exact source edition. The
reviewed question, inputs and destination must still match before each attempt.
The sender persists its request identity before attempting delivery, so a lost
reply or interrupted append can resume without issuing new scientific work.
"""
import json
import time
from pathlib import Path

from opal.distributed.federation_access import observe_reply
from opal.distributed.federation_exchange import database, validate_peer_reply
from opal.distributed.federation_exchange_policy import signed_approval
from opal.distributed.federation_origin import select_origin, temporary_peer_failure
from opal.distributed.federation_registry_schema import identifier
from opal.distributed.relay_protocol import canonical, digest, require


OUTBOX = """CREATE TABLE IF NOT EXISTS outbox (
    viewer TEXT, request_id TEXT, trigger_id TEXT, mirror TEXT, subject TEXT, question TEXT,
    deadline INTEGER, sent INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending',
    answer_hash TEXT, answer_id TEXT, clearance_content TEXT, PRIMARY KEY(viewer,request_id)
)"""


def _outbox(db):
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute(OUTBOX)
        if 'clearance_content' not in {row[1] for row in db.execute('PRAGMA table_info(outbox)')}:
            db.execute('ALTER TABLE outbox ADD COLUMN clearance_content TEXT')


def _subject(viewer, route):
    return dict(viewer=viewer, registry_id=route['edition'][0], projection_id=route['projection'],
                feed_id=route['feed'], service_identity=route['service_identity'], edition=route['edition'])


def _input_evidence(ctx, viewer, key):
    from opal.optimization.browser_queue import _allowed_file, _fingerprint, _open_input
    from opal.distributed.federation_access import opaque_authoring_history
    store = ctx.store
    entry = store.get_visible_entry(key, viewer)
    allowed, private = store._index.lineage_access(key, viewer)
    require(entry and allowed and not private and not entry.metadata.get('revoked')
            and not opaque_authoring_history(entry.source_user, entry.metadata), 'question_input_restricted')
    metadata = entry.metadata
    grants = list(metadata.get('browser_files', []))
    require(not metadata.get('browser_input_ids') or grants, 'question_file_basis_missing')
    if metadata.get('trial_file_grants'):
        from opal.distributed.trial_finding import trial_material
        material = trial_material(ctx, metadata['task_id'])
        captured = metadata['trial_file_grants']
        require(len(captured) == 1 and captured[0]['id'] == material.data.identity, 'question_file_basis_missing')
        grants.append(dict(captured[0],sha256=digest(material.data.data)))
    if metadata.get('measurement'):
        m = metadata['measurement']
        grants.append(dict(id=m['dataset'], path=m['path'], sha256=m['dataset_sha256']))
    evidence = []
    for grant in grants:
        path, scope = _allowed_file(store.current_browser_config(), viewer, grant['id'])
        require(scope == 'workspace' and path == Path(grant['path']), 'question_input_restricted')
        with _open_input(ctx.data_dir, path) as stream:
            require(_fingerprint(stream) == grant['sha256'], 'question_file_changed')
        evidence.append([key, grant['id'], str(path), grant['sha256']])
    return entry, evidence


def question_for_review(ctx, viewer, trigger, mirror, question, request_id, deadline, *, approved_route=None):
    """Materialize the isolated member form's exact text, destination and full store input ancestry."""
    require(identifier(request_id) and type(deadline) is int and identifier(viewer)
            and isinstance(question,str) and 0 < len(question.strip()) <= 2048,
            'invalid_peer_question')
    route = select_origin(ctx, viewer, trigger, mirror, approved_route=approved_route)
    store = ctx.store
    with store.locked():
        store._index.ensure()
        records = store._index.connection.execute("""
            WITH RECURSIVE input(id) AS (
                SELECT ? UNION SELECT ? UNION SELECT r.parent FROM refs r JOIN input i ON i.id=r.child
                UNION SELECT x.parent FROM browser_exposures x JOIN input i ON i.id=x.child LIMIT 257
            ) SELECT id FROM input ORDER BY id
        """, (trigger,mirror)).fetchall()
        require(len(records) <= 256, 'question_input_limit')
        versions, files = [], []
        for record in records:
            entry, grants = _input_evidence(ctx, viewer, record[0])
            require(not entry.metadata.get('pending_review'), 'question_input_restricted')
            versions.append([entry.entry_id, digest(canonical(entry.to_dict()))])
            files.extend(grants)
    content = dict(question=question, request_id=request_id, deadline=deadline, trigger=trigger, mirror=mirror, inputs=versions)
    if files:
        content['files'] = files
    return dict(subject=_subject(viewer,route),content=content,route=route)


def _outbox_row(ctx, viewer, request_id):
    with database(ctx) as db:
        _outbox(db)
        row = db.execute('SELECT * FROM outbox WHERE viewer=? AND request_id=?', (viewer,request_id)).fetchone()
    require(row is not None, 'question_unavailable')
    return row


def validate_outbound(ctx, viewer, route, operation, payload):
    """Authorize both the initial submission and polls using the durable request and current exact signed inputs."""
    row = _outbox_row(ctx,viewer,payload['request_id'])
    expected = dict(request_id=row['request_id'])
    if operation == 'ask_about_record':
        expected.update(question=row['question'],deadline=row['deadline'])
    else:
        require(operation == 'get_question_status','invalid_peer_request')
    require(payload == expected and route['path'][0] == row['trigger_id'] and route['mirror'] == row['mirror'],
            'changed_outgoing_question')
    subject = _subject(viewer,route)
    require(subject == json.loads(row['subject']), 'changed_outgoing_route')
    if operation == 'get_question_status' and row['clearance_content']:
        # A poll transmits only the original opaque request ID. Recheck each
        # retained input's current readership; its scientific lifecycle may
        # have changed since the exact question was approved and sent.
        content = json.loads(row['clearance_content'])
        with ctx.store.locked():
            files = []
            for key, _ in content['inputs']:
                _, grants = _input_evidence(ctx, viewer, key)
                files.extend(grants)
            require(files == content.get('files', []), 'question_file_changed')
    else:
        evidence = question_for_review(ctx,viewer,row['trigger_id'],row['mirror'],row['question'],row['request_id'],
                                       row['deadline'],approved_route=subject)
        require(evidence['subject'] == subject,'changed_outgoing_route')
        content = evidence['content']
    return signed_approval(ctx,'ask',subject,content)


def begin_question(ctx, viewer, trigger, mirror, question, request_id, deadline, *, preparation=None):
    """Admit the exact signed question before the first delivery or return the existing identical request."""
    require(identifier(request_id) and type(deadline) is int and time.time() < deadline <= time.time()+86400,
            'invalid_question_deadline')
    evidence = question_for_review(ctx,viewer,trigger,mirror,question,request_id,deadline)
    if preparation is not None:
        require(preparation == digest(canonical([evidence['subject'], evidence['content']])), 'changed_question_preparation')
    signed_approval(ctx,'ask',evidence['subject'],evidence['content'])
    fields = (viewer,request_id,trigger,mirror,canonical(evidence['subject']).decode(),question,deadline)
    with database(ctx) as db:
        _outbox(db)
        db.execute('BEGIN IMMEDIATE')
        db.execute("""INSERT OR IGNORE INTO outbox(viewer,request_id,trigger_id,mirror,subject,question,deadline,clearance_content)
                      VALUES(?,?,?,?,?,?,?,?)""", (*fields,canonical(evidence['content']).decode()))
        row = db.execute("""SELECT viewer,request_id,trigger_id,mirror,subject,question,deadline FROM outbox
                            WHERE viewer=? AND request_id=?""", fields[:2]).fetchone()
        require(tuple(row) == fields, 'question_identity_conflict')
    return refresh_question(ctx,viewer,request_id)


def refresh_question(ctx, viewer, request_id):
    """Reconcile the same remote request and recheck local authority before applying or displaying its answer."""
    from opal.distributed.federation_peer import send_request
    row = _outbox_row(ctx,viewer,request_id)
    subject = json.loads(row['subject'])
    operation = 'get_question_status' if row['sent'] else 'ask_about_record'
    payload = dict(request_id=request_id)
    if not row['sent']:
        payload.update(question=row['question'], deadline=row['deadline'])
    checked = time.time()
    try:
        route = select_origin(ctx,viewer,row['trigger_id'],row['mirror'],approved_route=subject)
        validate_outbound(ctx,viewer,route,operation,payload)
        if operation == 'ask_about_record':
            with database(ctx) as db:
                db.execute('UPDATE outbox SET sent=2 WHERE viewer=? AND request_id=? AND sent=0', (viewer,request_id))
        reply = send_request(ctx,viewer,route,operation,payload)
        if row['sent'] == 2 and reply['status'] == 'declined' and row['deadline'] > time.time():
            operation = 'ask_about_record'
            payload.update(question=row['question'],deadline=row['deadline'])
            validate_outbound(ctx,viewer,route,operation,payload)
            reply = send_request(ctx,viewer,route,operation,payload)
        validate_outbound(ctx,viewer,route,operation,payload)
    except Exception as error:
        if temporary_peer_failure(error):
            return dict(request_id=request_id, status='pending')
        raise
    validate_peer_reply(reply,request_id,subject['edition'])
    if reply['status'] == 'retry':
        return dict(request_id=request_id, status='pending')
    delivery = digest(canonical([viewer,request_id,subject]))
    public_status = dict(request_id=request_id,status=reply['status'])
    with ctx.store.locked(), database(ctx) as db:
        db.execute('BEGIN IMMEDIATE')
        prior = db.execute('SELECT * FROM outbox WHERE viewer=? AND request_id=?', (viewer,request_id)).fetchone()
        if reply['status'] == 'answered':
            answer = reply['answer']
            answer_hash = digest(canonical(answer))
            require(prior['answer_hash'] in (None,answer_hash), 'changed_private_answer')
            observe_reply(ctx.root,delivery,subject['edition'],subject['feed_id'],viewer,checked=checked)
            metadata = dict(author=answer['author'], limitation=answer['limitation'], method_edition=answer['method'],
                            peer_request=request_id, federation_private_reply=delivery)
            output = dict(output_id='answer',entry_type='finding',content=answer['text'],metadata=metadata,
                          share_scope='private',derived_from=list(dict.fromkeys([row['trigger_id'],row['mirror']])))
            key, = ctx.store.publish('peer-answer:'+delivery,[output],source_user=viewer,share_scope='private')
            if ctx.store.get_entry(key).metadata.get('edition_status') != reply['edition_status']:
                ctx.store.update_entry_metadata(key, 'edition_status', reply['edition_status'])
            db.execute('UPDATE outbox SET answer_hash=?,answer_id=? WHERE viewer=? AND request_id=?',
                       (answer_hash,key,viewer,request_id))
            require(ctx.store.get_visible_entry(key,viewer) is not None,'private_reply_unavailable')
            public_status['answer_id'] = key
            public_status['edition_status'] = reply['edition_status']
        elif prior['answer_id'] and reply['status'] in ('declined','expired','conflict','outcome_unknown'):
            observe_reply(ctx.root,delivery,subject['edition'],subject['feed_id'],viewer,checked=checked,closed=True)
        db.execute('UPDATE outbox SET status=?,sent=1 WHERE viewer=? AND request_id=?', (reply['status'],viewer,request_id))
    return public_status
