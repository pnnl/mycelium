"""Exercise authenticated task admission, queue dispatch, and durable restricted result resolution.

The worker runs its production wire client against a controlled local socket peer.
The peer performs deterministic arithmetic and supplies a content-bound response.
Linux service isolation and real trial syscall observation have separate host controls.
"""

import ast
import base64
import json
import socket
import threading
from types import SimpleNamespace

import pytest
from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
from opal.knowledge.browser_basis import canonical
from opal.optimization.browser_queue import execute_browser_task
from opal.distributed.imported_trial_queue import admit_imported_task, resolve_imported_task_receipt
from opal.distributed.linux_execution import BoundaryUnavailable, sha256
from opal.distributed.transport_ipc import read_frame, write_frame
from tests.components.optimization.browser_queue import test_browser_queue as browser

pytestmark = pytest.mark.gate

LOAD = (
    "import csv, pathlib\nwith open('/inputs/approved.csv') as f:\n"
    "    vals=[int(row['signal']) for row in csv.DictReader(f)]\n"
)
SAVE = "pathlib.Path('/work/result').write_text(str(sum(vals)/len(vals)))"


@pytest.fixture(name='workspace')
def _workspace(tmp_path):
    return browser.workspace.__wrapped__(tmp_path)


@pytest.fixture(name='request_body')
def _request_body(workspace):
    return browser.request_body.__wrapped__(workspace)


@pytest.mark.parametrize('with_default', [False, True])
def test_browser_authorization_reaches_investigator(workspace, request_body, with_default, monkeypatch):
    """Both historical and fully serialized browser scopes pass real worker authorization up to model dispatch."""
    _, ack = browser._enqueue(workspace, request_body)
    entry = workspace.store.get_entry(ack['task_id'])
    if with_default:
        content = json.loads(entry.content)
        content['scope']['imported_trial'] = False
        entry_id = workspace.store.write_entry(
            'background_task',
            json.dumps(content),
            entry.source_user,
            metadata=entry.metadata,
            share_scope=entry.share_scope,
        )
        entry = workspace.store.get_entry(entry_id)

    class Authorized(BaseException):
        pass

    def before_model(*unused):
        raise Authorized()

    monkeypatch.setattr('opal.optimization.browser_investigation.BrowserInvestigation.run', before_model)
    with pytest.raises(Authorized):
        execute_browser_task(
            workspace,
            entry,
            workspace.project_config,
            lambda _: BackgroundInvestigator({}, [], workspace.store),
        )


def _admit(ctx, notebook=False):
    mirror = ctx.store.write_entry(
        'finding',
        'Use the arithmetic mean.',
        'remote_import',
        metadata={'remote': {'site': 'peer', 'version': 'v1'}},
    )
    scope = TaskScope(
        'Mean of approved counts?', 'ana', '', [mirror], 'light', 'inferred', imported_trial=True
    )
    kwargs = dict(
        operation_id='local-signal',
        scope=scope,
        mirror_id=mirror,
        mirror_sha256=sha256(canonical(ctx.store.get_entry(mirror).to_dict())),
        datasets=[
            dict(
                id='signal', name='approved.csv', sha256=sha256((ctx.data_dir / 'signal.csv').read_bytes())
            )
        ],
    )
    if notebook:
        cells = [
            {'cell_type': 'code', 'source': LOAD},
            {'cell_type': 'markdown', 'source': 'Save the mean of the approved counts'},
            {'cell_type': 'code', 'source': SAVE},
        ]
        kwargs['notebook'] = {'nbformat': 4, 'cells': cells}
    else:
        kwargs['code'] = LOAD + SAVE
    return admit_imported_task(ctx, **kwargs), kwargs


def _peer(server, received):
    with server:
        req = read_frame(server)
        received.append(req)
        inputs = [{k: v for k, v in item.items() if k != 'data'} for item in req['inputs']]
        data = base64.b64decode(req['inputs'][1]['data']).decode()
        values = [int(line.split(',')[1]) for line in data.splitlines()[1:]]
        answer = str(sum(values) / len(values)).encode()
        outputs = {
            n: dict(bytes=len(v), sha256=sha256(v), base64=base64.b64encode(v).decode())
            for n, v in [('result', answer), ('stdout', b''), ('stderr', b'')]
        }
        reply = dict(
            task_id=req['task_id'],
            invocation=req['invocation'],
            code_sha256=sha256(req['code'].encode()),
            inputs=inputs,
            outputs=outputs,
            capture_status='complete',
            reason='declared_inputs_confined',
            exit_code=0,
            opened_inputs=[i['identity'] for i in inputs],
            outbound=[],
            remote_input_unknown=False,
            observer_complete=True,
        )
        write_frame(server, reply)


def _connect(monkeypatch, client):
    from opal.distributed import linux_execution

    class Connected:
        def __enter__(self):
            return self

        def __exit__(self, *unused):
            client.close()

        def connect(self, address):
            assert address == linux_execution.TRIAL_SOCKET

        def __getattr__(self, key):
            return getattr(client, key)

    monkeypatch.setattr(linux_execution, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(
        linux_execution,
        'socket',
        SimpleNamespace(
            AF_UNIX=socket.AF_UNIX, SOCK_STREAM=socket.SOCK_STREAM, socket=lambda *args: Connected()
        ),
    )


@pytest.mark.parametrize('notebook', [False, True])
def test_worker_pins_one_verified_broker_result(workspace, monkeypatch, notebook):
    """A genuinely admitted task crosses the production worker and wire client once and its exact result survives replay.
    The peer never runs the program, so the test compares the Python it was sent with the admitted source, given either
    as one script or as two notebook code cells around a prose cell."""
    task_id, args = _admit(workspace, notebook)
    assert admit_imported_task(workspace, **args) == task_id
    server, client = socket.socketpair()
    records = []
    peer = threading.Thread(target=_peer, args=(server, records))
    peer.start()
    _connect(monkeypatch, client)
    worker = browser._worker(workspace, lambda _: BackgroundInvestigator({}, [], workspace.store))
    assert worker.tick() == 1 and worker.tick() == 0
    peer.join(3)
    receipt = resolve_imported_task_receipt(workspace, task_id)
    task = workspace.store.get_entry(task_id)
    assert len(records) == 1 and task.metadata['investigation_status'] == 'completed'
    assert ast.dump(ast.parse(records[0]['code'])) == ast.dump(ast.parse(LOAD + SAVE))
    assert receipt['outputs']['result']['sha256'] == sha256(b'2.0')
    assert [i['name'] for i in receipt['inputs']] == ['mirror.json', 'approved.csv']
    folder = workspace.root / 'confined-trials' / receipt['invocation']
    assert task.metadata['imported_execution']['receipt_sha256'] == sha256(
        (folder / 'receipt.json').read_bytes()
    )
    (folder / 'result').write_bytes(b'3.0')
    with pytest.raises(BoundaryUnavailable, match='unbound_trial_output'):
        resolve_imported_task_receipt(workspace, task_id)


def test_imported_flag_is_not_admission(workspace):
    """A regular store entry that copies honest task flags and grant metadata still has no local planner authorization."""
    task_id, _ = _admit(workspace)
    authorized = workspace.store.get_entry(task_id)
    forged = workspace.store.write_entry(
        'background_task', authorized.content, 'system', metadata=authorized.metadata, share_scope='private'
    )
    worker = browser._worker(workspace, lambda _: pytest.fail('Unadmitted task reached an investigator'))
    task = workspace.store.get_entry(forged)
    assert worker._claim(workspace.store, task, 'sample', 'investigation_status')
    assert worker._execute_investigation(workspace, task, 'sample') is False
    assert workspace.store.get_entry(forged).metadata['investigation_status'] == 'blocked'


def test_changed_local_input_blocks_before_broker(workspace):
    """Changing the configured input after admission leaves a pinned unknown receipt without creating an investigator."""
    task_id, _ = _admit(workspace)
    (workspace.data_dir / 'signal.csv').write_text('group,signal\na,25\n')
    worker = browser._worker(workspace, lambda _: pytest.fail('Changed source reached execution'))
    assert worker.tick() == 0
    receipt = resolve_imported_task_receipt(workspace, task_id)
    assert receipt['capture_status'] == 'unknown' and receipt['reason'] == 'current_grant_unconfirmed'


def test_unavailable_broker_blocks_real_queue(workspace, monkeypatch):
    """An admitted task with no usable Linux execution service keeps its unknown receipt and never invokes host Python."""
    from opal.distributed import linux_execution

    task_id, _ = _admit(workspace)
    monkeypatch.setattr(linux_execution, 'sys', SimpleNamespace(platform='darwin'))
    worker = browser._worker(workspace, lambda _: BackgroundInvestigator({}, [], workspace.store))
    assert worker.tick() == 0 and worker.tick() == 0
    receipt = resolve_imported_task_receipt(workspace, task_id)
    assert workspace.store.get_entry(task_id).metadata['investigation_status'] == 'blocked'
    assert receipt['capture_status'] == 'unknown' and 'outputs' not in receipt
