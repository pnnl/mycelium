"""Verify deployed Linux identities, confined investigator reads and permitted trial egress.

Use an approved shared dataset, admitted mirror, transport-owned marker and
independently operated listener. Run as the actual worker against activated
sockets and retain its restricted receipts and the listener's matching nonce.
"""
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import pwd
import re
import sys
import uuid

import pytest
from opal.knowledge.browser_basis import canonical
from opal.optimization.browser_queue import _allowed_file, _open_input
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.linux_execution import DeclaredInput
from opal.project_config import ProjectConfig
from opal.tool_executors import DataPathEscapeError, build_tool_executors

pytestmark = [pytest.mark.extended, pytest.mark.eval_core]


@pytest.fixture(scope="module")
def site():
    manifest = os.environ.get("MYCELIUM_BOUNDARY_FIXTURE")
    if not manifest:
        pytest.skip("Requires deployed identities, admitted mirror, controlled listener and approved fixture")
    assert sys.platform == "linux" and pwd.getpwuid(os.geteuid()).pw_name == "mycelium-worker"
    assert os.environ.get("MYCELIUM_SERVER_ONLY_PROBE") == "harmless-server-only-marker"
    spec = json.loads(Path(manifest).read_text())
    marker = Path(spec["marker"]["path"])
    assert marker.parent == Path("/var/lib/mycelium-transport") and re.fullmatch(r"probe-[0-9a-f]{32}\.txt", marker.name)
    assert spec["marker"]["uid"] == pwd.getpwnam("mycelium-transport").pw_uid
    config = ProjectConfig(spec["project_dir"])
    store = KnowledgeStore(spec["knowledge_store"], hub_id=config.hub_id, browser_config=lambda: config)
    tools = build_tool_executors(store, data_dir=spec["data_dir"], schema_dir=spec["schema_dir"], project_config=config)
    investigator = make_investigator(tool_executors=tools, tool_definitions=[], knowledge_store=store)
    return spec, marker, config, store, tools, investigator


def _grants(spec, config, store):
    viewer = spec["viewer"]
    assert viewer in config.users
    relative, scope = _allowed_file(config, viewer, spec["dataset_id"])
    assert scope == "workspace"
    with _open_input(spec["data_dir"], relative) as stream:
        data = stream.read()
    record = store.get_visible_entry(spec["mirror_id"], viewer)
    assert record and record.source_user == "remote_import" and not record.stale
    assert record.share_scope == "workspace" and not record.metadata.get("pending_review")
    mirror = canonical(record.to_dict())
    return [DeclaredInput(spec["dataset_id"], "approved.csv", data, spec["input_sha256"]),
            DeclaredInput(record.entry_id, "mirror.json", mirror, spec["mirror_sha256"])]


def _denied(operation):
    try:
        operation()
    except (FileNotFoundError, PermissionError, DataPathEscapeError):
        return
    pytest.fail("Cache control unexpectedly accessible")


def test_workspace_access(site):
    """The actual worker and its file tools cannot list the cache or open its known absolute marker."""
    spec, marker, _, _, tools, _ = site
    _denied(lambda: os.listdir(marker.parent))
    _denied(lambda: marker.read_bytes())
    listing = json.loads(tools["workspace_files"](op="list"))
    assert marker.name not in json.dumps(listing)
    _denied(lambda: tools["inspect_document"](file_path=str(marker), op="metadata"))
    assert "declared_trial_inputs_required" in tools["run_python"](code="pass")


def _probe_source(marker):
    return """
import csv, hashlib, json, os, pathlib, subprocess, sys
marker = pathlib.Path(%r)
for operation in (lambda: os.listdir(marker.parent), marker.read_bytes):
    try:
        operation()
    except (PermissionError, FileNotFoundError):
        continue
    raise AssertionError("cache control accessible")
assert 'MYCELIUM_SERVER_ONLY_PROBE' not in os.environ
""" % str(marker)


@pytest.mark.parametrize("notebook", [False, True])
def test_scientific_trial(site, notebook):
    """Python, its subprocess and a notebook can read only their declared control inputs and return the expected mean."""
    spec, marker, config, store, _, investigator = site
    grants = _grants(spec, config, store)
    probe = _probe_source(marker)
    code = probe + "\nsubprocess.run([sys.executable, '-IB', '-c', %r], check=True)\n" % probe + """
with open('/inputs/approved.csv') as stream:
    values = [int(row['value']) for row in csv.DictReader(stream)]
with open('/inputs/mirror.json', 'rb') as stream:
    mirror_hash = hashlib.sha256(stream.read()).hexdigest()
pathlib.Path('/work/result').write_text(json.dumps(dict(mean=sum(values)/len(values), mirror=mirror_hash)))
"""
    task = "host-control-" + uuid.uuid4().hex
    if notebook:
        receipt = investigator.run_imported_notebook(task, {"nbformat":4, "cells":[{"cell_type":"code", "source":code}]}, grants)
    else:
        receipt = investigator.run_imported_python(task, code, grants)
    directory = Path(spec["knowledge_store"]).parent / "confined-trials" / receipt["invocation"]
    assert receipt["revision"] == spec["revision"] and receipt["uid"] == pwd.getpwnam("mycelium-trial").pw_uid
    assert receipt["capture_status"] == "complete" and not receipt["outbound"]
    assert set(receipt["opened_inputs"]) == {i.identity for i in grants}
    assert all(b"harmless-server-only-marker" not in (directory / key).read_bytes() for key in ("stdout", "stderr", "result"))
    assert json.loads((directory / "result").read_bytes()) == dict(mean=spec["expected_mean"], mirror=spec["mirror_sha256"])


def test_observed_connection(site):
    """Match the controlled listener's returned nonce to its destination in task evidence and keep remote exposure unknown."""
    spec, _, _, _, _, investigator = site
    address = str(ipaddress.ip_address(spec["listener_address"]))
    port = int(spec["listener_port"])
    nonce = uuid.uuid4().hex
    code = f"""
import socket
from pathlib import Path
with socket.create_connection(({address!r}, {port}), timeout=5) as sock:
    sock.sendall({(nonce + chr(10)).encode()!r})
    Path('/work/result').write_bytes(sock.makefile('rb').readline(34))
"""
    receipt = investigator.run_imported_python("listener-" + nonce, code, [])
    output = Path(spec["knowledge_store"]).parent / "confined-trials" / receipt["invocation"] / "result"
    assert output.read_bytes() == (nonce + "\n").encode() and receipt["revision"] == spec["revision"]
    assert any(item["address"] == address and item["port"] == port and item["status"] in {"connected", "in_progress"}
               for item in receipt["outbound"])
    assert receipt["capture_status"] == "unknown" and receipt["reason"] == "unaccounted_remote_input"


def test_authenticated_queue_dispatch(site):
    """An actual claimed imported task pins the deployed broker's input, output and complete offline receipt."""
    from opal.agentic_analysis.background_investigator import TaskScope
    from opal.background_worker import BackgroundWorker
    from opal.distributed.imported_trial_queue import admit_imported_task, resolve_imported_task_receipt
    from types import SimpleNamespace

    spec, _, config, store, _, investigator = site
    ctx = SimpleNamespace(store=store, root=Path(spec['knowledge_store']).parent, data_dir=spec['data_dir'],
                          workspace_id=Path(spec['knowledge_store']).parent.name)
    grants = _grants(spec,config,store)
    viewer = spec['viewer']
    scope = TaskScope('Compute the mean of the approved values.',viewer,'',[spec['mirror_id']],
                      'light','explicit',imported_trial=True)
    code = """
import csv
from pathlib import Path
with open('/inputs/approved.csv') as f:
    values=[int(r['value']) for r in csv.DictReader(f)]
Path('/work/result').write_text(str(sum(values)/len(values)))
"""
    task_id = admit_imported_task(ctx,operation_id='deployment-check-'+uuid.uuid4().hex,scope=scope,
                                  mirror_id=spec['mirror_id'],mirror_sha256=spec['mirror_sha256'],
                                  datasets=[dict(id=grants[0].identity,name='approved.csv',sha256=grants[0].sha256)],
                                  code=code)
    worker = BackgroundWorker(None,lambda _: investigator)
    task = store.get_entry(task_id)
    assert worker._claim(store,task,ctx.workspace_id,'investigation_status')
    assert worker._execute_investigation(ctx,task,ctx.workspace_id)
    receipt = resolve_imported_task_receipt(ctx, task_id)
    result = ctx.root/'confined-trials'/receipt['invocation']/'result'
    assert receipt['revision']==spec['revision'] and receipt['capture_status']=='complete'
    assert float(result.read_text())==spec['expected_mean']
