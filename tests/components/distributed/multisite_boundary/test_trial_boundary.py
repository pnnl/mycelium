"""Test declared trial inputs, durable failure and restricted local service requests.

Construct immutable inputs and exercise production investigator entry points, captured
trace decoding and the length-prefixed socket protocol. Actual mount namespaces,
service identities and host connection observation require the Linux host probe.
"""
import hashlib
import json
import socket
import struct
import sys
from types import SimpleNamespace

import pytest

from opal import core_utils
from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.distributed.linux_execution import BoundaryUnavailable, DeclaredInput, run_confined_python, validate_inputs
from opal.distributed.transport_ipc import MAX_FRAME, TransportClient, TransportError, read_frame, write_frame
from opal.distributed.trial_observation import observe_trace
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def declared(name="fixture.csv", digest=None):
    data = b"value\n4\n6\n"
    return DeclaredInput("local-file", name, data, digest or hashlib.sha256(data).hexdigest())


CHANGED_BYTES_DIGEST = hashlib.sha256(b"value\n4\n7\n").hexdigest()


@pytest.mark.parametrize("name,digest", [
    ("../private", None), ("/etc/config", None), ("table.csv", "ff"), ("table.csv", CHANGED_BYTES_DIGEST),
])
def test_invalid_declaration(tmp_path, name, digest):
    """Reject an escaping filename, a malformed digest or the valid digest of other bytes. The trial entry
    point raises the same rejection rather than reaching its platform check or the trial service."""
    declaration = declared(name, digest)
    with pytest.raises(ValueError):
        validate_inputs([declaration])
    with pytest.raises(ValueError):
        run_confined_python(tmp_path, "task", "pass", [declaration])


def test_duplicate_declaration():
    """Two mounted names may not alias the same scientific identity."""
    with pytest.raises(ValueError):
        validate_inputs([declared(), declared("second.csv")])


def test_restricted_failure_is_durable(tmp_path, monkeypatch):
    """An unavailable OS leaves an owner-only unknown receipt with the expected input digest."""
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(BoundaryUnavailable, match="linux_required"):
        run_confined_python(tmp_path, "task", "raise AssertionError()", [declared()])
    receipt, = tmp_path.glob("*/receipt.json")
    saved = json.loads(receipt.read_bytes())
    assert not receipt.stat().st_mode & 0o077 and saved["capture_status"] == "unknown"
    assert saved["inputs"][0]["sha256"] == declared().sha256


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
def test_imported_generic_dispatch_cannot_reach_host_executors(mode, monkeypatch):
    """An imported task sent through either general investigator stops before it opens a provider client
    or runs its one enabled tool. Each would leave a contact here."""
    contacts = []
    monkeypatch.setattr(core_utils, "_get_client", lambda: contacts.append("provider"))
    tool = {"type": "function", "function": {"name": "run_python", "parameters": {"type": "object", "properties": {}}}}
    investigator = make_investigator(mode, tool_executors={"run_python": lambda **kwargs: contacts.append("tool")},
                                     tool_definitions=[tool], knowledge_store=None)
    scope = TaskScope("trial", "tester", "", [], "light", "inferred", imported_trial=True)
    with pytest.raises(RuntimeError, match="declared_trial_inputs_required"):
        investigator.investigate(scope)
    assert contacts == []


@pytest.mark.parametrize("notebook", [True, False])
def test_imported_python_and_notebook_use_restricted_receipts(tmp_path, notebook, monkeypatch):
    """Both investigator entry points persist unknown capture when their required Linux broker is unavailable."""
    monkeypatch.setattr(sys, "platform", "darwin")
    store = SimpleNamespace(store_path=str(tmp_path / "store.jsonl"))
    investigator = BackgroundInvestigator({}, [], store)
    with pytest.raises(BoundaryUnavailable):
        if notebook:
            investigator.run_imported_notebook("trial", {"nbformat":4, "cells":[{"cell_type":"code", "source":"pass"}]}, [])
        else:
            investigator.run_imported_python("trial", "pass", [])
    receipt, = (tmp_path / "confined-trials").glob("*/receipt.json")
    saved = json.loads(receipt.read_bytes())
    assert saved["capture_status"] == "unknown" and saved["code_sha256"] == hashlib.sha256(b"pass").hexdigest()


def test_remote_contact_remains_unknown():
    """Preserve the descendant's observed destination and mark remote scientific input unaccounted."""
    lines = [
        '5 execve("/usr/bin/python3", [], []) = 0',
        '5 openat(AT_FDCWD, "/inputs/fixture.csv", O_RDONLY) = 4</inputs/fixture.csv>',
        '9 socket(AF_INET, SOCK_STREAM, 0) = 3',
        '9 connect(3, {sa_family=AF_INET, sin_port=htons(8100), sin_addr=inet_addr("192.0.2.1")}, 16 <unfinished ...>',
        '9 <... connect resumed>) = 0',
        '9 +++ exited with 0 +++',
        '5 +++ exited with 0 +++',
    ]
    result = observe_trace(lines, {"fixture.csv":"local-file"})
    assert result == dict(opened_inputs=["local-file"], outbound=[dict(pid=9, address="192.0.2.1", port=8100,
                         status="connected")], remote_input_unknown=True, observer_complete=True)


@pytest.mark.parametrize("trace", [
    ["17 connect(4, <unfinished ...>"],
    ['17 execve("/usr/bin/python3", [], []) = 0', "17 connect(4, <unfinished ...>", "17 +++ exited with 0 +++"],
])
def test_missing_observation_stays_unknown(trace):
    """A partial TCP call, alone or inside an otherwise complete run, cannot confirm an offline execution."""
    result = observe_trace(trace, {})
    assert result["remote_input_unknown"] and not result["observer_complete"]


def test_bounded_frame_roundtrip():
    """Preserve the selected response body through one length-prefixed stream frame."""
    sender, receiver = socket.socketpair()
    with sender, receiver:
        write_frame(sender, {"body":"selected"})
        assert read_frame(receiver) == {"body":"selected"}


def test_oversize_frame_header():
    """Reject an oversized frame before reading any payload from its sender."""
    sender, receiver = socket.socketpair()
    with sender, receiver:
        sender.sendall(struct.pack("!I", MAX_FRAME + 1))
        with pytest.raises(TransportError, match="invalid_size"):
            read_frame(receiver)


def test_worker_cannot_request_unbounded_transport(tmp_path, monkeypatch):
    """Reject a host-path operation while a transport service is listening, and leave it no connection to accept."""
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as service:
        service.bind("transport.sock")
        service.listen()
        service.setblocking(False)
        with pytest.raises(TransportError, match="invalid_request"):
            TransportClient("transport.sock", timeout=1).request("read_path", {"path":"/host/example"})
        with pytest.raises(BlockingIOError):
            service.accept()


def test_transport_dispatch_only_returns_adapter_selection():
    """The authenticated request dispatcher returns exactly the selected adapter response."""
    from opal.distributed.transport_service import dispatch_request
    def select(operation, payload):
        assert operation == "body" and payload == {"commit":"pinned", "page":"permitted"}
        return {"status":"accepted", "body":"permitted"}

    reply = dispatch_request({"operation":"body", "payload":{"commit":"pinned", "page":"permitted"}}, select)
    assert reply == {"status":"accepted", "body":"permitted"}


def test_transport_rejects_extra_fields():
    """An unexpected top-level field cannot be passed to the adapter."""
    from opal.distributed.transport_service import dispatch_request
    with pytest.raises(TransportError, match="invalid_request"):
        dispatch_request({"operation":"status", "payload":{}, "extra":"unrecognized"}, None)


def test_multisite_legacy_raw_python_is_closed(tmp_path, monkeypatch):
    """With an ordinary store, the multisite setting alone refuses run_python, and the submitted code leaves no file."""
    from opal.tool_executors import build_tool_executors
    monkeypatch.setenv("MYCELIUM_MULTISITE", "1")
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    data = tmp_path / "data"
    data.mkdir()
    tools = build_tool_executors(store, data_dir=str(data), schema_dir=str(tmp_path))
    reply = tools["run_python"](code="open('started.txt', 'w').close()")
    assert json.loads(reply) == {"error":"declared_trial_inputs_required"} and not list(data.iterdir())


def test_completed_offline_trace():
    """A complete offline trace retains the opened identity and requires terminal evidence for the interpreter."""
    trace = ['13 execve("/usr/bin/python3", [], []) = 0', '13 +++ exited with 0 +++']
    complete = observe_trace(trace, {})
    interrupted = observe_trace(trace[:1], {})
    assert complete["observer_complete"] and not complete["remote_input_unknown"] and not interrupted["observer_complete"]


@pytest.mark.parametrize('partial', [
    '9 <... socket resumed>) = 3',
    '9 openat(AT_FDCWD, "/inputs/grid.csv", O_RDONLY <unfinished ...>',
    '9 openat(AT_FDCWD, "/inputs/grid.csv", O_RDONLY) = 3</inputs/grid.csv>',
    '5 clone(child_stack=NULL, flags=SIGCHLD) = 9',
])
def test_incomplete_descendant_evidence_is_unknown(partial):
    """An unmatched resume, unfinished open or child without termination keeps capture unknown."""
    trace = ['5 execve("/usr/bin/python3", [], []) = 0',partial,'5 +++ exited with 0 +++']
    result = observe_trace(trace,{'grid.csv':'input'})
    assert result['remote_input_unknown'] and not result['observer_complete']
