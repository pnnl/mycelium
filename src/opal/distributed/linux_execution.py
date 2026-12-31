"""Run declared investigator code via the site-local Linux trial service.

The trusted caller supplies already-authorized byte snapshots and exact
digests. A restricted receipt is created before launch and remains unknown
on interruption. The broker returns observed reads, outbound destinations
and the exact bounded outputs. Start with run_confined_python.
"""
import base64
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import re
import socket
import sys
import uuid

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.transport_ipc import read_frame, write_frame

TRIAL_SOCKET = "/run/mycelium/trial.sock"
TRIAL_FRAME = 48 * 1024 * 1024
MAX_INPUT_BYTES = 32 * 1024 * 1024
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}\Z")


class BoundaryUnavailable(RuntimeError):
    """Execution did not produce a trusted completion receipt."""


@dataclass(frozen=True)
class DeclaredInput:
    identity: str
    name: str
    data: bytes
    sha256: str


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require_scoped_python():
    """The installed multisite worker must never fall back to legacy host Python."""
    if "MYCELIUM_MULTISITE" in os.environ:
        return True
    if sys.platform != "linux":
        return False
    import pwd
    return pwd.getpwuid(os.geteuid()).pw_name == "mycelium-worker"


def validate_inputs(items):
    names, identities = set(), set()
    total = 0
    if not isinstance(items, (tuple, list)) or len(items) > 256:
        raise ValueError("invalid_declarations")
    for item in items:
        if not isinstance(item, DeclaredInput) or not isinstance(item.identity, str) or not 0 < len(item.identity) <= 256:
            raise ValueError("invalid_input_identity")
        if not SAFE_NAME.fullmatch(item.name) or item.name in names or item.identity in identities:
            raise ValueError("invalid_input_name")
        names.add(item.name)
        identities.add(item.identity)
        if not isinstance(item.data, bytes) or sha256(item.data) != item.sha256:
            raise ValueError("input_version_mismatch")
        total += len(item.data)
        if total > MAX_INPUT_BYTES:
            raise ValueError("input_limit")


def _save(directory, state):
    atomic_write(directory / "receipt.json", json.dumps(state, ensure_ascii=True, allow_nan=False).encode())


def run_confined_python(evidence_root, task_id, code, inputs, *, timeout_s=60, invocation=None):
    """Execute an imported trial; preserve a restricted receipt even when the boundary fails."""
    if not isinstance(task_id, str) or not 0 < len(task_id) <= 256:
        raise ValueError("invalid_task_identity")
    root = Path(evidence_root)
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_mode & 0o077 or root.stat().st_uid != os.geteuid():
        raise BoundaryUnavailable("evidence_root_permissions")
    invocation = uuid.uuid4().hex if invocation is None else invocation
    if not isinstance(invocation, str) or not re.fullmatch(r"[0-9a-f]{32}", invocation):
        raise ValueError("invalid_invocation")
    directory = root / invocation
    directory.mkdir(mode=0o700)
    state = dict(task_id=task_id, invocation=invocation, capture_status="unknown", reason="interrupted")
    _save(directory, state)
    try:
        validate_inputs(inputs)
        if not isinstance(code, str) or not 0 < len(code.encode()) <= 128 * 1024:
            raise ValueError("invalid_code")
        if type(timeout_s) is not int or not 1 <= timeout_s <= 120:
            raise ValueError("invalid_timeout")
        state.update(inputs=[dict(identity=i.identity, name=i.name, sha256=i.sha256) for i in inputs],
                     code_sha256=sha256(code.encode()))
        _save(directory, state)
        if sys.platform != "linux":
            raise BoundaryUnavailable("linux_required")
        request = dict(invocation=invocation, task_id=task_id, code=code, timeout_s=timeout_s,
                       inputs=[dict(**grant, data=base64.b64encode(item.data).decode("ascii"))
                               for grant, item in zip(state["inputs"], inputs)])
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s + 15)
            sock.connect(TRIAL_SOCKET)
            write_frame(sock, request, maximum=TRIAL_FRAME)
            result = read_frame(sock, maximum=TRIAL_FRAME)
        if (result.get("invocation") != invocation or result.get("task_id") != task_id
                or result.get("code_sha256") != state["code_sha256"] or result.get("inputs") != state["inputs"]
                or result.get("capture_status") not in {"complete", "unknown"}):
            raise BoundaryUnavailable("unconfirmed_execution")
        for name in ("stdout", "stderr", "result"):
            output = base64.b64decode(result["outputs"][name].pop("base64"), validate=True)
            if sha256(output) != result["outputs"][name]["sha256"]:
                raise BoundaryUnavailable("unconfirmed_output")
            atomic_write(directory / name, output)
        state.update(result)
        _save(directory, state)
        return state
    except Exception as error:
        state.update(capture_status="unknown", reason=type(error).__name__)
        _save(directory, state)
        raise
