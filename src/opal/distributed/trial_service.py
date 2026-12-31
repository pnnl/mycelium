"""Execute one authenticated, declared Python trial inside a Linux mount namespace.

systemd runs each connection under a separate research-service UID in the
site's egress-only network namespace. A host-side tracer observes process
descendants while bubblewrap exposes a read-only runtime, frozen inputs,
private scratch and one bounded result file. Start with execute_trial.
"""
import base64
import json
import os
from pathlib import Path
import platform
import pwd
import re
import signal
import socket
import struct
import subprocess
import tempfile

from opal.distributed.linux_execution import DeclaredInput, TRIAL_FRAME, sha256, validate_inputs
from opal.distributed.transport_ipc import read_frame, write_frame
from opal.distributed.trial_observation import observe_trace
from opal.distributed.trial_syscalls import trial_filter

RUNTIME = Path("/opt/mycelium/trial-runtime")
STATE = Path("/var/lib/mycelium-trial")
NETNS = Path("/run/netns/mycelium-trial")
BOUNDED_FILE = 16 * 1024 * 1024
HOST_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}


def _check_deployment():
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("unsupported_linux_abi")
    if os.geteuid() == 0 or pwd.getpwuid(os.geteuid()).pw_name != "mycelium-trial":
        raise RuntimeError("wrong_trial_identity")
    if not os.path.samefile("/proc/self/ns/net", NETNS):
        raise RuntimeError("trial_egress_namespace_required")
    if not RUNTIME.is_mount() or not os.statvfs(RUNTIME).f_flag & os.ST_RDONLY:
        raise RuntimeError("read_only_runtime_required")
    revision = os.environ.get("MYCELIUM_REVISION", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError("deployment_revision_required")
    return revision


def _argv(staging, output, filter_fd, trace):
    # A fresh user/pid namespace excludes host process state. Every mount source
    # is service-owned staging or the operator's immutable runtime.
    return [
        "/usr/bin/prlimit", f"--fsize={BOUNDED_FILE}", "--nofile=128", "--core=0", "--",
        "/usr/bin/strace", "--kill-on-exit", "-f", "-q", "-yy", "-s", "0",
        "-e", "trace=execve,?execveat,?fork,?vfork,clone,?clone3,?open,openat,?openat2,connect,socket", "-o", str(trace), "--",
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--unshare-pid", "--share-net", "--disable-userns", "--new-session",
        "--die-with-parent", "--cap-drop", "ALL", "--clearenv",
        "--ro-bind", str(RUNTIME), "/", "--dev", "/dev", "--proc", "/proc",
        "--ro-bind", str(staging / "inputs"), "/inputs", "--ro-bind", str(staging / "task.py"), "/task.py",
        "--size", str(64 * 1024 * 1024), "--tmpfs", "/work", "--bind", str(output), "/work/result",
        "--chdir", "/work", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work",
        "--setenv", "TMPDIR", "/work", "--setenv", "LC_ALL", "C",
        "--seccomp", str(filter_fd), "--", "/usr/bin/python3", "-IB", "/task.py",
    ]


def _execute(staging, directory, timeout):
    result = directory / "result"
    result.touch(mode=0o600, exist_ok=False)
    with trial_filter() as filter_fd, (directory / "stdout").open("xb") as out, (directory / "stderr").open("xb") as err:
        process = subprocess.Popen(_argv(staging, result, filter_fd, directory / "trace"), env=HOST_ENV,
                                   cwd=staging, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                   close_fds=True, pass_fds=(filter_fd,), start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise


def _outputs(directory):
    outputs = {}
    total = 0
    for name in ("result", "stdout", "stderr"):
        path = directory / name
        total += path.stat().st_size
        if total > 4 * 1024 * 1024:
            raise ValueError("output_limit")
        data = path.read_bytes()
        outputs[name] = dict(sha256=sha256(data), bytes=len(data), base64=base64.b64encode(data).decode("ascii"))
    return outputs


def execute_trial(request):
    """Run one fresh invocation; callers cannot select host paths or environment."""
    revision = _check_deployment()
    invocation, task_id, code = request["invocation"], request["task_id"], request["code"]
    if not isinstance(invocation, str) or not re.fullmatch("[0-9a-f]{32}", invocation):
        raise ValueError("invalid_invocation")
    if not isinstance(task_id, str) or not 0 < len(task_id) <= 256 or not 0 < len(code.encode()) <= 128 * 1024:
        raise ValueError("invalid_task")
    timeout = request["timeout_s"]
    if type(timeout) is not int or not 1 <= timeout <= 120:
        raise ValueError("invalid_timeout")
    inputs = [DeclaredInput(i["identity"], i["name"], base64.b64decode(i["data"], validate=True), i["sha256"])
              for i in request["inputs"]]
    validate_inputs(inputs)
    directory = STATE / invocation
    directory.mkdir(mode=0o700)
    from opal.knowledge.browser_basis import atomic_write
    in_progress = dict(invocation=invocation, task_id=task_id, revision=revision,
                       capture_status="unknown", reason="interrupted")
    atomic_write(directory / "receipt.json", json.dumps(in_progress).encode())
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staging = Path(temp)
        (staging / "inputs").mkdir(mode=0o700)
        for item in inputs:
            (staging / "inputs" / item.name).write_bytes(item.data)
        (staging / "task.py").write_text(code, encoding="utf-8")
        exit_code = _execute(staging, directory, timeout)
    trace = directory / "trace"
    with trace.open(errors="replace") as lines:
        observation = observe_trace(lines, {i.name: i.identity for i in inputs})
    reason = "declared_inputs_confined"
    if (exit_code or trace.stat().st_size >= BOUNDED_FILE or not observation["observer_complete"]
            or b"strace:" in (directory / "stderr").read_bytes()):
        reason = "incomplete_execution_observation"
    elif observation["remote_input_unknown"]:
        reason = "unaccounted_remote_input"
    receipt = dict(invocation=invocation, task_id=task_id, code_sha256=sha256(code.encode()),
                   inputs=[dict(name=i.name, identity=i.identity, sha256=i.sha256) for i in inputs],
                   revision=revision, kernel=platform.release(), uid=os.geteuid(), exit_code=exit_code,
                   capture_status="complete" if reason == "declared_inputs_confined" else "unknown",
                   reason=reason, **observation)
    outputs = _outputs(directory)
    fingerprints = {name: dict(sha256=value["sha256"], bytes=value["bytes"]) for name, value in outputs.items()}
    atomic_write(directory / "receipt.json", json.dumps(dict(**receipt, outputs=fingerprints)).encode())
    return dict(**receipt, outputs=outputs)


def main():
    os.umask(0o077)
    with socket.socket(fileno=0) as sock:
        _, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        if uid == 0 or uid != pwd.getpwnam("mycelium-worker").pw_uid:
            return
        sock.settimeout(140)
        try:
            reply = execute_trial(read_frame(sock, maximum=TRIAL_FRAME))
        except Exception:
            reply = dict(error="trial_unconfirmed")
        write_frame(sock, reply, maximum=TRIAL_FRAME)


if __name__ == "__main__":
    main()
