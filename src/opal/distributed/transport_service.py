"""Serve one authenticated relay operation as the dedicated transport account.

systemd supplies a connected Unix socket on stdin. The service checks both
kernel identities before reading the request or importing the Git adapter.
Start with serve_connection. Linux service activation calls main.
"""
import os
import pwd
import socket
import struct
import sys

from opal.distributed.transport_ipc import OPERATIONS, TransportError, read_frame, write_frame


def serve_connection(sock, handler, *, worker_uid, service_uid):
    """Authenticate one worker connection and invoke only a named relay operation."""
    if sys.platform != "linux" or service_uid == worker_uid or os.geteuid() != service_uid or service_uid == 0:
        raise TransportError("wrong_service_identity")
    peer = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    _, uid, _ = struct.unpack("3i", peer)
    if uid != worker_uid or worker_uid == 0:
        raise TransportError("wrong_worker_identity")
    sock.settimeout(30)
    try:
        result = dispatch_request(read_frame(sock), handler)
        write_frame(sock, dict(ok=True, result=result))
    except Exception:
        # No handler diagnostics, configuration, host paths or credentials on the wire.
        write_frame(sock, dict(ok=False, error="operation_unconfirmed"))


def dispatch_request(request, handler):
    """Dispatch only a bounded operation envelope after peer authentication."""
    if set(request) != {"operation", "payload"} or not isinstance(request["payload"], dict):
        raise TransportError("invalid_request")
    operation = request["operation"]
    if not isinstance(operation, str) or operation not in OPERATIONS:
        raise TransportError("invalid_request")
    result = handler(operation, request["payload"])
    if not isinstance(result, dict):
        raise TransportError("invalid_result")
    return result


def main():
    def dispatch(operation, payload):
        from opal.distributed.git_relay_service import handle_request
        return handle_request(operation, payload)

    with socket.socket(fileno=0) as sock:
        serve_connection(sock, dispatch, worker_uid=pwd.getpwnam("mycelium-worker").pw_uid,
                         service_uid=pwd.getpwnam("mycelium-transport").pw_uid)


if __name__ == "__main__":
    main()
