"""Exchange bounded relay requests over the worker's site-local Unix socket.

Each connection carries one length-prefixed JSON object in each direction.
A lost response leaves the outcome uncertain. The relay reconciles its durable
position before another publication attempt. Start with TransportClient.request.
"""
import json
import socket
import struct

SOCKET_PATH = "/run/mycelium/transport.sock"
MAX_FRAME = 2 * 1024 * 1024
OPERATIONS = frozenset({"directory", "scan", "body", "publish", "status"})


class TransportError(RuntimeError):
    """A bounded local error. A missing reply can follow a committed operation."""


def _receive(sock, length):
    result = bytearray()
    while len(result) < length:
        part = sock.recv(length - len(result))
        if not part:
            raise TransportError("incomplete_frame")
        result.extend(part)
    return result


def read_frame(sock, *, maximum=MAX_FRAME):
    """Read a single, bounded JSON object from an accepted local connection."""
    size, = struct.unpack("!I", _receive(sock, 4))
    if not 0 < size <= maximum:
        raise TransportError("invalid_size")
    try:
        payload = json.loads(_receive(sock, size).decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        raise TransportError("invalid_json") from None
    if not isinstance(payload, dict):
        raise TransportError("invalid_frame")
    return payload


def write_frame(sock, value, *, maximum=MAX_FRAME):
    """Send a bounded frame or raise before sending an oversized body."""
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if not 0 < len(data) <= maximum:
        raise TransportError("invalid_size")
    sock.sendall(struct.pack("!I", len(data)) + data)


class TransportClient:
    def __init__(self, socket_path=SOCKET_PATH, timeout=30):
        self.socket_path = socket_path
        self.timeout = timeout

    def request(self, operation, payload):
        """Perform one bounded feed operation and return its adapter disposition."""
        if not isinstance(operation, str) or operation not in OPERATIONS or not isinstance(payload, dict):
            raise TransportError("invalid_request")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            try:
                sock.connect(self.socket_path)
                write_frame(sock, dict(operation=operation, payload=payload))
                reply = read_frame(sock)
            except (OSError, TransportError) as error:
                raise TransportError("transport_outcome_unknown") from error
        if set(reply) != {"ok", "result"} or reply["ok"] is not True or not isinstance(reply["result"], dict):
            raise TransportError("operation_unconfirmed")
        return reply["result"]
