"""Produce the independent, harmless cache marker or TCP listener receipt for a host trial.

Run the marker control as the transport account and the listener in a permitted
test endpoint. Each invocation prints one content-free JSON receipt to preserve
with the worker's Linux acceptance results. Start with main.
"""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import pwd
import re
import socket
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="command", required=True)
    choices.add_parser("marker")
    listener = choices.add_parser("listener")
    listener.add_argument("address", type=ipaddress.ip_address)
    listener.add_argument("port", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "marker":
        if pwd.getpwuid(os.geteuid()).pw_name != "mycelium-transport":
            raise RuntimeError("transport account required")
        path = Path("/var/lib/mycelium-transport") / ("probe-" + uuid.uuid4().hex + ".txt")
        value = uuid.uuid4().bytes
        with path.open("xb") as output:
            output.write(value)
        if path.read_bytes() != value:
            raise RuntimeError("marker verification failed")
        result = dict(path=str(path), sha256=hashlib.sha256(value).hexdigest(), uid=os.geteuid())
    else:
        if args.address.is_unspecified:
            raise ValueError("Bind the approved listener address")
        family = socket.AF_INET6 if args.address.version == 6 else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as server:
            server.settimeout(120)
            server.bind((str(args.address), args.port))
            server.listen(1)
            connection, _ = server.accept()
            with connection:
                connection.settimeout(5)
                nonce = connection.makefile("rb").readline(34).decode("ascii").strip()
                if not re.fullmatch("[0-9a-f]{32}", nonce):
                    raise ValueError("invalid control nonce")
                result = dict(nonce=nonce, address=str(args.address), port=args.port, status="received")
                print(json.dumps(result), flush=True)
                connection.sendall((nonce + "\n").encode())
                return
    print(json.dumps(result))


if __name__ == "__main__":
    main()
