#!/usr/bin/env python3
"""Prepare and install an independently signed approval for exact enterprise publication.

The workspace worker evaluates current scientific sources for prepare and install. A reviewer
can run sign separately, using a private Ed25519 PEM file unavailable to OPAL. Inspect the
entire prepared JSON document before signing and keep the private decision at the source.
"""

import argparse
import base64
import json
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_publication import install_decision, prepare_decision
from opal.distributed.relay_protocol import canonical, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    prepare = commands.add_parser('prepare')
    for name in ('workspace', 'record', 'destination', 'reviewer'):
        prepare.add_argument(name)
    prepare.add_argument('document', type=Path)
    prepare.add_argument('--withdraw', action='store_true')
    prepare.add_argument('--excerpt', help='Exact shorter passage from the approved source text.')
    sign = commands.add_parser('sign')
    for name in ('document', 'private_key', 'signed_document'):
        sign.add_argument(name, type=Path)
    install = commands.add_parser('install')
    install.add_argument('workspace')
    install.add_argument('signed_document', type=Path)
    args = parser.parse_args()
    if args.operation == 'sign':
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        path = args.private_key.absolute()
        info = path.lstat()
        require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077, 'private_signing_key_permissions')
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        require(isinstance(key, Ed25519PrivateKey), 'expected_ed25519_signer')
        message = json.loads(args.document.read_bytes())
        envelope = dict(message=message, signature=base64.b64encode(key.sign(canonical(message))).decode())
        atomic_write(args.signed_document, canonical(envelope))
        return
    from server import workspaces
    ctx = workspaces.get(args.workspace)
    if args.operation == 'prepare':
        message = prepare_decision(ctx, args.record, args.destination, args.reviewer,
                                   action='withdraw' if args.withdraw else 'release', excerpt=args.excerpt)
        atomic_write(args.document, json.dumps(message, indent=2, sort_keys=True).encode())
    else:
        print(install_decision(ctx, json.loads(args.signed_document.read_bytes())))


if __name__ == '__main__':
    main()
