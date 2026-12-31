#!/usr/bin/env python3
"""Manage a workspace's Git subscriptions under its installed research worker identity.

The project configuration supplies the registry and allowed projection IDs. The local
registry service independently verifies the workspace and all Git access. The periodic
worker reconciles subscriptions after a server restart. Use --help for operator commands.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from opal.distributed.federation_subscriptions import buckets, change_subscription, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--viewer', help='Limit this operator action to that local subject’s current entitlements.')
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('list', help='List freshly authorized project and public buckets.')
    actions.add_parser('status', help='Inspect observed lag, faults and last applied Git positions.')
    for action in ('subscribe', 'unsubscribe'):
        sub = actions.add_parser(action)
        sub.add_argument('projection', help='A configured project ID or public.')
        sub.add_argument('--feed', help='Required for a public subscription.')
    args = parser.parse_args()
    from server import workspaces
    ctx = workspaces.get(args.workspace)
    if args.action == 'list':
        result = buckets(ctx, viewer=args.viewer)
    elif args.action == 'status':
        result = status(ctx, viewer=args.viewer)
    else:
        result = change_subscription(ctx, args.projection, feed=args.feed, subscribe=args.action == 'subscribe',
                                     viewer=args.viewer)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
