#!/usr/bin/env python3
"""Operate the enterprise Git registry or a site-local pinned projection.

The host applies reviewed policies and serves authenticated smart HTTP. Site operators install
private bootstrap files and verify projections or migrations using their own transport identity.
Run with --help to see the host and site operations.
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from opal.distributed.federation_registry import accepted_projection, bootstrap_config, private_json, refresh_projection, revoke_projection, verify_authority
from opal.distributed.federation_registry_host import apply_policy, rollback_policy, serve_git, stage_legacy_feed
from opal.distributed.federation_registry_migration import migrate_checkpoint


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('apply', 'rollback'):
        sub = commands.add_parser(command, help='Install a reviewed policy as a forward canonical revision.')
        sub.add_argument('root', type=Path)
        sub.add_argument('policy' if command == 'apply' else 'target')
        sub.add_argument('--expect', required=True, help='Reviewed canonical main commit, or new for initial installation.')
        sub.add_argument('--admit-history', action='append', default=[], metavar='PROJECT')
        sub.add_argument('--approve-rotation', action='store_true')
        sub.add_argument('--clear-public', action='store_true')
    sub = commands.add_parser('stage-legacy-feed', help='Stage the exact reviewed legacy main before enrollment.')
    sub.add_argument('root', type=Path)
    sub.add_argument('feed_id')
    sub.add_argument('source_repo', type=Path)
    sub.add_argument('approved_tip')
    commands.add_parser('serve-git', help='Serve one authenticated CGI request.').add_argument('root', type=Path)
    for command in ('refresh', 'status', 'revoke', 'restore', 'migrate'):
        sub = commands.add_parser(command)
        sub.add_argument('bootstrap', type=Path)
        sub.add_argument('state_dir', type=Path)
        if command != 'status':
            sub.add_argument('workspace', type=Path)
        if command == 'migrate':
            sub.add_argument('checkpoint', type=Path)
    for command in ('transport-revoke', 'transport-restore'):
        sub = commands.add_parser(command)
        sub.add_argument('bootstrap', type=Path)
        sub.add_argument('state_dir', type=Path)
    sub = commands.add_parser('sync-worker', help='Install a live decision across the worker/transport UID boundary.')
    for key in ('workspace', 'workspace_id', 'registry_id', 'projection_id'):
        sub.add_argument(key)
    return parser.parse_args()


def main():
    args = _arguments()
    if args.command in ('apply', 'rollback'):
        review = dict(admit_history=args.admit_history, approve_rotation=args.approve_rotation,
                      clear_public=args.clear_public)
        if args.command == 'apply':
            result = apply_policy(args.root, private_json(args.policy), args.expect, **review)
        else:
            result = rollback_policy(args.root, args.target, args.expect, **review)
        result = {k: result[k] for k in ('commit', 'projections')}
    elif args.command == 'serve-git':
        serve_git(args.root, os.environ, sys.stdin.buffer, sys.stdout.buffer)
        return
    elif args.command == 'stage-legacy-feed':
        result = dict(commit=stage_legacy_feed(args.root, args.feed_id, args.source_repo, args.approved_tip))
    elif args.command == 'migrate':
        saved = migrate_checkpoint(args.checkpoint, args.bootstrap, args.state_dir, args.workspace)
        result = dict(checkpoint_sha256=saved['checkpoint_sha256'], aliases=len(saved['workspace']['aliases']))
    elif args.command == 'sync-worker':
        from opal.distributed.federation_registry_bridge import sync_workspace
        view = sync_workspace(args.workspace, args.workspace_id, args.registry_id, args.projection_id)
        result = dict(commit=view['commit'], feed_ids=sorted(view['feeds']), observed_at=view['observed_at'])
    elif args.command == 'transport-revoke':
        revoke_projection(args.bootstrap, args.state_dir)
        result = dict(state='revoked')
    elif args.command == 'transport-restore':
        view, _ = verify_authority(bootstrap_config(args.bootstrap), args.state_dir, restore=True)
        result = dict(commit=view['commit'])
    elif args.command == 'revoke':
        revoke_projection(args.bootstrap, args.state_dir, args.workspace)
        result = dict(state='revoked')
    else:
        if args.command == 'status':
            view = accepted_projection(args.bootstrap, args.state_dir)
        else:
            view = refresh_projection(args.bootstrap, args.state_dir, args.workspace, restore=args.command == 'restore')
        result = {k: view[k] for k in ('registry_id', 'projection_id', 'version', 'commit', 'observed_at')}
        result['feed_ids'] = sorted(view['feeds'])
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
