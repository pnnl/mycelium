#!/usr/bin/env python3
"""Prepare exact private question/answer approvals on the owning workspace.

The operator inspects the local decision document, signs with the existing
mycelium_release.py sign command on the separate reviewer account, then
installs the signed envelope. No subcommand submits a question to another site.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))

from opal.knowledge.browser_basis import atomic_write
from opal.distributed.federation_exchange import answer_for_review, computation_for_review, database
from opal.distributed.federation_exchange_policy import approval_document, install_approval
from opal.distributed.federation_requester import question_for_review
from opal.distributed.relay_protocol import canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace')
    commands = parser.add_subparsers(dest='action',required=True)
    commands.add_parser('queue')
    commands.add_parser('install').add_argument('signed_document',type=Path)
    for action in ('ask','compute','answer','decline'):
        cmd = commands.add_parser(action)
        cmd.add_argument('reviewer')
        cmd.add_argument('expires',type=int,help='Unix time at which this exact review expires.')
        cmd.add_argument('document',type=Path)
        if action == 'ask':
            for arg in ('viewer','trigger','mirror','question','request_id'):
                cmd.add_argument(arg)
            cmd.add_argument('deadline',type=int)
        else:
            cmd.add_argument('caller',help='Local caller key from the source queue.')
            cmd.add_argument('request_id')
    args = parser.parse_args()
    from server import workspaces
    ctx = workspaces.get(args.workspace)
    if args.action == 'install':
        print(install_approval(ctx,json.loads(args.signed_document.read_bytes())))
        return
    if args.action == 'queue':
        with database(ctx) as db:
            rows = db.execute('SELECT caller,request_id,status,deadline FROM questions ORDER BY admitted DESC LIMIT 128')
            print(json.dumps([dict(row) for row in rows],indent=2))
        return
    if args.action == 'ask':
        proof = question_for_review(ctx,args.viewer,args.trigger,args.mirror,args.question,args.request_id,args.deadline)
    elif args.action == 'answer':
        proof = answer_for_review(ctx,args.caller,args.request_id)
    else:
        proof = computation_for_review(ctx,args.caller,args.request_id,decline=args.action=='decline')
    message = approval_document(ctx,args.action,proof['subject'],proof['content'],args.reviewer,args.expires)
    atomic_write(args.document,canonical(message))


if __name__ == '__main__':
    main()
