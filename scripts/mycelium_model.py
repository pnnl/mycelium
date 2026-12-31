#!/usr/bin/env python3
"""Apply a reviewed scientific-model seed, or request approval or retry of a model run.

`apply-seed` writes the Knowledge Store, so it claims the workspace writer lease and
fails while a running server owns the workspace; run it during setup. It is a dry run
unless `--apply` is given, and a dry run never claims the lease. `approve` and `retry`
only write a request file beside the run's receipt; the server's background worker
applies the request on its next tick for that workspace.

Start with main.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opal.knowledge.mycelium_model import apply_seed  # noqa: E402
from opal.knowledge.mycelium_model_runtime import write_request  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("apply-seed", help="plan (default) or apply a reviewed seed JSON file")
    seed.add_argument("--workspace", required=True)
    seed.add_argument("--seed", required=True, type=Path)
    seed.add_argument("--user", required=True, help="researcher applying the reviewed seed")
    seed.add_argument("--apply", action="store_true", help="write the store; without this the command is a dry run")
    for name in ("approve", "retry"):
        request = commands.add_parser(name, help=f"request {name} of one scientific-model run")
        request.add_argument("--workspace", required=True)
        request.add_argument("run_id")
        request.add_argument("--user", required=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    from server import workspaces
    context = workspaces.get(args.workspace)
    if args.command == "apply-seed":
        seed = json.loads(args.seed.read_text())
        report = apply_seed(context.store, args.user, seed, dry_run=not args.apply)
    else:
        path = write_request(context.root, args.run_id, args.command, args.user)
        report = dict(status="requested", action=args.command, run_id=args.run_id, request=str(path))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
