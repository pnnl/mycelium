#!/usr/bin/env python3
"""Run Pollinate once for one explicitly named OPAL workspace.

The command uses the production workspace registry, enqueue contract, and
pollination drainer without iterating other workspaces. It is the operator path
when automatic Pollinate execution is disabled in ``project.yaml``.

Start with ``main`` or ``run_manual_pollinate``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from opal.background_worker import BackgroundWorker  # noqa: E402
from opal.networking.pollinate import (  # noqa: E402
    clear_pollinate_circuit,
    run_pollinate_impl,
)


def run_manual_pollinate(
    registry: Any,
    workspace_id: str,
    *,
    triggered_by: str = "operator",
    reset_circuit: bool = False,
) -> dict:
    """Queue and drain one workspace, optionally resetting its circuit."""
    context = registry.get(workspace_id)
    circuit_reset = None
    if reset_circuit:
        circuit_reset = clear_pollinate_circuit(
            context.root,
            allow_failed_candidate_retry=True,
        )
    project_config = registry.reload_project_config(workspace_id)
    enqueue_result = run_pollinate_impl(
        store=context.store,
        workspace_root=context.root,
        triggered_by=triggered_by,
    )
    worker = BackgroundWorker(
        registry,
        build_investigator=lambda context: None,
        config={"pollinate_enabled": True},
    )
    drain_result = worker.run_pollination_once(workspace_id)
    return {
        "workspace_id": workspace_id,
        "circuit_reset": circuit_reset,
        "enqueue": enqueue_result,
        "drain": drain_result,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Pollinate once for exactly one OPAL workspace.",
    )
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--triggered-by", default="operator")
    parser.add_argument(
        "--reset-circuit",
        action="store_true",
        help="close the workspace circuit and explicitly allow its failed set to retry",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    from server import workspaces

    report = run_manual_pollinate(
        workspaces,
        args.workspace,
        triggered_by=args.triggered_by,
        reset_circuit=args.reset_circuit,
    )
    print(json.dumps(report, indent=2))
    successful_statuses = {"completed", "no_pending_task"}
    return 0 if report["drain"]["status"] in successful_statuses else 1


if __name__ == "__main__":
    raise SystemExit(main())
