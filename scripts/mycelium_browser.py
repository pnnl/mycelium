"""Serve the Mycelium browser API on loopback over explicit writable evaluation copies.

Use --corpus-root for each MW-39 copy and --auth-dir for private operator state.
The grant command writes a five-minute one-use secret to a new owner-only file.
Start serve on the same port and enter that secret at /local-login. Restarting
preserves sessions and accepted domain commands. By default submitted computations remain queued.
Use serve --map --execute-browser-requests to execute explicit requests with the
configured investigator in this process. The same flag resumes pending requests
after restart. Each execution can use the configured model provider.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opal.optimization.browser_http import create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.optimization.browser_http_catalog import LocalCatalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, action="append", required=True)
    parser.add_argument("--auth-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8791)
    commands = parser.add_subparsers(dest="action", required=True)
    grant = commands.add_parser("grant")
    grant.add_argument("--viewer", required=True)
    grant.add_argument("--workspace", required=True, action="append")
    grant.add_argument("--grant-out", required=True, type=Path)
    serve = commands.add_parser("serve")
    serve.add_argument("--map", action="store_true")
    serve.add_argument("--execute-browser-requests", action="store_true",
                       help="Run explicit requests on the configured model and recover interrupted claims.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port outside allowed range.")
    os.umask(0o077)
    apps = Path(__file__).resolve().parents[1] / "apps"
    protected_roots = [apps.resolve(), *(path.resolve() for path in args.corpus_root)]
    credentials = [args.auth_dir] if args.action == "serve" else [args.auth_dir, args.grant_out]
    if any(path.resolve().is_relative_to(root) for path in credentials for root in protected_roots):
        parser.error("Keep credentials outside application builds and scientific inputs.")
    catalog = LocalCatalog(args.corpus_root)
    sessions = LocalSessions(args.auth_dir, f"http://127.0.0.1:{args.port}")
    if args.action == "grant":
        if not all(catalog.member(workspace, args.viewer) for workspace in args.workspace):
            parser.error("Member unavailable in selected corpus.")
        # O_EXCL prevents overwriting or following an existing output path.
        with args.grant_out.open("x") as handle:
            handle.write(sessions.issue(Principal(args.viewer, args.workspace[0], tuple(dict.fromkeys(args.workspace))[1:])) + "\n")
        return
    import uvicorn
    app = create_browser_app(sessions, catalog, map_dist=apps / "optimization/dist" if args.map else None)
    from opal.optimization.browser_worker_runtime import serving_browser_workers
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                          access_log=False, proxy_headers=False))
    with server.config.bind_socket() as listener:
        with serving_browser_workers(catalog, execute=args.execute_browser_requests):
            server.run(sockets=[listener])


if __name__ == "__main__":
    main()
