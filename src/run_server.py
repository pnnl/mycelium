#!/usr/bin/env python3
"""
Start the OPAL-PPI MCP server with an ngrok tunnel.

Usage:
    python run_server.py
    python run_server.py --port 8766 --no-ngrok
"""

import argparse
import os
import signal
import sys
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
URL_FILE = PROJECT_ROOT / "store" / "opal-server.url"


def run_mcp_server(port: int):
    proc = subprocess.Popen(
        [sys.executable, "server.py", "--transport", "sse", "--port", str(port)],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    return proc


def start_ngrok(port: int) -> str:
    from pyngrok import ngrok
    token = os.environ.get("NGROK_AUTHTOKEN")
    if token:
        ngrok.set_auth_token(token)
    tunnel = ngrok.connect(port, "http")
    return f"{tunnel.public_url}/sse"


def main():
    parser = argparse.ArgumentParser(description="Start OPAL-PPI MCP server")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-ngrok", action="store_true")
    args = parser.parse_args()

    print(f"Starting OPAL-PPI MCP server on port {args.port}...")
    server_proc = run_mcp_server(args.port)
    time.sleep(2)

    if server_proc.poll() is not None:
        print("ERROR: Server failed to start")
        sys.exit(1)

    sse_url = f"http://localhost:{args.port}/sse"

    if not args.no_ngrok:
        try:
            sse_url = start_ngrok(args.port)
        except Exception as e:
            print(f"WARNING: ngrok failed ({e}). Using local URL.")

    # Persist URL for opalctl status / external tooling. Fail loudly on write error.
    URL_FILE.parent.mkdir(parents=True, exist_ok=True)
    URL_FILE.write_text(sse_url + "\n")

    print("\n" + "=" * 60)
    print("OPAL-PPI MCP SERVER RUNNING")
    print("=" * 60)
    print(f"\n  MCP SSE URL: {sse_url}")
    print(f"  URL file:    {URL_FILE}")
    print(f"\n  Add as MCP connector in Claude.ai:")
    print(f"    Name: OPAL-PPI")
    print(f"    URL:  {sse_url}")
    print(f"\n  Press Ctrl+C to stop.\n")

    def shutdown(sig, frame):
        print("\nShutting down...")
        server_proc.terminate()
        try:
            from pyngrok import ngrok
            ngrok.kill()
        except Exception:
            pass
        try:
            URL_FILE.unlink()
        except FileNotFoundError:
            pass
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    server_proc.wait()


if __name__ == "__main__":
    main()
