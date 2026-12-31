"""Bridge Claude Desktop's local stdio MCP transport to an internal MCP URL.

Claude Desktop launches this process locally, so the outbound connection uses
the scientist's corporate VPN rather than Anthropic's cloud network. FastMCP
proxies the local stdio session to the configured SSE or Streamable HTTP server.

Entry point: run this module with the OPAL virtual environment and ``--url``.
"""

from __future__ import annotations

import argparse

from fastmcp import FastMCP


def main() -> None:
    """Run a quiet stdio proxy to the requested internal MCP endpoint."""
    parser = argparse.ArgumentParser(description="Proxy Claude Desktop to internal OPAL MCP")
    parser.add_argument("--url", required=True, help="Internal SSE or Streamable HTTP MCP URL")
    args = parser.parse_args()

    proxy = FastMCP.as_proxy(args.url, name="OPAL internal MCP proxy")
    proxy.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
