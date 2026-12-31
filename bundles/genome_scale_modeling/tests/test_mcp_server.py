"""Test contract: the provider advertises only its reviewed MCP operations.

How: connect an in-process FastMCP client and compare discovery with the bundle
allowlist. Out of scope: the OPAL outer investigator and Bedrock planning loop.
"""

from __future__ import annotations

import anyio
from fastmcp import Client

from genome_scale_modeling.mcp_server import mcp


def test_mcp_server_discovers_exact_reviewed_tool_set():
    """MCP discovery returns the five catalog, COBRA, and MICOM operations."""

    async def discover():
        async with Client(mcp) as client:
            return {tool.name for tool in await client.list_tools()}

    tool_names = anyio.run(discover)

    assert tool_names == {
        "list_models",
        "inspect_model",
        "run_cobra_task",
        "list_micom_presets",
        "run_micom_tradeoff",
    }
