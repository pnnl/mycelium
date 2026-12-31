"""Minimal MCP stdio client that handshakes with TTYM and lists its tools."""

import json
import os
import subprocess


environment = dict(os.environ)
process = subprocess.Popen(
    [".venv/bin/python", "-m", "ttym.mcp_server"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
    env=environment,
)


def send(message):
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()


def read():
    line = process.stdout.readline()
    return json.loads(line) if line.strip() else None


send(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "opal-mcp-client-probe", "version": "0.1"},
        },
    }
)
initialized = read()
server_info = initialized.get("result", {}).get("serverInfo", initialized)
print("HANDSHAKE:", server_info)

send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
tools = read()
print("\nTOOLS DISCOVERED OVER STDIO:")
for tool in tools["result"]["tools"]:
    parameters = list((tool.get("inputSchema") or {}).get("properties", {}))
    print(f"  {tool['name']:22} {parameters}")

process.terminate()
