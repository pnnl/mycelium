"""Host only the two federation peer tools for a single independently enrolled workspace.

A dedicated TLS virtual route forwards to this bounded worker-UID ASGI application. Its SDK
session accepts an opaque encrypted packet. Authorization, registry access and network credentials
stay in the transport service. Use peer_app for embedding and main for a systemd socket.
"""
import argparse
import asyncio
from urllib.parse import urlsplit

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import Response

from opal.distributed.federation_peer import receive_packet
from opal.distributed.federation_peer_wire import MAX_HTTP, MAX_PACKET
from opal.distributed.federation_registry_schema import _endpoint
from opal.distributed.relay_protocol import digest, require


class _RequestLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'http':
            headers = dict(scope['headers'])
            size = headers.get(b'content-length', b'')
            if (scope['method'] != 'POST' or not size.isdigit() or len(size) > 8 or int(size) > MAX_HTTP
                    or b'transfer-encoding' in headers or b'content-encoding' in headers):
                return await Response(status_code=400)(scope, receive, send)
        return await self.app(scope, receive, send)


def peer_app(ctx, endpoint):
    """Construct the isolated peer protocol on precisely the configured registered host and path."""
    parsed = urlsplit(endpoint)
    _endpoint(endpoint, [parsed.hostname])
    server = FastMCP('Mycelium Peer', streamable_http_path=parsed.path, json_response=True, stateless_http=True,
                     transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                                                  allowed_hosts=[parsed.hostname], allowed_origins=[]))
    endpoint_hash = digest(endpoint.encode())
    slots = asyncio.Semaphore(4)

    async def dispatch(operation, packet):
        if len(packet) > MAX_PACKET or slots.locked():
            raise ValueError('peer_unavailable')
        async with slots:
            try:
                return await asyncio.to_thread(receive_packet, ctx, endpoint_hash, operation, packet)
            except Exception:
                raise ValueError('peer_unavailable') from None

    @server.tool(structured_output=False)
    async def ask_about_record(packet: str) -> str:
        """Submit one addressed, signed question about its cleared edition."""
        return await dispatch('ask_about_record', packet)

    @server.tool(structured_output=False)
    async def get_question_status(packet: str) -> str:
        """Poll one addressed, signed request using its original delegated subject and edition."""
        return await dispatch('get_question_status', packet)

    return _RequestLimit(server.streamable_http_app())


def main():
    import os
    import pwd
    import uvicorn
    from server import workspaces

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace')
    parser.add_argument('endpoint')
    args = parser.parse_args()
    require(os.geteuid() == pwd.getpwnam('mycelium-worker').pw_uid != 0, 'wrong_peer_worker')
    uvicorn.run(peer_app(workspaces.get(args.workspace), args.endpoint), fd=3, access_log=False,
                proxy_headers=False, limit_concurrency=16, timeout_keep_alive=5)


if __name__ == '__main__':
    main()
