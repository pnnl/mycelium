"""Protect the one-hop peer question and reply on the registered MCP route.

Each transport signs the complete message, then encrypts it for its independently enrolled
recipient. The compact JWE header fixes the algorithms and accepts no key references. The SDK
opens a fresh bounded Streamable HTTP session at the verified HTTPS endpoint for each exchange.
"""

import asyncio
import base64
from datetime import timedelta

from authlib.jose import JsonWebEncryption
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from opal.distributed.federation_registry_schema import exact, identifier
from opal.distributed.relay_protocol import canonical, parse, require

OPERATIONS = ('ask_about_record', 'get_question_status')
MAX_PACKET = 32 * 1024
MAX_HTTP = 2 * MAX_PACKET
HEADER = {'alg': 'RSA-OAEP-256', 'enc': 'A256GCM'}
JWE = JsonWebEncryption(list(HEADER.values()))


def validate_payload(operation, payload):
    require(operation in OPERATIONS, 'invalid_peer_operation')
    ask = operation == 'ask_about_record'
    exact(payload, {'request_id', 'question', 'deadline'} if ask else {'request_id'})
    require(identifier(payload['request_id']), 'invalid_request_id')
    if ask:
        question = payload['question']
        require(isinstance(question, str) and question.strip() and len(question) <= 2048
                and type(payload['deadline']) is int and 0 < payload['deadline'] < 2**63, 'invalid_peer_question')


def _public_keys(keys, registry, service):
    pins = keys['registries'][registry]
    row = pins[service]
    exact(row, {'signing', 'encryption'})
    sign = ed25519.Ed25519PublicKey.from_public_bytes(base64.b64decode(row['signing'], validate=True))
    enc = serialization.load_pem_public_key(row['encryption'].encode('ascii'))
    require(isinstance(enc, rsa.RSAPublicKey) and 2048 <= enc.key_size <= 4096, 'invalid_recipient_key')
    # A shared private key would let a different service read this workspace's questions.
    for other, peer in pins.items():
        if other != service:
            other_enc = serialization.load_pem_public_key(peer['encryption'].encode('ascii'))
            require(other_enc != enc and base64.b64decode(peer['signing'], validate=True) != sign.public_bytes_raw(),
                    'duplicate_peer_credential')
    return sign, enc


def _local_keys(keys):
    signing = ed25519.Ed25519PrivateKey.from_private_bytes(base64.b64decode(keys['signing'], validate=True))
    encryption = serialization.load_pem_private_key(keys['encryption'].encode('ascii'), password=None)
    require(isinstance(encryption, rsa.RSAPrivateKey) and 2048 <= encryption.key_size <= 4096, 'invalid_service_key')
    return signing, encryption


def check_enrollment(keys, registry, local, peer):
    """Ensure the local transport and both current peer identities still have independent enrolled keys."""
    sign, enc = _local_keys(keys)
    public_sign, public_enc = _public_keys(keys, registry, local)
    require(public_sign == sign.public_key() and public_enc == enc.public_key(), 'wrong_service_credential')
    _public_keys(keys, registry, peer)


def seal(keys, message, recipient):
    """Sign as the enrolled local service and encrypt for the selected remote service."""
    registry, sender = message['registry_id'], message['issuer']
    sign, enc = _local_keys(keys)
    public_sign, public_enc = _public_keys(keys, registry, sender)
    require(public_sign == sign.public_key() and public_enc == enc.public_key(), 'wrong_service_credential')
    _, recipient_key = _public_keys(keys, registry, recipient)
    signature = base64.b64encode(sign.sign(canonical(message))).decode('ascii')
    public_pem = recipient_key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    token = JWE.serialize_compact(HEADER, canonical(dict(message=message, signature=signature)), public_pem).decode('ascii')
    require(len(token) <= MAX_PACKET, 'peer_packet_size')
    return token


def open_message(keys, packet):
    """Verify the pinned signer after opening the message with the local recipient's key."""
    header = base64.urlsafe_b64encode(canonical(HEADER)).rstrip(b'=').decode('ascii')
    require(isinstance(packet, str) and 0 < len(packet) <= MAX_PACKET and packet.split('.', 1)[0] == header,
            'invalid_peer_packet')
    _, local_enc = _local_keys(keys)
    contents = JWE.deserialize_compact(packet, keys['encryption'].encode('ascii'))
    signed = parse(contents['payload'], MAX_PACKET)
    exact(signed, {'message', 'signature'})
    m = signed['message']
    require(isinstance(m, dict) and all(identifier(m.get(k)) for k in ('registry_id','issuer','audience')),
            'invalid_peer_identity')
    sign, _ = _public_keys(keys, m['registry_id'], m['issuer'])
    _, audience_key = _public_keys(keys, m['registry_id'], m['audience'])
    require(local_enc.public_key() == audience_key, 'wrong_peer_audience')
    sign.verify(base64.b64decode(signed['signature'], validate=True), canonical(m))
    return m


class _BoundedHTTP(httpx.AsyncBaseTransport):
    def __init__(self, inner):
        self.inner = inner

    async def handle_async_request(self, request):
        response = await self.inner.handle_async_request(request)
        data = bytearray()
        try:
            require(response.headers.get('Content-Encoding', 'identity') == 'identity', 'encoded_peer_response')
            async for chunk in response.aiter_raw():
                require(len(data) + len(chunk) <= MAX_HTTP, 'peer_response_limit')
                data.extend(chunk)
            return httpx.Response(response.status_code, headers=response.headers, content=bytes(data))
        finally:
            await response.aclose()

    async def aclose(self):
        await self.inner.aclose()


async def call_mcp(endpoint, operation, packet, *, transport=None):
    """Run one sealed peer tool call with SDK initialization, strict TLS and no redirects or environment proxies."""
    require(operation in OPERATIONS and endpoint.startswith('https://'), 'invalid_peer_operation')
    transport = transport or httpx.AsyncHTTPTransport(verify=True, trust_env=False, retries=0)
    async with asyncio.timeout(25), httpx.AsyncClient(transport=_BoundedHTTP(transport), trust_env=False,
            headers={'Accept-Encoding': 'identity'}, follow_redirects=False, timeout=20) as client:
        async with streamable_http_client(endpoint, http_client=client) as (read, write, _):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=22)) as session:
                await session.initialize()
                result = await session.call_tool(operation, {'packet': packet})
    require(not result.isError and len(result.content) == 1 and result.content[0].type == 'text'
            and len(result.content[0].text) <= MAX_PACKET, 'peer_unavailable')
    return result.content[0].text
