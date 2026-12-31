"""Test contract: Claude Fable 5 is reachable through the native Bedrock runtime
Messages API.

How: when ``AWS_BEARER_TOKEN_BEDROCK`` is set, the test builds the Anthropic
Bedrock client for ``us-east-1``, calls the US geo inference profile
``us.anthropic.claude-fable-5`` with a tiny prompt, and passes only when a
non-empty text block comes back containing the requested smoke-test phrase.
Out of scope: OPAL's ``core_utils`` routing, reasoning quality, quota sizing,
and the account's ``provider_data_share`` data-retention opt-in, which Fable 5
requires before it will answer — the test surfaces a clear failure if it is
still unset rather than configuring it.
"""

from __future__ import annotations

import os

import pytest


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(
        "AWS_BEARER_TOKEN_BEDROCK" not in os.environ,
        reason="AWS_BEARER_TOKEN_BEDROCK not set; Fable 5 requires Bedrock API-key auth.",
    ),
]


FABLE_REGION = "us-east-1"
FABLE_MODEL = "us.anthropic.claude-fable-5"
EXPECTED_PHRASE = "fable-bedrock-ok"


def _create_fable_client():
    from anthropic import AnthropicBedrock

    return AnthropicBedrock(aws_region=FABLE_REGION)


def _first_text_block(message) -> str:
    for block in message.content:
        if getattr(block, "type", "") != "text":
            continue
        text = getattr(block, "text", "")
        if text.strip():
            return text.strip()

    block_types = [getattr(block, "type", type(block).__name__) for block in message.content]
    pytest.fail(f"Fable 5 returned no usable text block. Block types: {block_types}")


def _create_smoke_message(client):
    try:
        return client.messages.create(
            model=FABLE_MODEL,
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Reply with exactly this text and nothing else: "
                        f"{EXPECTED_PHRASE}"
                    ),
                }
            ],
        )
    except Exception as exc:
        name = exc.__class__.__name__
        if name == "NotFoundError":
            pytest.fail(
                f"Bedrock did not resolve {FABLE_MODEL} in {FABLE_REGION}. "
                "Verify Fable 5 availability and the geo inference profile id. "
                f"Raw error: {exc}"
            )
        if name == "BadRequestError" and "data retention" in str(exc).lower():
            pytest.fail(
                "Fable 5 is reachable but blocked by data-retention policy. Set the "
                "account to provider_data_share via bedrock:PutAccountDataRetention. "
                f"Raw error: {exc}"
            )
        raise


def test_fable_5_messages_api_returns_text():
    """Call Fable 5 through the native Bedrock runtime and pass when it echoes the requested phrase."""
    client = _create_fable_client()
    message = _create_smoke_message(client)

    text = _first_text_block(message)
    print(f"Fable 5 smoke response: {text}")
    assert EXPECTED_PHRASE in text.lower()
