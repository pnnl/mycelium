"""Test contract: check_llm loads .env without overriding the environment and explains provider failures in plain words.

How: write a temporary .env and read it back through load_env_file, and build
the SDK's own error objects with stub HTTP responses for explain_failure.
Out of scope: the live request, which spends real tokens and runs only when an
owner runs the script.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anthropic
import httpx
import pytest

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from check_llm import explain_failure, load_env_file, provider_host  # noqa: E402


def _status_error(cls, status: int, message: str = "provider message"):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(message, response=httpx.Response(status, request=request), body=None)


def test_env_file_fills_gaps_but_never_overrides(tmp_path, monkeypatch):
    """A variable already in the environment keeps its value; the file's other
    lines, including export-prefixed and quoted ones, are set, and comments are
    skipped, even one that holds an assignment."""
    monkeypatch.setenv("OPAL_LLM_PROVIDER", "bedrock")
    for name in ("CHECK_LLM_TEST_A", "CHECK_LLM_TEST_B"):
        monkeypatch.setenv(name, "")  # registers the name, so monkeypatch removes what the file sets
        monkeypatch.delenv(name)
    env = tmp_path / ".env"
    env.write_text('# comment\n#CHECK_LLM_TEST_C=off\nOPAL_LLM_PROVIDER=anthropic\nexport CHECK_LLM_TEST_A="quoted"\nCHECK_LLM_TEST_B=plain\n')

    loaded = load_env_file(env)

    assert sorted(loaded) == ["CHECK_LLM_TEST_A", "CHECK_LLM_TEST_B"]
    assert os.environ["OPAL_LLM_PROVIDER"] == "bedrock"
    assert os.environ["CHECK_LLM_TEST_A"] == "quoted"
    assert os.environ["CHECK_LLM_TEST_B"] == "plain"


def test_provider_host_follows_the_provider():
    """The Anthropic API has one host; Bedrock's runtime host carries the region."""
    assert provider_host("anthropic", "us-east-1") == "api.anthropic.com"
    assert provider_host("bedrock", "us-west-2") == "bedrock-runtime.us-west-2.amazonaws.com"


@pytest.mark.parametrize(
    ("error", "provider", "phrase"),
    [
        (_status_error(anthropic.AuthenticationError, 401), "anthropic", "Credential rejected"),
        (_status_error(anthropic.PermissionDeniedError, 403), "bedrock", "not enabled in this region"),
        (
            _status_error(anthropic.PermissionDeniedError, 403, "Invalid API Key format: Must start with pre-defined prefix"),
            "bedrock",
            "Credential rejected",
        ),
        (_status_error(anthropic.NotFoundError, 404), "anthropic", "Model not found"),
        (_status_error(anthropic.BadRequestError, 400), "anthropic", "Request refused"),
        (RuntimeError("OPAL_LLM_PROVIDER is anthropic but ANTHROPIC_API_KEY is not set."), "anthropic", "ANTHROPIC_API_KEY"),
        (anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com")), "anthropic", "Network"),
    ],
)
def test_failures_are_explained_by_cause(error, provider, phrase):
    """Each parametrized case pairs a failure the SDK or the client setup raises
    with a phrase the explanation must contain, so an owner sees the cause
    (credential, permission, model, request, configuration, network) rather
    than a stack trace. Bedrock answers a malformed token with 403, so that
    case must still read as a rejected credential."""
    assert phrase in explain_failure(error, provider)
