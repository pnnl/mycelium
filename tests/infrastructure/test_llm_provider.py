"""Test contract: core_utils picks the LLM provider from OPAL_LLM_PROVIDER and sends Anthropic API requests with Anthropic API model names.

How: set the provider and credential variables with monkeypatch, then check the
client _get_client builds, what llm_available reports, and the model name a
stubbed client receives from _create_unbudgeted_message. Check that request
capture observes the translated request and a denied input prevents SDK dispatch.
Out of scope: a real request to either provider; the regression-tier
connection tests make those.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from anthropic import Anthropic, AnthropicBedrock

from opal import core_utils

pytestmark = pytest.mark.gate


@pytest.fixture(autouse=True)
def _no_credentials(monkeypatch):
    for name in ("OPAL_LLM_PROVIDER", "ANTHROPIC_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)


class _RecordingMessages:
    def __init__(self):
        self.requests = []

    def create(self, **request):
        self.requests.append(deepcopy(request))
        return "response"


class _FakeBedrockClient:
    def __init__(self):
        self.messages = _RecordingMessages()


def test_bedrock_stays_the_default(monkeypatch):
    """With OPAL_LLM_PROVIDER unset, a Bedrock bearer token gives a Bedrock
    client, so existing deployments keep working unchanged."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")

    assert isinstance(core_utils._get_client(), AnthropicBedrock)


def test_anthropic_provider_uses_the_api_key(monkeypatch):
    """OPAL_LLM_PROVIDER=anthropic with ANTHROPIC_API_KEY set gives an Anthropic
    API client, and llm_available reports credentials present without
    consulting the Bedrock-only bearer-token rule."""
    monkeypatch.setenv("OPAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(core_utils, "_require_bearer_token", lambda: True)

    assert isinstance(core_utils._get_client(), Anthropic)
    assert core_utils.llm_available()


def test_anthropic_provider_without_a_key_fails_clearly(monkeypatch):
    """OPAL_LLM_PROVIDER=anthropic without ANTHROPIC_API_KEY raises an error naming
    the missing variable, and llm_available reports no credentials."""
    monkeypatch.setenv("OPAL_LLM_PROVIDER", "anthropic")

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        core_utils._get_client()
    assert not core_utils.llm_available()


def test_unknown_provider_is_refused(monkeypatch):
    """A misspelled provider raises instead of silently falling back to Bedrock."""
    monkeypatch.setenv("OPAL_LLM_PROVIDER", "anthropc")

    with pytest.raises(RuntimeError, match="OPAL_LLM_PROVIDER"):
        core_utils._get_client()


@pytest.mark.parametrize(
    ("variables", "configured"),
    [
        ({"OPAL_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test-key"}, True),
        ({"OPAL_LLM_PROVIDER": "anthropic", "AWS_BEARER_TOKEN_BEDROCK": "test-token"}, False),
        ({"AWS_BEARER_TOKEN_BEDROCK": "test-token"}, True),
        ({"ANTHROPIC_API_KEY": "test-key"}, False),
    ],
)
def test_credentials_check_follows_the_provider(monkeypatch, variables, configured):
    """Each parametrized case sets some variables and says whether live tests
    and the probe runner should treat credentials as present: an API key counts
    only when the provider is anthropic, and a Bedrock token only when it is
    bedrock (the default). No AWS profile is set, so the profile path is not
    taken."""
    monkeypatch.setattr(core_utils, "_BEDROCK_PROFILE", None)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    assert core_utils.llm_credentials_configured() is configured


@pytest.mark.parametrize(
    ("bedrock_id", "api_name"),
    [
        ("us.anthropic.claude-opus-5-5", "claude-opus-5-5"),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5-20251001"),
        ("global.anthropic.claude-fable-5-1", "claude-fable-5-1"),
        ("claude-opus-5-5", "claude-opus-5-5"),
    ],
)
def test_anthropic_requests_use_api_model_names(bedrock_id, api_name):
    """Each parametrized pair is a model id as the code and configs write it and
    the name the Anthropic API expects; a request through an Anthropic client
    carries the API name."""
    client = Anthropic(api_key="test-key")
    recorder = _RecordingMessages()
    client.messages = recorder

    core_utils._create_unbudgeted_message(client, model=bedrock_id, max_tokens=1, messages=[])

    assert recorder.requests[0]["model"] == api_name


def test_bedrock_requests_keep_bedrock_model_ids():
    """A request through any other client, such as Bedrock, keeps the model id
    exactly as given."""
    client = _FakeBedrockClient()

    core_utils._create_unbudgeted_message(client, model="us.anthropic.claude-opus-5-5", max_tokens=1, messages=[])

    assert client.messages.requests[0]["model"] == "us.anthropic.claude-opus-5-5"


def test_request_capture_observes_the_translated_api_request():
    """The authoring observer sees the same API model and request body that the
    stubbed SDK receives, both equal to what the caller asked for, and the
    caller's original request, its nested messages included, stays unchanged.
    Each is copied when it is seen, so a later edit in place cannot hide."""
    from opal.distributed.release_basis import observe_requests

    client = Anthropic(api_key="test-key")
    client.messages = _RecordingMessages()
    question = {"role": "user", "content": [{"type": "text", "text": "Which strain grew fastest?"}]}
    request = dict(model="us.anthropic.claude-opus-5-5", max_tokens=1, messages=[question])
    asked = deepcopy(request)
    observed = []

    with observe_requests(lambda seen: observed.append(deepcopy(seen))):
        core_utils._create_unbudgeted_message(client, **request)

    assert observed == client.messages.requests == [{**asked, "model": "claude-opus-5-5"}]
    assert request == asked


def test_denied_federation_input_prevents_provider_dispatch(monkeypatch):
    """A failed last-moment federation input check raises before the stubbed
    SDK receives any request, including when provider support is installed."""
    from opal.distributed import federation_readers

    client = _FakeBedrockClient()

    def denied():
        raise PermissionError("Input authorization changed")

    monkeypatch.setattr(federation_readers, "recheck_provider_inputs", denied)

    with pytest.raises(PermissionError, match="Input authorization changed"):
        core_utils._create_unbudgeted_message(client, model="us.anthropic.claude-opus-5-5", max_tokens=1, messages=[])

    assert client.messages.requests == []
