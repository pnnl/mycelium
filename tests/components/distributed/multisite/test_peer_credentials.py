"""Test contract: approved peer inference names the credential actually used by its SDK client.

How: call the peer generator and real LLM request/usage helpers with a scripted
SDK client, nested inside a different workspace credential scope.
Out of scope: provider connectivity, answer quality and approval admission.
"""

import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from opal import core_utils, llm_credentials
from opal.distributed.federation_exchange import _generate


pytestmark = pytest.mark.gate


@pytest.fixture
def peer_call(tmp_path, monkeypatch):
    credential = tmp_path / 'peer-bedrock-source.json'
    credential.write_text(json.dumps({'workspace': 'source', 'token': 'peer-token'}))
    credential.chmod(0o600)
    monkeypatch.setenv('CREDENTIALS_DIRECTORY', str(tmp_path))
    monkeypatch.setattr(core_utils, '_usage_ledger_path_cache', tmp_path / 'usage.jsonl')
    inputs = dict(mode='model', credential_owner='source', region='us-east-1',
                  endpoint='https://bedrock-runtime.us-east-1.amazonaws.com',
                  max_output_tokens=800, model='approved-model', author='owner',
                  edition=['registry', 'org', 'source', 'method', 'a' * 64], inputs={'question': 'Why?'})
    outer_key = llm_credentials.WorkspaceLLM('source', 'bedrock', 'workspace-key', 'us-east-1', 'outer-token')
    return SimpleNamespace(inputs=inputs, outer=llm_credentials.LLMScope('source', outer_key),
                           ledger=tmp_path / 'usage.jsonl')


def test_peer_usage_records_the_signed_client_credential(peer_call, monkeypatch):
    """One scripted peer request charges its five input and seven output tokens once, to the peer credential alone, and
    restores the outer workspace scope."""
    configurations, requests = [], []
    response = SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='{"text":"Answer","limitation":"Bounded"}')],
                               usage=SimpleNamespace(input_tokens=5, output_tokens=7))
    def respond(**request):
        requests.append(request)
        return response
    def client(**configuration):
        configurations.append(configuration)
        return SimpleNamespace(messages=SimpleNamespace(create=respond))
    monkeypatch.setattr(anthropic, 'AnthropicBedrock', client)

    with llm_credentials.bind(peer_call.outer), core_utils.llm_usage_context(workspace_id='source', credential='workspace-key'):
        answer = _generate(peer_call.inputs)
        restored = llm_credentials.current_scope()
    rows = [json.loads(line) for line in peer_call.ledger.read_text().splitlines()]
    charges = [(row['workspace_id'], row['credential'], row['input_tokens'], row['output_tokens']) for row in rows]

    assert answer['text'] == 'Answer' and restored is peer_call.outer
    assert configurations[0]['api_key'] == 'peer-token' and configurations[0]['base_url'] == peer_call.inputs['endpoint']
    assert [request['model'] for request in requests] == ['approved-model'] and len(configurations) == 1
    assert charges == [('source', 'peer-bedrock-source', 5, 7)]


def test_peer_provider_rejection_names_the_peer_credential(peer_call, monkeypatch):
    """A scripted authentication failure names the peer key, exposes no value, and restores outer scope."""
    def refuse(**request):
        response = httpx.Response(401, request=httpx.Request('POST', peer_call.inputs['endpoint']))
        raise anthropic.AuthenticationError('Rejected', response=response, body={'error': 'Rejected'})
    monkeypatch.setattr(anthropic, 'AnthropicBedrock', lambda **configuration: SimpleNamespace(messages=SimpleNamespace(create=refuse)))

    with llm_credentials.bind(peer_call.outer), core_utils.llm_usage_context(workspace_id='source', credential='workspace-key'):
        with pytest.raises(anthropic.AuthenticationError) as failure:
            _generate(peer_call.inputs)
        restored = llm_credentials.current_scope()

    assert 'peer-bedrock-source' in str(failure.value) and 'workspace-key' not in str(failure.value)
    assert 'peer-token' not in str(failure.value) and 'outer-token' not in str(failure.value)
    assert restored is peer_call.outer
