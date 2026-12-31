"""Verify operator call disposition and generation fingerprints.

Inject an SDK response and inspect the actual request boundary and attempt log.
Live scientific generation and delivery are covered by the pilot regression.
"""
import hashlib
import json
from types import SimpleNamespace

import pytest

from opal import core_utils
from opal.optimization.impact_live_calls import ImpactCalls, RELEASE_MODEL

pytestmark = pytest.mark.gate


@pytest.mark.parametrize(("stop", "text", "result", "diagnostic"), [
    ("refusal", '{"accepted": true}', "refusal", "Bedrock refused the request"),
    ("end_turn", "   ", "empty_generation", "LLM returned empty text"),
])
def test_operator_refusal_or_empty_is_terminal(monkeypatch, stop, text, result, diagnostic):
    """A refused or empty SDK reply must fail the first attempt and retain its model and the hash of the exact
    request the SDK received, encoded as compact JSON with sorted keys."""
    response = SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)], usage={})
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return response

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(core_utils, "_get_client", lambda: client)
    monkeypatch.setattr(core_utils, "_BEDROCK_MODEL", RELEASE_MODEL)
    calls = ImpactCalls()
    with pytest.raises(core_utils.LLMRefusalError, match=diagnostic):
        calls("Evaluate the example.", {"type": "object"}, "thread_batch_synthesis")
    attempt, = calls.attempts
    request, = attempt["requests"]
    sent_request, = sent
    sent_bytes = json.dumps(sent_request, sort_keys=True, separators=(",", ":")).encode()
    assert "Evaluate the example." in sent_bytes.decode()
    assert attempt["result"] == result and request["model"] == RELEASE_MODEL
    assert request["input_sha256"] == hashlib.sha256(sent_bytes).hexdigest()


def test_unicode_generation_has_one_current_proof_and_a_verifiable_legacy_proof(monkeypatch):
    """An SDK reply containing × is receipted by the hash of its compact, key-sorted UTF-8 JSON, written out here by
    hand, which the publication proof must match. Its original escaped proof is recovered only for those same bytes."""
    from opal.optimization.impact_discovery import generation_proof
    from opal.optimization.impact_replay import _matches_generation

    stage = "thread_batch_synthesis"
    response = SimpleNamespace(stop_reason="end_turn", usage={},
        content=[SimpleNamespace(type="text", text='{"measure": "slope", "comparison": "treatment × time"}')])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: response))
    monkeypatch.setattr(core_utils, "_get_client", lambda: client)
    monkeypatch.setattr(core_utils, "_BEDROCK_MODEL", RELEASE_MODEL)
    calls = ImpactCalls()
    generated = calls("Describe the comparison.", {"type": "object"}, stage)
    observed, = calls.attempts
    proof = generation_proof(calls, stage, generated)
    current = hashlib.sha256('{"comparison":"treatment × time","measure":"slope"}'.encode("utf-8")).hexdigest()
    legacy = hashlib.sha256(json.dumps(generated, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert proof["generation_sha256"] == observed["output_sha256"] == current != legacy
    assert _matches_generation(legacy, observed)
    assert not _matches_generation(legacy, dict(observed, generation={"comparison": "different"}))
