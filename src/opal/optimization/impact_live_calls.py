"""Record the effective model and disposition of each scientific demo inference.

The operator runner installs the observer used at the Bedrock SDK boundary. It
records request hashes without storing prompt text and fails closed on a model
mismatch, a missing SDK call, or a failed generation. Pass an ImpactCalls
instance as the completion function for Pollinate and Germinate.
"""
from datetime import datetime, timezone
import hashlib
import json
import time

from opal.core_utils import LLMRefusalError
from opal.networking.pollinate import _complete_pollinate_structured, _EFFORT
from opal.distributed.release_basis import observe_requests

RELEASE_MODEL = "us.anthropic.claude-opus-5-5"


class ImpactCalls:
    def __init__(self):
        self.attempts = []
        self._generated = set()

    def verified_output(self, stage, response):
        return (stage, generation_digest(response)) in self._generated

    def __call__(self, prompt, schema, stage):
        attempt = {"stage": stage, "started_at": datetime.now(timezone.utc).isoformat(),
                   "attempt": 1 + sum(a["stage"] == stage for a in self.attempts), "requests": [], "result": "started"}
        self.attempts.append(attempt)
        start = time.monotonic()

        def capture(request):
            model = request["model"]
            encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
            attempt["requests"].append({"model": model, "input_sha256": hashlib.sha256(encoded).hexdigest()})
            if model != RELEASE_MODEL:
                raise ValueError("The operator request resolved to a different release model.")

        try:
            with observe_requests(capture):
                output = _complete_pollinate_structured(stage, prompt, schema=schema, reasoning_effort=_EFFORT.get())
            if len(attempt["requests"]) != 1 or not output:
                raise ValueError("The operator needs one observed request and a nonempty structured generation.")
            attempt["generation"] = json.loads(json.dumps(output))
            attempt["output_sha256"] = generation_digest(output)
            self._generated.add((stage, attempt["output_sha256"]))
            attempt["result"] = "generated"
            return output
        except LLMRefusalError as exc:
            attempt["result"] = "refusal" if exc.stop_reason == "refusal" else "empty_generation"
            raise
        except Exception as exc:
            attempt["result"] = type(exc).__name__
            raise
        finally:
            attempt["elapsed_seconds"] = round(time.monotonic() - start, 3)


def generation_digest(value):
    """Hash the UTF-8 JSON generation identically for SDK receipts, scientific publications and replay."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def verified_output(complete, stage, response):
    """Check that this completion instance observed the SDK request that produced these bytes."""
    return type(complete) is ImpactCalls and complete.verified_output(stage, response)
