"""Bound Bedrock requests within one investigation execution context.

Intercept the existing request boundary so retrieval and nested specialists cannot
escape accounting through their own usage collectors. Admission uses serialized
UTF-8 bytes as a conservative input-token upper bound plus requested output tokens.
Use Budget and request_budget. Context-local admission keeps concurrent workspaces
independent; nested synchronous selectors and specialists share the task allocation.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import time

from opal import core_utils as core


class BudgetExhausted(RuntimeError):
    """No request may start within the remaining allocation."""


@dataclass(frozen=True)
class Limits:
    model_calls: int = 36
    tokens: int = 8_000_000
    seconds: float = 1200
    finish_calls: int = 2
    finish_tokens: int = 500_000
    finish_seconds: float = 120
    output_tokens: int = core.MAX_MODEL_OUTPUT_TOKENS

    def __post_init__(self):
        if not 0 <= self.finish_calls < self.model_calls:
            raise ValueError('Finishing calls must fit inside total calls')
        if not 0 <= self.finish_tokens < self.tokens:
            raise ValueError('Finishing tokens must fit inside total tokens')
        if not 0 <= self.finish_seconds < self.seconds or self.output_tokens < 1:
            raise ValueError('Invalid time or output allocation')


@dataclass
class Budget:
    limits: Limits = field(default_factory=Limits)
    calls: list = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    phase: str = 'initial_context'
    investigator_request: bool = False
    investigator_model: str | None = None
    investigator_system: str | None = None
    reserve_enabled: bool = True
    charged_tokens: int = 0

    def remaining(self):
        return dict(model_calls=self.limits.model_calls - len(self.calls),
                    tokens=self.limits.tokens - self.charged_tokens,
                    seconds=max(0, self.limits.seconds - (time.monotonic() - self.started)))

    def finishing_due(self):
        left = self.remaining()
        return (left['model_calls'] <= self.limits.finish_calls
                or left['tokens'] <= self.limits.finish_tokens
                or left['seconds'] <= self.limits.finish_seconds)

    def request(self, original, client, **request):
        is_investigator = self.investigator_request or (self.investigator_system is not None and request.get('system') == self.investigator_system)
        if is_investigator and self.investigator_model:
            request['model'] = self.investigator_model
        request['max_tokens'] = min(request['max_tokens'], self.limits.output_tokens)
        # Charging the maximum also on provider failure avoids free failed calls.
        input_bound = len(json.dumps(request, ensure_ascii=False).encode())
        charge = input_bound + request['max_tokens']
        self._admit(charge)
        record = dict(phase=self.phase, investigator=is_investigator,
                      model=request.get('model'), admission_tokens=charge, status='failed')
        self.calls.append(record)
        self.charged_tokens += charge
        started = time.monotonic()
        try:
            response = original(client, **request)
            usage = response.usage
            record.update(status='returned', input_tokens=core._usage_token_count(usage, 'input_tokens'),
                          output_tokens=core._usage_token_count(usage, 'output_tokens'),
                          cache_read_input_tokens=core._usage_token_count(usage, 'cache_read_input_tokens'),
                          cache_creation_input_tokens=core._usage_token_count(usage, 'cache_creation_input_tokens'))
            return response
        finally:
            record['seconds'] = time.monotonic() - started

    def _admit(self, charge):
        left = self.remaining()
        reserve = self.reserve_enabled and not (self.phase == 'finishing' and self.investigator_request)
        calls_floor = self.limits.finish_calls if reserve else 0
        tokens_floor = self.limits.finish_tokens if reserve else 0
        time_floor = self.limits.finish_seconds if reserve else 0
        if left['model_calls'] <= calls_floor or left['tokens'] - charge < tokens_floor or left['seconds'] <= time_floor:
            raise BudgetExhausted(f'Cannot admit request in {self.phase}; remaining={left}')

    def trace(self):
        return dict(limits=asdict(self.limits), calls=self.calls, remaining=self.remaining(),
                    admission_tokens=self.charged_tokens,
                    time_contract='Deadline checked before requests/tools; in-flight calls may overrun.',
                    token_contract='Conservative request bytes plus maximum output; actual usage reported separately.')


@contextmanager
def request_budget(budget):
    """Bind admission to this execution context without modifying shared functions."""
    if core._REQUEST_BUDGET.get() is not None:
        raise RuntimeError('An investigation budget is already active in this context')
    token = core._REQUEST_BUDGET.set(budget)
    try:
        yield budget
    finally:
        core._REQUEST_BUDGET.reset(token)
