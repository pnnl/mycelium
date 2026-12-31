"""Keep a bounded, evidence-linked working account beside the original task.

The model proposes updates in ordinary response text at checkpoints, without a
second planning call. Deterministic validation checks pointers, not scientific
truth. Previous qualifications remain in the transcript and notebook unchanged.
Start with WorkingContext; summaries never replace source tool results.
"""

from dataclasses import dataclass, field
import json
import re

from opal.core_utils import _tool_result_is_error


_ACCOUNT = '''Reconsider the next decision against the original task. Emit a concise
<working_context>{"established":[{"claim":"...","evidence":["step_001"]}],
"unresolved":["dependencies, contradictions, provisional interpretations"],
"next_decision":"what to do and which requested deliverable it advances",
"source_decisions":[{"entry_id":"...","decision":"input, method or interpretation changed"}]}</working_context>
then continue with tools. This account is a
proposal, not independent validation. Retrieval and tool narration do not prove
a claim. Read source qualifications when they matter. '''
CHECKPOINT = _ACCOUNT + '''Could prior work answer
the emerging question? If so use discover/get_network_context and read_entries
with that specific dependency; otherwise do the necessary analysis. Do not repeat
an unchanged query. Preserve uncertainty and the original task restrictions.'''
_SCOPED_CHECKPOINT = _ACCOUNT + '''Use only the tools supplied for this task.
Identify any missing prerequisites and preserve uncertainty.'''


@dataclass
class WorkingContext:
    account: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    seen_queries: set = field(default_factory=set)
    since_checkpoint: int = 0
    trigger: str = 'initial task perspective'
    scoped_tools: bool = False

    def observe(self, call):
        reference = f'step_{len(self.evidence) + 1:03d}'
        failed = bool(call.get('is_malformed')) or _tool_result_is_error(call['result'])
        self.evidence[reference] = dict(tool=call['name'], succeeded=not failed)
        self.since_checkpoint += 1
        if failed:
            self.trigger = 'failed prerequisite or unproductive action'
        elif self.since_checkpoint >= 3:
            self.trigger = 'review progress after three actions'

    def accept(self, text):
        match = re.search(r'<working_context>(.*?)</working_context>', text, re.S)
        if not match:
            return
        raw = match.group(1)
        try:
            if len(raw.encode()) > 6000:
                raise ValueError('Account exceeds 6000 bytes')
            account = json.loads(raw)
            self._validate(account)
        except (ValueError, TypeError, KeyError) as error:
            self.history.append(dict(status='rejected', reason=str(error)))
            return
        self.account = account
        self.history.append(dict(status='model_proposed', account=account))

    def _validate(self, account):
        if not isinstance(account, dict) or set(account) != {'established', 'unresolved', 'next_decision', 'source_decisions'}:
            raise ValueError('Account needs established, unresolved, next_decision, source_decisions')
        if not isinstance(account['next_decision'], str) or not account['next_decision'].strip():
            raise ValueError('Name the next decision')
        if not isinstance(account['unresolved'], list) or not all(isinstance(item, str) for item in account['unresolved']):
            raise ValueError('Unresolved questions must be strings')
        if not isinstance(account['established'], list) or not isinstance(account['source_decisions'], list):
            raise ValueError('Claims and source decisions must be lists')
        for claim in account['established']:
            if not isinstance(claim, dict) or not isinstance(claim.get('claim'), str):
                raise ValueError('Each claim needs text')
            refs = claim.get('evidence')
            if not isinstance(refs, list) or not refs:
                raise ValueError('Established claims need tool-output pointers')
            for ref in refs:
                if not isinstance(ref, str) or not self.evidence.get(ref, {}).get('succeeded'):
                    raise ValueError('Evidence pointer must identify a successful tool result')
        for decision in account['source_decisions']:
            if not isinstance(decision, dict) or not all(isinstance(decision.get(key), str) for key in ('entry_id', 'decision')):
                raise ValueError('Source decisions need an entry ID and decision')

    def prompt(self, remaining):
        if not self.trigger:
            return None
        recent_evidence = {}
        for reference in list(self.evidence)[-12:]:
            recent_evidence[reference] = dict(self.evidence[reference])
        prompt = dict(trigger=self.trigger, remaining=remaining, working_account=self.account,
                      evidence_pointers=recent_evidence,
                      earlier_evidence='Earlier steps remain in the original transcript and notebook.',
                      account_status='model proposed; inspect sources')
        self.history.append(dict(status='checkpoint', **prompt))
        self.trigger = ''
        self.since_checkpoint = 0
        instruction = _SCOPED_CHECKPOINT if self.scoped_tools else CHECKPOINT
        return instruction + '\n' + json.dumps(prompt)

    def duplicate_query(self, name, arguments):
        if name not in {'discover', 'get_network_context'}:
            return False
        key = (name, ' '.join(str(arguments.get('task', '')).casefold().split()))
        duplicate = key in self.seen_queries
        self.seen_queries.add(key)
        return duplicate


def decision_messages(messages, maximum_result_bytes=12000):
    """Build previews from original outputs; preserve the canonical transcript and native image blocks."""
    rendered = []
    step = 0
    for message in messages:
        if 'tool_calls' not in message:
            rendered.append(message)
            continue
        calls = []
        for call in message['tool_calls']:
            step += 1
            preview = dict(call)
            result = call.get('result')
            if isinstance(result, str) and len(result.encode()) > maximum_result_bytes:
                preview['result'] = _result_preview(result, step)
            calls.append(preview)
        rendered.append({**message, 'tool_calls': calls})
    return rendered


def _result_preview(result, step):
    encoded = result.encode()
    return json.dumps(dict(
        status='preview_only', evidence_ref=f'step_{step:03d}', original_bytes=len(encoded),
        notice='Output omitted in the middle. This preview cannot establish complete coverage or absence. '
               'The complete output is retained in the audit notebook. Repeat the original tool with a narrower '
               'request, or use existing source-reading tools, before relying on omitted details or qualifications.',
        beginning=encoded[:4000].decode(errors='replace'), ending=encoded[-2000:].decode(errors='replace')))
