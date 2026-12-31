"""Run investigator turns with checkpoints and a bounded finishing phase.

Reuse production Anthropic conversion, signed-block replay, malformed-tool
handling, image results, logging and usage conventions. Checkpoints occupy the
next normal turn; the last two turns retain tools for validation and publication.
Start with run_loop. The loop reuses the core provider transport and tool-result contracts.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time

from opal import core_utils as core
from opal.agentic_analysis.investigation_budget import BudgetExhausted
from opal.agentic_analysis.investigation_context import decision_messages


FINISH = '''The finishing phase has begun within the original budget. Use remaining
tools to validate and persist the supported report now. Do not launch a new
investigation. Use store_write(entry_type="finding") with metadata_json including
"outcome": {"resolution": "complete|partial|blocked", "remaining_work": ["..."]}.
Complete means all requested deliverables are fulfilled; partial means useful
unfinished work; blocked means an evidenced missing prerequisite, which must be
named in remaining_work. Include evidence pointers, material qualifications and
actually used entry IDs in derived_from. A saved report is not proof of correctness.
If no defensible report exists, say so; do not fabricate a successful finding.'''


@dataclass
class LoopResult:
    answer: str = ''
    stop_reason: str = 'iteration_budget'
    refusal: dict | None = None  # core.refusal_details of the refused turn, when it refused


def run_loop(*, system_prompt, messages, tools, tool_executor, budget, max_iterations,
             reasoning_effort, tool_log_path=None, working=None, verbose=False, completion_policy=True):
    """Mutate the normalized production transcript; never extend the allocated calls."""
    client = core._get_client()
    definitions = core._tools_to_anthropic(tools)
    known = {definition['name'] for definition in definitions}
    result = LoopResult()
    finishing = False
    wrote_report = False
    malformed_streak = 0
    for iteration in range(max_iterations):
        reserve_due = completion_policy and (iteration >= max_iterations - budget.limits.finish_calls or budget.finishing_due())
        if reserve_due and not finishing:
            messages.append(dict(role='user', content=FINISH))
            finishing = True
        budget.phase = 'finishing' if finishing else 'execution'
        if working is not None and not finishing:
            checkpoint = working.prompt(budget.remaining())
            if checkpoint:
                messages.append(dict(role='user', content=checkpoint))
        try:
            model_messages = decision_messages(messages) if working is not None else messages
            response = _request(client, system_prompt, model_messages, definitions, budget, reasoning_effort)
        except BudgetExhausted:
            if completion_policy and not finishing:
                messages.append(dict(role='user', content=FINISH))
                finishing = True
                continue
            result.stop_reason = 'resource_budget'
            break
        text = '\n'.join(block.text for block in response.content if block.type == 'text')
        if working is not None:
            working.accept(text)
        blocks = [block for block in response.content if block.type == 'tool_use']
        if not blocks:
            messages.append(dict(role='assistant', content=text))
            result.answer = text
            result.refusal = core.refusal_details(response)
            if result.refusal is not None:
                core.log_refusal('adaptive_investigator', budget.investigator_model, result.refusal)
            if wrote_report or not completion_policy:
                result.stop_reason = 'report_returned'
                break
            if result.refusal is not None:
                result.stop_reason = 'model_refusal'
                break
            messages.append(dict(role='user', content=FINISH))
            finishing = True
            continue
        calls = _execute_response(response, blocks, known, messages, tool_executor, working,
                                  budget, iteration, tool_log_path)
        messages.append(dict(role='assistant', tool_calls=calls,
                             content_blocks=core._sanitize_assistant_blocks_for_replay(
                                 core._capture_assistant_blocks(response.content), known)))
        wrote_report = wrote_report or _has_report(calls)
        if text:
            result.answer = text
        malformed_streak = malformed_streak + 1 if all(call.get('is_malformed') for call in calls) else 0
        if malformed_streak > core._MAX_MALFORMED_TOOL_RETRIES:
            result.stop_reason = 'malformed_tools'
            break
        if verbose:
            print(json.dumps(dict(iteration=iteration, phase=budget.phase,
                                  tools=[call['name'] for call in calls], remaining=budget.remaining())), flush=True)
    return result


def _request(client, system, messages, definitions, budget, effort):
    started = time.monotonic()
    budget.investigator_request = True
    try:
        response = core._create_message(client, model=budget.investigator_model or core._BEDROCK_MODEL,
                                        max_tokens=budget.limits.output_tokens, system=system,
                                        messages=core._build_api_messages(messages), tools=definitions,
                                        tool_choice={'type': 'auto'}, **core._thinking_kwargs(effort))
    finally:
        budget.investigator_request = False
    core._increment_api_call_counter()
    core._record_call_usage(response.usage, effort, 'adaptive_investigator',
                            model=budget.investigator_model or core._BEDROCK_MODEL,
                            duration_ms=int((time.monotonic() - started) * 1000),
                            max_output_tokens=budget.limits.output_tokens)
    core._raise_if_output_truncated(response)
    return response


def _execute_response(response, blocks, known, messages, executor, working, budget, iteration, log_path):
    calls = []
    user_text = core._most_recent_user_text(messages)
    thinking = '\n'.join(block.thinking for block in response.content if block.type == 'thinking')
    for block in blocks:
        diagnostic = core._diagnose_tool_use_block(block, known, stop_reason=response.stop_reason,
                      iteration=iteration, user_message_text=user_text, tool_log_path=log_path,
                      model=budget.investigator_model or core._BEDROCK_MODEL)
        call = dict(name=block.name, arguments=block.input, id=block.id,
                    user_message=user_text, thinking_text=thinking)
        started = time.monotonic()
        if diagnostic:
            call.update(is_malformed=True, result=core._format_malformed_tool_result(block.name, known))
        elif budget.remaining()['seconds'] <= 0:
            call['result'] = json.dumps(dict(error='Task deadline reached before tool execution'))
        elif working is not None and working.duplicate_query(block.name, block.input):
            call['result'] = json.dumps(dict(error='Unchanged retrieval already attempted; inspect the prior response or revise the question'))
        else:
            call['result'] = executor(block.name, block.input)
        if working is not None:
            working.observe(call)
        calls.append(call)
        if log_path is not None:
            core._append_tool_log(path=Path(log_path), tool_name=block.name, arguments=block.input,
                                  result=core.redact_image_bytes_for_log(call['result']),
                                  duration_ms=int((time.monotonic() - started) * 1000),
                                  user_message=user_text, thinking_text=thinking, iteration=iteration)
    return calls


def _has_report(calls):
    for call in calls:
        if call['name'] != 'store_write':
            continue
        try:
            if json.loads(call['result']).get('entry_id'):
                return True
        except (ValueError, TypeError):
            pass
    return False
