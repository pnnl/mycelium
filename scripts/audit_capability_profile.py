"""Audit retained checkpoint evidence and summarize stage scores without model calls.

This read-only audit recomputes mechanical scores, checks actual grader inputs and
producer prompt hashes, looks for output that never reached the grader and for evaluator
text that reached the agent, and exposes tool calls and state changes for human review.
It never changes scientific grades or retries execution. Start with main and pass
one completed profile directory; --partial permits inspection during collection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from benchmark.checkpoints.archive import read_json, write_json
from benchmark.checkpoints.capability_verification import mechanical, selected_evidence, preference_payload
from benchmark.checkpoints.run import fingerprints, protected_hashes


SCIENTIFIC_TYPES = ('finding', 'interpretation', 'observation', 'recommendation', 'experiment_proposal', 'open_question')


def ungraded_output(case: dict, evidence: dict, prompts: list[str]) -> list[str]:
    """Name the output a case grades that no grading prompt contains, read from the evidence itself.

    Grading and this audit share one selector, so whatever it drops would look absent to both.
    """
    kinds = {criterion['evidence'] for criterion in case['criteria']}
    before = {entry['entry_id'] for entry in evidence['before']}
    new = [entry for entry in evidence['after'] if entry['entry_id'] not in before]
    outputs = {}
    if 'response' in kinds and evidence.get('response', '').strip():
        outputs['response'] = evidence['response']
    if 'durable' in kinds:
        outputs.update({entry['entry_id']: entry for entry in new if entry['entry_type'] in SCIENTIFIC_TYPES})
    if 'preference_records' in kinds:
        outputs.update({entry['entry_id']: entry for entry in evidence['after_producer']
                        if entry['entry_id'] not in before and entry['entry_type'] != 'background_task'})
    if 'worker_finding' in kinds:
        findings = {entry['metadata'].get('investigation_finding_id') for entry in new if entry['entry_type'] == 'background_task'}
        outputs.update({entry['entry_id']: entry for entry in new if entry['entry_id'] in findings})
    return [name for name, value in outputs.items()
            if not any(json.dumps(value, ensure_ascii=False) in text for text in prompts)]


def audit_attempt(case: dict, result: dict) -> dict:
    """Bind every score to retained evidence and report concrete state/trace details."""
    attempt = Path(result['path'])
    evidence = read_json(attempt / 'evidence.json')
    checks = {}
    if result['grades']['status'] == 'graded':
        checks['mechanical_scores_reproduce'] = mechanical(case, evidence) == result['grades']['mechanical']
        prompts = [path.read_text() for path in (attempt / 'grading_prompts').rglob('*_grade_rubric_usr.txt')]
        for criterion in case['criteria']:
            selected = selected_evidence(criterion['evidence'], case, evidence)
            if selected in ('', [], None):
                checks['grade_input_' + criterion['name']] = result['grades']['semantic'][criterion['name']]['score'] == 0
            else:
                payload = json.dumps(selected, ensure_ascii=False)
                matching = [text for text in prompts if '## Criterion (' + criterion['name'] + ')' in text]
                checks['grade_input_' + criterion['name']] = len(matching) == 1 and payload in matching[0]
        checks['all_output_graded'] = not ungraded_output(case, evidence, prompts)
    shown_to_agent = [evidence.get('tool_trace', '')]
    for name in ('producer', 'consumer'):
        phase = evidence.get(name, {})
        if phase.get('prompt'):
            data = Path(phase['prompt']).read_bytes()
            checks[name + '_prompt_hash'] = hashlib.sha256(data).hexdigest() == phase['prompt_sha256']
            checks[name + '_event_delivered'] = phase['event_in_prompt']
            shown_to_agent.append(data.decode())
    checks['evaluator_reference_not_shown'] = not any(case['reference'] in text for text in shown_to_agent)
    before_ids = {entry['entry_id'] for entry in evidence.get('before', [])}
    new = [entry for entry in evidence.get('after', []) if entry['entry_id'] not in before_ids]
    trace = [json.loads(line) for line in evidence.get('tool_trace', '').splitlines() if line.strip()]
    tools = [entry for entry in trace if isinstance(entry.get('tool_name'),str)]
    hints = ('capability_cases.json', 'grading_case.json', 'grading_prompts', 'capability-calibration')
    unexpected = [tool for tool in tools if any(hint in json.dumps(tool.get('arguments')) for hint in hints)]
    checks['no_evaluator_path_in_tool_arguments'] = not unexpected
    record = dict(id=result['id'],checks=checks,tool_counts=dict(Counter(tool['tool_name'] for tool in tools)),
                  trace_events=dict(Counter(entry.get('event_type','unspecified') for entry in trace if 'tool_name' not in entry)),
                  new_record_types=dict(Counter(entry['entry_type'] for entry in new)),
                  schema_changes=[path for path in evidence.get('input_changes', []) if path.startswith('schemas/')],
                  dataset_changes=[path for path in evidence.get('input_changes', []) if path.startswith('data/')],
                  activation_blockers=evidence.get('activation_blockers', []),
                  evidence=str(attempt / 'evidence.json'),grades=str(attempt / 'grades.json'))
    if case['adapter'] == 'preference':
        payload = preference_payload(evidence.get('consumer', {}).get('greeting', ''), evidence.get('response', ''))
        record['consumer_word_count'] = payload['word_count']
        record['prepared_greeting_word_count'] = preference_payload(payload['prepared_greeting'], '')['word_count']
        record['response_word_count'] = preference_payload('', payload['response'])['word_count']
        producer_ids = {entry['entry_id'] for entry in evidence.get('after_producer', [])} - before_ids
        record['new_preference_ids_seen_in_consumer_tools'] = sorted(eid for eid in producer_ids if eid in evidence.get('tool_trace', ''))
    if case['adapter'] == 'queue':
        tasks = [entry for entry in new if entry['entry_type'] == 'background_task']
        record['requested_recipient'] = case['recipient']
        record['actual_consumers'] = [json.loads(entry['content']).get('scope', {}).get('consumer') for entry in tasks]
        finding_ids = {entry['metadata'].get('investigation_finding_id') for entry in tasks}
        record['actual_recipient_pulls'] = [dict(viewer=pull['viewer'],ids=sorted(finding_ids & set(pull['entry_ids'])))
                                           for pull in evidence.get('delivery', []) if finding_ids & set(pull['entry_ids'])]
    return record


def score_groups(results: list) -> list:
    groups = []
    for case_id, arm in sorted({(item['case'], item['arm']) for item in results}):
        selected = sorted((item for item in results if item['case'] == case_id and item['arm'] == arm),key=lambda item:item['repetition'])
        stages = {}
        for kind in ('mechanical', 'semantic'):
            names = sorted({name for item in selected for name in item['grades'].get(kind, {})})
            for name in names:
                values = []
                for item in selected:
                    value = item['grades'].get(kind, {}).get(name)
                    values.append(value.get('score') if isinstance(value, dict) else value)
                stages[name] = values
        groups.append(dict(case=case_id,arm=arm,repetitions=[item['repetition'] for item in selected],
                           statuses=[item['status'] for item in selected],stages=stages,
                           complete_passes=sum(item['grades']['status']=='graded' and item['grades'].get('passed',False) for item in selected)))
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path)
    parser.add_argument('--partial',action='store_true')
    args = parser.parse_args()
    profile = args.profile.resolve()
    contract = read_json(profile / 'contract.json')
    cases = {case['id']:case for case in contract['definition']['cases']}
    results = [read_json(path) for path in sorted((profile / 'attempts').glob('*/result.json'))]
    schedule = read_json(profile / 'schedule.json')
    if not args.partial and len(results) != len(schedule):
        raise ValueError('Profile collection is incomplete')
    audit = dict(accounted=len(results),planned=len(schedule),partial=args.partial,
                 fingerprints_unchanged=fingerprints()==contract['fingerprints'],
                 protected_assets_unchanged=protected_hashes()==read_json(ROOT/'benchmark/checkpoints/protected.json'),
                 attempts=[audit_attempt(cases[item['case']],item) for item in results],
                 groups=score_groups(results),prior_contract_changes={})
    for name in ('contract-v2.json','handoff-contract-v1.json'):
        previous=read_json(ROOT/'artifacts/checkpoint-benchmark'/name)['fingerprints']
        audit['prior_contract_changes'][name]=[path for path,expected in previous.items()
            if not (ROOT/path).exists() or hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected]
    audit['failed_checks']=[dict(attempt=item['id'],check=name) for item in audit['attempts']
                            for name,passed in item['checks'].items() if not passed]
    target = profile / ('review-audit-partial.json' if args.partial else 'review-audit.json')
    write_json(target,audit)
    print(json.dumps({key:audit[key] for key in ('accounted','planned','fingerprints_unchanged','protected_assets_unchanged','failed_checks','prior_contract_changes')},indent=2))


if __name__ == '__main__':
    main()
