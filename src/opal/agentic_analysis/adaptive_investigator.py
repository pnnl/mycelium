"""Execute adaptive investigations and publish explicit report outcomes.

Subclass the production investigator for tool authorization, image conversion,
notebook rendering and attribution. The adaptive implementation adds private
working state and bounded finalization without changing shared memory content.
Use AdaptiveInvestigator through the investigation_factory selector. The baseline
class remains available for rollback.
"""

import json
import time

from opal.agentic_analysis.background_investigator import (
    BackgroundInvestigator, _mint_task_id, _build_notebook, _extract_tool_calls_from_messages,
)
from opal.agentic_analysis.context_execution import record_context_use
from opal.agentic_analysis.investigation_budget import Budget, Limits, request_budget
from opal.agentic_analysis.investigation_loop import FINISH, run_loop
from opal.agentic_analysis.investigation_context import WorkingContext
from opal.distributed.federation_readers import shared_basis, shared_work


REPORT_CONTRACT = FINISH[FINISH.index('Use store_write'):]

def validate_outcome(value):
    """Validate report structure only; independent evaluation decides whether the claim is true."""
    if not isinstance(value, dict) or value.get('resolution') not in {'complete', 'partial', 'blocked'}:
        raise ValueError('outcome.resolution must be complete, partial or blocked')
    remaining = value.get('remaining_work')
    if not isinstance(remaining, list) or not all(isinstance(item, str) and item.strip() for item in remaining):
        raise ValueError('outcome.remaining_work must be a list of nonempty strings')
    if value['resolution'] == 'complete' and remaining:
        raise ValueError('A complete report cannot have remaining work')
    if value['resolution'] != 'complete' and not remaining:
        raise ValueError('Partial/blocked reports must name remaining work or missing prerequisites')
    return dict(resolution=value['resolution'], remaining_work=remaining)


class AdaptiveInvestigator(BackgroundInvestigator):
    """Preserve the existing constructor and finding-ID-or-None investigation contract."""

    policy = 'adaptive'
    limits = Limits()
    model = None
    last_outcome = None

    @shared_work
    def investigate(self, scope, *, max_iterations=20, verbose=False, reasoning_effort='high'):
        self._require_ordinary_scope(scope)
        if max_iterations < 3:
            raise ValueError('Adaptive investigation needs at least three turns including two finishing turns')
        self.last_final_answer = None
        self.last_notebook_path = None
        self.last_audience_basis = {}
        self.last_finding_id = None
        self.last_tool_chain = []
        self.last_runtime_seconds = None
        self.last_outcome = dict(resolution='failed', stop_reason='not_started', remaining_work=[scope.description])
        self._accepted_reports = []
        scoped_tools = self._planning is not None and self._planning.capability is not None
        self._working = WorkingContext(scoped_tools=scoped_tools) if self.policy == 'adaptive' else None
        self._budget = Budget(self.limits, investigator_model=self.model)
        task_id = _mint_task_id()
        reader = self._read_as(scope)
        messages = []
        packet = dict(status='failed', entries=[], routes=[], trace=dict(retrieved=[], injected=[], used=[]))
        final = ''
        stop = 'execution_error'
        refusal = None
        error = None
        started = time.monotonic()
        try:
            with request_budget(self._budget):
                goal, packet, execute = self._investigation_input(scope, reader)
                messages.append(goal)
                result = run_loop(system_prompt=self._system_prompt + '\n\n' + REPORT_CONTRACT,
                         messages=messages, tools=self._tool_defs,
                         tool_executor=execute,
                         budget=self._budget, max_iterations=max_iterations, reasoning_effort=reasoning_effort,
                         tool_log_path=self._tool_log_path, working=self._working, verbose=verbose)
                final, stop, refusal = result.answer, result.stop_reason, result.refusal
        except Exception as caught:
            error = caught
            stop = type(caught).__name__
        self.last_runtime_seconds = round(time.monotonic() - started, 3)
        entry_id = self._accepted_reports[-1] if self._accepted_reports else None
        self.last_finding_id = entry_id
        self._publish(task_id, scope, messages, packet, entry_id, final, stop, error, refusal)
        if error is not None:
            raise error
        return entry_id

    def _execute_tool(self, name, arguments, *, viewer=''):
        if name == 'store_write':
            try:
                if arguments.get('entry_type') != 'finding' or not str(arguments.get('content', '')).strip():
                    raise ValueError('Publish a nonempty finding report')
                metadata = json.loads(arguments.get('metadata_json', '{}'))
                if not isinstance(metadata, dict):
                    raise ValueError('metadata_json must encode an object')
                validate_outcome(metadata.get('outcome'))
            except (ValueError, TypeError) as error:
                return json.dumps(dict(error=str(error)))
        result = super()._execute_tool(name, arguments, viewer=viewer)
        if name == 'store_write':
            try:
                entry_id = json.loads(result).get('entry_id')
                finding = self._store.get_visible_entry(entry_id, viewer) if entry_id else None
                if finding is not None:
                    self._accepted_reports.append(entry_id)
            except (ValueError, TypeError, KeyError):
                pass
        return result

    def _publish(self, task_id, scope, messages, packet, entry_id, final, stop, error, refusal=None):
        reader = self._read_as(scope)
        finding = self._store.get_visible_entry(entry_id, reader) if entry_id and self._store else None
        outcome = validate_outcome(finding.metadata['outcome']) if finding else dict(
            resolution='failed', remaining_work=[scope.description])
        outcome['stop_reason'] = stop
        self.last_audience_basis = shared_basis(self._store) if self._store is not None else {}
        if refusal is not None:
            outcome['refusal'] = refusal
        self.last_outcome = outcome
        # A persisted report is the reusable answer; planning text is not a final deliverable.
        self.last_final_answer = finding.content if finding else final
        record_context_use(packet, finding=finding, final_answer=self.last_final_answer or '')
        calls = _extract_tool_calls_from_messages(messages)
        notebook = _build_notebook(task_id, scope, calls, entry_id)
        meta = notebook['metadata']['opal']
        meta.update(network_context=packet, outcome=outcome, policy=self.policy, budget=self._budget.trace(),
                    working_context=self._working.history if self._working else [],
                    runtime_seconds=self.last_runtime_seconds)
        if error is not None:
            meta['execution_error'] = dict(type=type(error).__name__, message=str(error))
        self.last_tool_chain = meta['tool_chain']
        notebook['cells'].append(dict(cell_type='markdown', id='outcome', metadata={},
             source=['## Outcome\n\n' + json.dumps(outcome) + '\n\n' + (self.last_final_answer or '')]))
        if self._notebooks_dir is not None:
            path = self._notebooks_dir / f'{task_id}.ipynb'
            path.write_text(json.dumps(notebook, indent=1))
            self.last_notebook_path = str(path.relative_to(self._workspace_root))
        for report_id in self._accepted_reports:
            report = self._store.get_visible_entry(report_id, reader)
            report_outcome = validate_outcome(report.metadata['outcome'])
            report_outcome['stop_reason'] = stop
            self._finalize_finding(report_id, task_id, scope, packet, report_outcome)

    def _finalize_finding(self, entry_id, task_id, scope, packet, outcome):
        reader = self._read_as(scope)
        report = self._store.get_visible_entry(entry_id, reader)
        report_packet = {**packet, 'trace': dict(packet['trace'])}
        record_context_use(report_packet, finding=report, final_answer=report.content)
        updates = dict(task_id=task_id, notebook_path=self.last_notebook_path,
                       tool_chain=self.last_tool_chain, runtime_seconds=self.last_runtime_seconds,
                       producer='investigator', validation_status='generated', **self.last_audience_basis,
                       network_context=report_packet['trace'], network_context_status=packet['status'], outcome=outcome)
        self._finish_report(entry_id, scope, updates)
