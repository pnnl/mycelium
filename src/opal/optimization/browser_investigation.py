"""Run the production agent loop over captured records and frozen tabular inputs.

The explicit worker supplies authorized file grants and guidance IDs. Both
initial context and subsequent tool reads pass through the same exposure
ledger. Stage the answer until every read and notebook cell is accounted for.
Start with investigate_browser on BackgroundInvestigator.
"""
import json
from pathlib import Path

from opal.agentic_analysis.background_investigator import _build_notebook, investigation_reader, TaskScope
from opal.knowledge.browser_basis import BrowserBasis, BrowserOutputBlocked, canonical, current_config, sha256
from opal import core_utils
from opal.optimization.browser_calculation_plan import capture_plan, column_units
from opal.optimization.browser_calculation_values import (
    MISSING_VALUE_RULE, UnsupportedPrecision, aggregate, encode_numbers, measurements, read_table,
)
from opal.optimization.browser_calculation_report import (
    DIFFERENCES, STATISTICS, calculation_id, check_report, check_saved_report, stage_report,
)


def _tool(name, description, properties, required):
    return dict(type='function', function=dict(name=name, description=description,
                parameters=dict(type='object', properties=properties, required=required,
                                additionalProperties=False)))


STRING = dict(type='string')
TOOLS = [
    _tool('read_entries', 'Open selected workspace records by ID.',
          dict(context_ids=dict(type='array', items=STRING, maxItems=32)), ['context_ids']),
    _tool('table_summary', 'Inspect a selected CSV or Excel table. Omit value to see columns, '
          'sheets and sample rows. Otherwise compute a group aggregate and count of nonmissing values. '
          'For any signed comparison use the corresponding _difference operation in ONE call. '
          'It subtracts the aggregate in comparison_filters from that in filters. Range means max minus min. '
          'Use exact string values for filters. Each calculation returns a calculation_id.',
          dict(input_id=STRING, sheet=STRING, value=STRING, label_column=STRING, filters=dict(type='object',
               additionalProperties=STRING), comparison_filters=dict(type='object', additionalProperties=STRING),
               statistic=dict(type='string', enum=list(STATISTICS))),
          ['input_id']),
    _tool('store_write', 'Publish the calculation IDs answering the entire request, including its ordered '
          'signed contrast. Each contrast already includes both component aggregates and counts. '
          'Each aggregate already includes its sample count. Cite supporting records by comma-separated ID. '
          'The finding text is rendered from the executed results; supply only their returned IDs.',
          dict(calculation_ids=dict(type='array', items=STRING, minItems=1, maxItems=8), derived_from=STRING),
          ['calculation_ids']),
]


class BrowserInvestigation:
    def __init__(self, ctx, task_id, scope, inputs, guidance_ids, output_scope):
        self.scope = scope
        self.basis = BrowserBasis(ctx, investigation_reader(scope), task_id, output_scope)
        self.grants = {item['id']: item for item in inputs}
        self.opened = {}
        self.calls = []
        self.report = None
        self.plan = None
        from opal.distributed.current_guidance import current_guidance
        self.guidance = current_guidance(ctx.store, self.basis.viewer)
        self.context_ids = list(dict.fromkeys([*scope.required_data, *guidance_ids, *(row['id'] for row in self.guidance)]))
        if not self.grants or len(self.grants) != len(inputs):
            self.basis.block('input_missing')

    def read_material(self, keys, channel):
        from opal.knowledge.mycelium_model import qualification_index
        with self.basis.ctx.store.locked():
            qualifications = qualification_index(self.basis.ctx.store, self.basis.viewer)
            material = []
            for key in keys:
                record = self.basis.read(key, channel)
                if record['type'] == 'dataset':
                    entry = self.basis.ctx.store.get_visible_entry(key, self.basis.viewer)
                    record['input_sha256'] = entry.metadata.get('input_sha256')
                record['qualifications'] = []
                for link in qualifications.get(key, ()):
                    edge = self.basis.read(link['relationship_id'], channel)
                    source = self.basis.read(link['source_id'], channel)
                    record['qualifications'].append(dict(predicate=link['predicate'], edge=edge, source=source))
                material.append(record)
            return material

    def messages(self):
        # Only the user-entered question is free text. Scientific guidance comes
        # from captured records, never from an opaque worker-generated string.
        question = self.scope.description
        self.basis.capture('question', self.basis.task_id, sha256(question.encode()),
                           self.basis.state['scope'], 'injected')
        records = self.read_material(self.context_ids, 'injected')
        files = []
        for grant in self.grants.values():
            data = self.basis.read_file(grant)
            self.opened[grant['id']] = data
            files.append(dict(id=grant['id'], file=Path(grant['relative_path']).name, sha256=grant['sha256']))
        payload = dict(question=question, material=records, inputs=files)
        content = json.dumps(payload)
        self.basis.before_delivery('injected', dict(records=self.context_ids), content)
        return [dict(role='user', content=content)]

    def table(self, input_id, sheet=None, value=None, filters=None, statistic='mean', comparison_filters=None,
              label_column=None):
        self.basis.check_current_access()
        data = self.opened[input_id]
        grant = self.grants[input_id]
        sheets, frame = read_table(data, Path(grant['relative_path']).suffix.lower(), sheet)
        if not value:
            return dict(sheets=sheets[:50], columns=list(map(str, frame.columns[:100])),
                        preview=json.dumps(frame.iloc[:3,:12].to_dict('records'), default=str))
        if statistic not in STATISTICS:
            raise ValueError('Unsupported statistic.')
        operation = statistic.removesuffix('_difference')
        values = measurements(frame, value, filters, operation)
        dataset = current_config(self.basis.ctx, self.basis.viewer).datasets[input_id]
        label_column = label_column or dataset.get('sample_id_column')
        if label_column is None and 'SampleID' in frame.columns:
            label_column = 'SampleID'

        def sample_rows(series):
            # The input hash and zero-based data-row positions identify the full selection.
            rows = [int(i) for i in series.index]
            summary = dict(count=len(rows), rows_sha256=sha256(canonical(rows)), rows=rows[:32])
            if label_column:
                summary.update(label_column=label_column,
                               labels=[str(frame.at[i, label_column]) for i in rows[:32]])
            return summary

        units, unit_source = column_units(dataset, value, statistic)
        answer = dict(input_id=input_id, sha256=grant['sha256'], sheet=sheet or (sheets or [None])[0],
                      column=value, filters=filters or {}, statistic=statistic, n=len(values),
                      units=units, unit_source=unit_source, samples=sample_rows(values))
        first = aggregate(values, operation)
        if statistic in DIFFERENCES:
            if not filters or not comparison_filters:
                raise ValueError('Two ordered row selections required.')
            comparison = measurements(frame, value, comparison_filters, operation)
            if not values.index.intersection(comparison.index).empty:
                raise ValueError('The two groups overlap.')
            second = aggregate(comparison, operation)
            answer.update(comparison_filters=comparison_filters, comparison_n=len(comparison),
                          comparison_samples=sample_rows(comparison),
                          **encode_numbers(first_value=first, comparison_value=second, value=first-second))
            if operation == 'range':
                answer.update(first_range=answer['first_value'], comparison_range=answer['comparison_value'])
        elif comparison_filters is None:
            answer.update(encode_numbers(value=first))
        else:
            raise ValueError('Unsupported comparison.')
        if operation == 'count':
            answer['missing_value_rule'] = MISSING_VALUE_RULE
        answer['calculation_id'] = calculation_id(answer)
        canonical(answer)
        self.basis.capture('file', input_id, grant['sha256'], grant['scope'], 'calculated',
                           path=grant['relative_path'], calculation=answer)
        return answer

    def execute(self, name, arguments):
        from opal.distributed.current_guidance import current_guidance
        if current_guidance(self.basis.ctx.store, self.basis.viewer) != self.guidance:
            self.basis.block('source_changed')
        if self.basis.state['status'] != 'capturing':
            raise BrowserOutputBlocked('output_restricted')
        try:
            if name == 'read_entries':
                keys = arguments['context_ids']
                if not isinstance(keys, list) or len(keys) > 32:
                    raise ValueError()
                result = self.read_material([key.removeprefix('ctx:') for key in keys], 'tool')
            elif name == 'table_summary':
                result = self.table(**arguments)
            elif name == 'store_write':
                self.report = None
                if self.plan is None or set(arguments) - {'calculation_ids', 'derived_from'}:
                    raise ValueError('Select executed calculation IDs only.')
                cites = [s.strip() for s in arguments.get('derived_from','').split(',') if s.strip()]
                calculated = [item['calculation'] for item in self.basis.state['sources']
                              if item.get('channel') == 'calculated']
                self.report = stage_report(self.plan, calculated, arguments['calculation_ids'], cites)
                result = dict(status='staged')
            else:
                raise ValueError()
        except BrowserOutputBlocked:
            raise
        except UnsupportedPrecision:
            result = dict(error='unsupported_numeric_precision')
        except (KeyError, ValueError, TypeError, AttributeError):
            result = dict(error='invalid_tool_input')
            if name == 'store_write':
                result['instruction'] = ('Select only the calculation IDs matching the entire request. '
                                         'Use one signed difference output for an ordered contrast.')
        response = json.dumps(result, allow_nan=False)
        self.basis.before_delivery('tool_response', dict(tool=name, arguments=arguments), response)
        recorded = {} if name == 'store_write' and 'error' in result else arguments
        self.calls.append(dict(name=name, arguments=recorded, result=response))
        return response

    def run(self, investigator):
        from opal.agentic_analysis.background_investigator import _system_prompt
        from opal.tool_executors import background_tool_instructions
        builtin = _system_prompt(background_tool_instructions(current_config(self.basis.ctx, self.basis.viewer)))
        prompt_scope = 'workspace' if investigator._system_prompt in (builtin, _system_prompt([])) else 'private'
        self.basis.capture('instructions', 'investigator', sha256(investigator._system_prompt.encode()),
                           prompt_scope, 'injected')
        self.basis.before_delivery('system_prompt', {}, investigator._system_prompt)
        messages = self.messages()
        self.plan = capture_plan(self, messages)
        core_utils.agent_loop(system_prompt=investigator._system_prompt, messages=messages, tools=TOOLS,
                              tool_executor=self.execute, max_iterations=12, verbose=False, tool_log_path=None)
        if self.report is None:
            self.basis.block('finding_missing')
        # Suppress unrelated free-text scope fields in shared output.
        audit_scope = TaskScope(self.scope.description, self.basis.viewer, '', [], 'bounded', 'explicit')
        notebook = _build_notebook(self.basis.task_id, audit_scope, self.calls, None)
        try:
            check_report(self.report, notebook, self.basis.state['sources'])
        except ValueError:
            self.basis.block('calculation_unverified')
        return self.basis.publish(self.report, notebook)


def investigate_browser(investigator, ctx, task_id, scope, *, inputs, guidance_ids, output_scope):
    """Run a worker-authorized request. Only safe reason codes cross the worker boundary."""
    viewer = investigation_reader(scope)
    task = ctx.store.get_visible_entry(task_id, viewer)
    if (task is None or task.source_user != viewer or task.entry_type != 'background_task'
            or task.metadata.get('request_origin') != 'browser'
            or task.metadata.get('expected_scope', 'private') != output_scope):
        raise BrowserOutputBlocked('permission_changed')
    try:
        authorized_scope = TaskScope(**json.loads(task.content)['scope'])
    except (KeyError, TypeError, ValueError):
        raise BrowserOutputBlocked('permission_changed') from None
    if (scope.imported_trial is not False or authorized_scope.imported_trial is not False
            or authorized_scope != scope or task.metadata['target_id'] not in scope.required_data
            or {(g['id'], g['sha256']) for g in inputs} !=
               {(g['id'], g['sha256']) for g in task.metadata['inputs']}):
        raise BrowserOutputBlocked('permission_changed')

    previous = ctx.store.get_publication('browser-result:' + task_id, 'finding', source_user=viewer)
    if previous is not None:
        from opal.knowledge.browser_artifacts import browser_artifact
        try:
            data, _, _ = browser_artifact(ctx, viewer, previous.entry_id, 'notebook')
            if not check_saved_report(previous, json.loads(data), require_exact=True):
                raise BrowserOutputBlocked('calculation_unverified')
        except KeyError:
            raise BrowserOutputBlocked('output_restricted') from None
        return previous.entry_id

    # Claim the right to expose data once, independently of the scratch directory.
    # A retry after an interruption cannot discard the earlier disclosure boundary.
    if not ctx.store.compare_and_update_entry_metadata(task_id, {'browser_capture_started': (None,)},
                                                       {'browser_capture_started': True}):
        raise BrowserOutputBlocked('prior_attempt_restricted')
    work = BrowserInvestigation(ctx, task_id, scope, inputs, guidance_ids, output_scope)
    try:
        if 'release_capture' in work.basis.state:
            from opal.distributed.release_basis import observe_requests
            with observe_requests(work.basis.observe_request):
                return work.run(investigator)
        return work.run(investigator)
    except BrowserOutputBlocked as error:
        if work.basis.state['status'] == 'capturing':
            work.basis.block(str(error))
        raise
    except Exception:
        work.basis.block('execution_failed')
