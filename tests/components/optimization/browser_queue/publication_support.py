"""Run a prescribed post-model calculation for worker and publication tests.

The caller supplies the real request, file grants and output scope. The helper
records the model-facing deliveries and publishes a deterministic measured mean.
"""
import json

from tests.components.optimization.browser_basis.calculation_support import publish_single_calculation
from opal.agentic_analysis.background_investigator import _build_notebook
from opal.knowledge.browser_basis import sha256
from opal.optimization.browser_investigation import BrowserInvestigation


def stage_mean(ctx, task, scope, inputs, guidance_ids, output_scope, *, column='signal'):
    """Return the finding produced from the first input's measured column."""
    work = BrowserInvestigation(ctx, task, scope, inputs, guidance_ids, output_scope)
    instructions = 'Calculate the requested mean.'
    work.basis.capture('instructions', 'investigator', sha256(instructions.encode()), output_scope, 'injected')
    work.basis.before_delivery('system_prompt', {}, instructions)
    work.messages()
    result = json.loads(work.execute('table_summary', dict(input_id=inputs[0]['id'], value=column)))
    publish_single_calculation(work, result)
    notebook = _build_notebook(task, scope, work.calls, None)
    return work.basis.publish(work.report, notebook)
