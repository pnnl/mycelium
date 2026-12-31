"""Supply a prescribed numerical plan to tests of post-model publication behavior.

These helpers exercise the deterministic binding of typed quantities to evidence.
Only credentialed investigations establish how a model interprets free-form requests.
"""
from opal.knowledge.browser_basis import canonical, sha256
from opal.optimization.browser_calculation_report import quantity


def prescribe_quantities(work, *quantities, title=''):
    """Capture a test's explicit expectations in place of a semantic model call."""
    work.plan = dict(quantities=list(quantities), title=title)
    work.basis.capture('request_plan', work.basis.task_id, sha256(canonical(work.plan)),
                       work.basis.state['scope'], 'planned', plan=work.plan)


def publish_single_calculation(work, result, **kwargs):
    """Drive only the post-model contract using the test's chosen result."""
    prescribe_quantities(work, quantity(result))
    return work.execute('store_write', dict(calculation_ids=[result['calculation_id']], **kwargs))
