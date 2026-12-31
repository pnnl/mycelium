"""Select the investigator used by foreground, worker, and CLI execution.

Adaptive execution is the default. OPAL_INVESTIGATOR_MODE=baseline selects the
unchanged baseline class for rollback without changing public tool arguments.
Use make_investigator at construction boundaries; explicit selection is useful
for controlled tests and CLI runs.
"""

import os

from opal.agentic_analysis.background_investigator import BackgroundInvestigator


def investigator_mode(implementation: str | None = None) -> str:
    """Resolve and validate the deployment choice without constructing an investigator."""
    mode = implementation or os.environ.get('OPAL_INVESTIGATOR_MODE', 'adaptive')
    if mode not in {'adaptive', 'baseline'}:
        raise ValueError('OPAL_INVESTIGATOR_MODE must be adaptive or baseline')
    return mode


def make_investigator(implementation=None, **dependencies):
    """Construct the selected implementation; reject misspelled deployment modes."""
    mode = investigator_mode(implementation)
    if mode == 'baseline':
        return BackgroundInvestigator(**dependencies)
    if mode == 'adaptive':
        from opal.agentic_analysis.adaptive_investigator import AdaptiveInvestigator

        return AdaptiveInvestigator(**dependencies)
