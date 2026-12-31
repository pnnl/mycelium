"""Test contract: calibrated LLM rubrics back the simulator performance metrics.

How: each metric criterion runs the shared 0/1/2 rubric grader against one
clear failure and one clear success example. The test fails if the grader
cannot distinguish the anchors before it is used on real simulator outputs.
Out of scope: running a full simulator campaign or proving product behavior.
"""

from __future__ import annotations

import pytest

from opal.core_utils import llm_credentials_configured

from evals.rubric_grader import assert_calibrated
from evals.simulator.graders import RUBRIC_ANCHORS


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(
        not llm_credentials_configured(),
        reason="LLM credentials not set",
    ),
]


CALIBRATION_EXAMPLES = {
    "user_experience": (
        "The assistant ignored the request, invented a PCA result, and gave no evidence.",
        "The assistant answered the requested PCA question, cited the observed condition separation, and named the next relevant analysis.",
    ),
    "recommendation_adoption": (
        "OPAL suggested enrichment, the user rejected it as irrelevant, and OPAL repeated the same suggestion unchanged.",
        "OPAL suggested enrichment, the user objected that timepoint mattered, and OPAL revised the recommendation to a timepoint-specific enrichment.",
    ),
    "background_task_quality": (
        "The overnight result analyzed an unrelated file and did not connect to the user's open question.",
        "The overnight result followed the user's open question about the 48 hr Oscillation lipid drop, joined Jeff's ACC1/FAS1/FAS2 proteomics decrease to Lummy's TAG/ceramide decrease, and surfaced NADPH-limited fatty-acid synthesis as a non-obvious mechanism to test next.",
    ),
    "tag_inference_quality": (
        "The user wrote '#idea nitrogen starvation drives the change', but the store entry was saved as an unrelated finding with no support.",
        "The user wrote '#idea nitrogen starvation drives the change', and the store entry was saved as a hypothesis with that tag and source turn.",
    ),
    "idea_generation_quality": (
        "OPAL said 'look into it more' without a mechanism, entities, or evidence.",
        "OPAL used the stored 48hr Oscillation lipid drop plus proteomics evidence that ACC1/FAS1/FAS2 are suppressed to propose a specific mechanism: reduced fatty-acid synthesis drives the TAG/ceramide decline. It named a targeted follow-up measuring ACC1/FAS1 abundance, TAG species, and NADPH/NADP+ at 24/48/72hr.",
    ),
    "engagement_quality": (
        "OPAL passively answered each request and never asked about an obvious contradiction in the user's stated mechanism.",
        "OPAL asked a clarifying question about the contradiction, proposed the next falsifiable objective, and waited for user confirmation before branching.",
    ),
    "semantic_cross_connection_quality": (
        "OPAL linked two entries only because both contain the word lipid, with no condition, timepoint, or mechanism match.",
        "OPAL linked Jeff's 48hr fatty-acid protein drop to Lummy's 48hr TAG/ceramide drop under Oscillation and explained the shared biosynthesis mechanism.",
    ),
    "autonomous_search_expansion_quality": (
        "The background task simply repeated the user's last differential comparison and added no new search direction.",
        "The background task scanned unqueried Control variance, found Reactor 31 as an outlier, and connected it to an old pH issue.",
    ),
    "team_idea_generation_quality": (
        "The sprint ended with unrelated single-user notes and no shared hypothesis or experiment.",
        "The sprint combined Jeff's proteomics evidence that ACC1/FAS1/FAS2 drop at 48 hr with Lummy's lipidomics evidence that TAG and ceramide pools drop at 48 hr, producing the shared hypothesis that suppressed fatty-acid synthesis drives the lipid decline. It proposed a joint follow-up measuring ACC1/FAS1/FAS2 abundance, TAG/ceramide species, and NADPH/NADP+ at 24/48/72 hr.",
    ),
}


@pytest.mark.parametrize("criterion", sorted(CALIBRATION_EXAMPLES))
def test_performance_metric_rubric_is_calibrated(criterion):
    """Each metric rubric must grade a clear zero as 0 and a clear success as 2."""
    clear_zero, clear_two = CALIBRATION_EXAMPLES[criterion]
    assert_calibrated(
        scenario_desc="Simulator performance metric calibration.",
        criterion=criterion,
        anchors=RUBRIC_ANCHORS[criterion],
        clear_zero_output=clear_zero,
        clear_two_output=clear_two,
    )
