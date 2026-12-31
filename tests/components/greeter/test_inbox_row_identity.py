"""Test contract: an inbox row's delivery ID is derived from its workspace, recipient and identity.

How: build rows with InboxItem.create and compare their delivery IDs to IDs
computed before the identity parameter existed, to each other, and to the ID of
the same step rebuilt.
Out of scope: enqueue, unread selection, and who is given a step.
"""

from __future__ import annotations

import pytest

from opal.networking.inbox import InboxItem


pytestmark = pytest.mark.gate


NEWS_ROW_GOLDEN_IDS = [
    ("prod", "jeff", "thread-lipid-flux", "v1", "2c8afbc6-aa8d-5d02-998f-569adc97ea5f"),
    ("prod", "lummy", "thread-lipid-flux", "v1", "aa596df1-9ac0-5cac-9f21-608b91c18fd6"),
    ("demo-putida", "jeff", "thread-gluconate", "a3f9c2e1", "16597d1c-a26e-542a-b0ac-f508150fbca1"),
]

# uuid5 in the URL namespace of "opal-inbox:prod:jeff:step:journal-1", the news rows' derivation
# with the step's identity in place of the thread and version.
STEP_ROW_GOLDEN_ID = "26fb5b08-6208-59b0-8446-beb05d8c2a72"


def _row(workspace_id, recipient_user_id, thread_id, material_version, identity=None):
    return InboxItem.create(
        workspace_id=workspace_id,
        recipient_user_id=recipient_user_id,
        thread_id=thread_id,
        source_entry_id="thread-entry",
        material_version=material_version,
        message="Check the lipid flux replicate.",
        reason="It decides the next run.",
        target_advanced="objective-lipid-yield",
        evidence_entry_ids=("thread-entry",),
        utility=1.0,
        identity=identity,
    )


@pytest.mark.parametrize(
    "workspace_id, recipient_user_id, thread_id, material_version, expected_id",
    NEWS_ROW_GOLDEN_IDS,
)
def test_news_row_ids_are_unchanged(
    workspace_id, recipient_user_id, thread_id, material_version, expected_id,
):
    """Build a row without an identity and check its delivery ID equals the one
    the same workspace, recipient, thread and material version produced before
    the identity parameter existed; each NEWS_ROW_GOLDEN_IDS case carries those
    inputs and the ID recorded then, so rows already on disk keep matching."""
    row = _row(workspace_id, recipient_user_id, thread_id, material_version)

    assert row.delivery_id == expected_id


def test_step_rows_on_one_thread_version_get_distinct_ids():
    """Build a news row and two step rows for one person on one thread version,
    the step rows naming different journal entries as their identity. The test
    passes when all three delivery IDs differ, so neither step is mistaken for
    the news the person was already told or for the other step, and when the
    first step rebuilt keeps its ID, the one a row already on disk carries."""
    news = _row("prod", "jeff", "thread-lipid-flux", "v1")
    first_step = _row("prod", "jeff", "thread-lipid-flux", "v1", identity="step:journal-1")
    second_step = _row("prod", "jeff", "thread-lipid-flux", "v1", identity="step:journal-2")
    rebuilt_step = _row("prod", "jeff", "thread-lipid-flux", "v1", identity="step:journal-1")

    assert len({news.delivery_id, first_step.delivery_id, second_step.delivery_id}) == 3
    assert rebuilt_step.delivery_id == first_step.delivery_id == STEP_ROW_GOLDEN_ID
