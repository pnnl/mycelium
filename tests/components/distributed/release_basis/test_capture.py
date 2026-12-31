"""Test how a bounded authoring operation retains permissions and accounts for exposure.

Exercise distinct source versions and the sticky private, unknown and overflow markers.
These tests examine the capture ledger, before any decision about a destination.
"""
from types import SimpleNamespace

import pytest

from opal.distributed.release_basis import new_capture, observe_provider_request, observe_requests, record_exposure


pytestmark = pytest.mark.gate


def _capture():
    return new_capture(SimpleNamespace(raw={'release_destinations': {'study': {'approval_id':'local'}}}))


def test_recurring_reads_and_distinct_versions():
    """Two hundred sixty reads of one version keep one exact position; a new version keeps a second."""
    state = _capture()
    for _ in range(260):
        record_exposure(state, 'record', 'measurement', 'a' * 64, 'workspace')
    record_exposure(state, 'record', 'measurement', 'b' * 64, 'workspace')
    versions = [['record', 'measurement', 'a' * 64], ['record', 'measurement', 'b' * 64]]
    assert sorted(state['items']) == versions and not state['overflow']


@pytest.mark.parametrize('visibility', ['workspace','private'])
def test_distinct_source_limit_is_sticky(visibility):
    """The 257th distinct source blocks sharing even if every source was shared or the first one was private."""
    state = _capture()
    record_exposure(state, 'record', '0', 'a' * 64, visibility)
    for i in range(1, 256):
        record_exposure(state, 'record', str(i), 'a' * 64, 'workspace')
    assert not state['overflow']
    record_exposure(state, 'record', 'last', 'a' * 64, 'workspace')
    assert len(state['items']) == 256 and state['overflow'] and state['private'] == (visibility == 'private')


def test_unknown_source_stays_unknown():
    """A later fully identified input cannot clear an earlier unknown version."""
    state = _capture()
    record_exposure(state, 'record', 'potentially-private', None, 'workspace')
    record_exposure(state, 'record', 'known', 'b' * 64, 'workspace')
    assert state['unknown'] and not state['complete']


def test_only_active_operation_observes_provider_request():
    """A completed or interrupted observer sees no request from a subsequent operation."""
    received = []
    with pytest.raises(ValueError):
        with observe_requests(received.append):
            observe_provider_request({'model':'first'})
            raise ValueError('interrupted')
    observe_provider_request({'model':'second'})
    assert received == [{'model':'first'}]


def test_ordinary_workspace_has_no_export_ledger():
    """A local workspace without configured destinations does not enable provider request capture."""
    assert new_capture(SimpleNamespace(raw={})) is None
