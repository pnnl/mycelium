"""Verify the fields carried by published scientific objectives and Signal routing strategies.

Validate the exact Git body and read the fields that will enter a subscriber's
mirror. Local adoption, recipient selection and release approval have their own
production entry points.
"""
from types import SimpleNamespace

import pytest

from opal.distributed.relay_import import _prepared_output
from opal.distributed.relay_protocol import InvalidFeed, body, canonical, digest

pytestmark = pytest.mark.gate


def release(kind, fields):
    page = dict(type=kind, text="Compare paired readings.", author="methods-lead",
                condition="Paired runs.", limitations="One instrument.", method=None,
                result=None, decision=None, deps=[], links=[], file_hashes=[])
    page[kind] = fields
    raw = canonical(page)
    event = dict(kind="page", version=digest(raw), deps=[], links=[], file_hashes=[])
    return raw, event


def strategy():
    return dict(owner="methods-lead", applicability="Paired runs.", action="route_method_question",
                recipient_role="methods-lead", expires_at="2027-01-01T00:00:00Z")


@pytest.mark.parametrize(("kind", "fields"), [
    ("objective", dict(owner="methods-lead", applicability="Paired runs.")),
    ("communication_strategy", strategy()),
])
def test_released_direction_keeps_its_owner_and_applicability(kind, fields):
    """The subscriber retains the reviewed fields and scientific type in its attributed mirror."""
    raw, event = release(kind, fields)
    page = body(raw, event)
    mirror = _prepared_output(SimpleNamespace(), {}, "registry", page, "approved", [], None)
    assert mirror["entry_type"] == kind and mirror["metadata"][kind] == fields
    assert mirror["metadata"]["remote"]["author"] == "methods-lead"


@pytest.mark.parametrize("changes", [
    dict(expires_at="2027-02-31T00:00:00Z"),
    dict(action="broadcast_all"),
    dict(attachment="extra field"),
])
def test_invalid_strategy_has_no_eligible_mirror(changes):
    """An impossible expiry, unsupported routing action or extra field prevents import."""
    raw, event = release("communication_strategy", {**strategy(), **changes})
    with pytest.raises(InvalidFeed):
        body(raw, event)
