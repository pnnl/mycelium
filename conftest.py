"""Enforce explicit execution tiers and release-facing evaluation scopes.

The repository has tests under several top-level directories, so tier
and scope validation lives at the root rather than in subtree-specific files.
"""

import pytest


_TIER_MARKERS = {"gate", "regression", "extended", "benchmark"}
_RELEASE_FACING_TIERS = {"regression", "extended", "benchmark"}
_EVAL_SCOPE_MARKERS = {"eval_core", "eval_domain", "eval_pilot"}


def _format_invalid_tiers(invalid: list[tuple[str, list[str]]]) -> str:
    details = "\n".join(
        f"  - {nodeid}: {tiers or 'no tier'}"
        for nodeid, tiers in invalid[:20]
    )
    remaining = len(invalid) - 20
    suffix = f"\n  ... and {remaining} more" if remaining > 0 else ""
    return (
        f"\n{len(invalid)} test(s) do not have exactly one tier marker "
        f"(gate / regression / extended / benchmark):\n{details}{suffix}"
        "\n\nDeclare one tier with `pytestmark` or a function decorator."
    )


def _format_invalid_scopes(invalid: list[tuple[str, list[str]]]) -> str:
    details = "\n".join(
        f"  - {nodeid}: {scopes or 'no evaluation scope'}"
        for nodeid, scopes in invalid[:20]
    )
    remaining = len(invalid) - 20
    suffix = f"\n  ... and {remaining} more" if remaining > 0 else ""
    return (
        f"\n{len(invalid)} test(s) have invalid evaluation scope markers. "
        "Regression, extended, and benchmark tests require exactly one scope; "
        f"gate tests allow zero or one:\n{details}{suffix}"
        "\n\nDeclare at most one of `eval_core`, `eval_domain`, or `eval_pilot`."
    )


def _invalid_tiers(items) -> list[tuple[str, list[str]]]:
    invalid = []
    for item in items:
        item_markers = {marker.name for marker in item.iter_markers()}
        tiers = sorted(item_markers & _TIER_MARKERS)
        if len(tiers) != 1:
            invalid.append((item.nodeid, tiers))
    return invalid


def _invalid_scopes(items) -> list[tuple[str, list[str]]]:
    invalid = []
    for item in items:
        item_markers = {marker.name for marker in item.iter_markers()}
        tiers = item_markers & _TIER_MARKERS
        scopes = sorted(item_markers & _EVAL_SCOPE_MARKERS)
        requires_scope = bool(tiers & _RELEASE_FACING_TIERS)
        if len(scopes) > 1 or (requires_scope and len(scopes) != 1):
            invalid.append((item.nodeid, scopes))
    return invalid


def pytest_collection_modifyitems(config, items):
    """Reject invalid execution-tier or evaluation-scope declarations."""
    invalid_tiers = _invalid_tiers(items)
    if invalid_tiers:
        pytest.exit(_format_invalid_tiers(invalid_tiers), returncode=4)

    invalid_scopes = _invalid_scopes(items)
    if invalid_scopes:
        pytest.exit(_format_invalid_scopes(invalid_scopes), returncode=4)
