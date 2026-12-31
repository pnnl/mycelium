"""Store-wide derived_from coverage audit.

Matrix bullet (C4/5): "derived_from chains populated for every derived
entry. Target 100% coverage."

Existing tests (test_knowledge_store::test_1_4_derived_from_linkage,
test_1_5_invalid_derived_from) verify the write-time contract on
individual entries. This file adds the store-wide audit the matrix
specifies: scan every entry of a derived type, verify derived_from is
non-empty and every ref resolves to an existing entry.

Uses the seeded scenarios A/B/C as fixtures — they're hand-authored to
exemplify good provenance, so this should pass at 100%.

Derived entry types (must have non-empty derived_from):
  - finding         (analysis output)
  - observation     (auto-captured tool result)
  - interpretation  (built on findings)
  - recommendation  (built on multiple entries)

Non-derived (derived_from may be empty):
  - dataset (root)
  - hypothesis (user-authored, may not derive from anything yet)
  - open_question (user-authored)
  - task / background_task (intent-derived but no parent ref required)
  - thread / relationship
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gate

from evals.scenarios import load_scenario_workspace
from opal.knowledge_store import KnowledgeStore


DERIVED_TYPES = {"finding", "observation", "interpretation", "recommendation"}

SCENARIOS = [
    "scenario_a_cross_omics_linkage",
    "scenario_b_contradiction",
    "scenario_c_accumulated_signal",
]


@pytest.mark.parametrize("name", SCENARIOS)
def test_derived_entries_have_non_empty_derived_from(name, tmp_path):
    s = load_scenario_workspace(name, tmp_path)
    store = KnowledgeStore(str(s.store_path))
    entries = store.read_entries()

    derived_entries = [e for e in entries if e.entry_type in DERIVED_TYPES]
    assert derived_entries, f"{name}: no derived entries to audit"

    missing = [
        e for e in derived_entries
        if not e.derived_from
    ]
    assert not missing, (
        f"{name}: {len(missing)}/{len(derived_entries)} derived entries have "
        f"empty derived_from. Entry ids: "
        f"{[e.entry_id[:8] for e in missing]}"
    )


@pytest.mark.parametrize("name", SCENARIOS)
def test_derived_from_references_resolve(name, tmp_path):
    s = load_scenario_workspace(name, tmp_path)
    store = KnowledgeStore(str(s.store_path))
    entries = store.read_entries()
    ids = {e.entry_id for e in entries}

    broken = []
    for e in entries:
        for ref in e.derived_from:
            if ref not in ids:
                broken.append((e.entry_id, ref))

    assert not broken, (
        f"{name}: {len(broken)} derived_from refs do not resolve: "
        f"{broken[:5]}"
    )


@pytest.mark.parametrize("name", SCENARIOS)
def test_derived_from_coverage_score(name, tmp_path, capsys):
    """Compute and print the coverage rate. Used to monitor regression
    if the scenarios grow or production stores are passed in."""
    s = load_scenario_workspace(name, tmp_path)
    store = KnowledgeStore(str(s.store_path))
    entries = store.read_entries()

    derived = [e for e in entries if e.entry_type in DERIVED_TYPES]
    if not derived:
        pytest.skip(f"{name}: no derived entries")

    with_provenance = [e for e in derived if e.derived_from]
    pct = len(with_provenance) / len(derived)
    print(f"\n[{name}] derived_from coverage: "
          f"{len(with_provenance)}/{len(derived)} = {pct:.1%}")

    assert pct == 1.0, f"{name}: coverage {pct:.1%} < 100%"
