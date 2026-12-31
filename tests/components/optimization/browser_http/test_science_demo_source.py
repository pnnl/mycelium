"""Check that the scientific demo's reviewed edition keeps authorized ancestry and local actions.

A miniature reviewed edition exercises the deterministic import policy. The original
research store and its scientific assertions are outside these portable gate tests.
"""

import json
from pathlib import Path

import pytest

from opal.optimization import science_demo_source as science


pytestmark = pytest.mark.gate


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def edition(tmp_path, monkeypatch):
    common = dict(share_scope="workspace", source_hub="local", timestamp="2026-04-16T10:00:00+00:00",
                  stale=False, derived_from=[], metadata={})
    source = dict(common, entry_id="dataset", entry_type="dataset", source_user="system", content="Six samples.")
    finding = dict(common, entry_id="result", entry_type="finding", source_user="researcher",
                   content="The first component separates the two groups.", derived_from=["dataset"],
                   metadata={"context": "Session-only note", "surfaced_to": [{"user_id": "original-recipient"}]})
    titles = {"dataset": "Sample set", "result": "Sample PCA"}
    pins = {row["entry_id"]: science._digest(dict(row, metadata={"title": titles[row["entry_id"]]}))
            for row in (source, finding)}
    monkeypatch.setattr(science, "EVIDENCE_TITLES", titles)
    monkeypatch.setattr(science, "_EDITION_DIGESTS", pins)
    hidden = dict(finding, entry_id="outside", share_scope="private", content="Unrelated private result")
    source_path = tmp_path / "source" / "knowledge_store.jsonl"
    write_rows(source_path, [source, finding, hidden])
    return source_path, tmp_path / "destination" / "knowledge_store.jsonl"


def test_science_bootstrap_preserves_canonical_attribution_and_edits(edition):
    """Stage only the two reviewed records, each differing from its original in metadata alone, and reopen after a demo action."""
    source, destination = edition
    source_bytes = source.read_bytes()
    dataset, finding, _ = map(json.loads, source.read_text().splitlines())
    assert science.stage_science_evidence(source, destination) == ("dataset", "result")
    rows = list(map(json.loads, destination.read_text().splitlines()))
    assert rows == [dict(dataset, metadata={"title": "Sample set"}), dict(finding, metadata={"title": "Sample PCA"})]
    assert rows[1]["source_user"] == "researcher" and rows[1]["derived_from"] == ["dataset"]
    assert rows[1]["timestamp"] == "2026-04-16T10:00:00+00:00" and rows[1]["metadata"] == {"title": "Sample PCA"}
    assert destination.stat().st_mode & 0o077 == 0
    write_rows(destination, [*rows, dict(rows[1], entry_id="local", source_user="demo-researcher")])
    after_action = destination.read_bytes()
    science.stage_science_evidence(source, destination)
    assert destination.read_bytes() == after_action and source.read_bytes() == source_bytes


@pytest.mark.parametrize(("key", "value"), [
    ("share_scope", "private"), ("stale", True), ("metadata", {"revoked": True}),
    ("metadata", {"browser_inputs": ["restricted_file"]}), ("content", "A different result."),
    ("derived_from", ["missing-source"]),
])
def test_changed_ancestor_blocks_restart(edition, key, value):
    """Withhold startup if a dependency is revoked, newly restricted, incomplete or different from its reviewed version."""
    source, destination = edition
    science.stage_science_evidence(source, destination)
    rows = list(map(json.loads, source.read_text().splitlines()))
    rows[0][key] = value
    write_rows(source, rows)
    with pytest.raises(ValueError):
        science.stage_science_evidence(source, destination)


def test_science_rejects_writing_to_original(edition):
    """Reject the source and a symbolic alias to it as destinations, leaving the original store's bytes unchanged."""
    source, destination = edition
    original = source.read_bytes()
    destination.parent.mkdir(parents=True)
    destination.symlink_to(source)
    for target in (source, destination):
        with pytest.raises(ValueError):
            science.stage_science_evidence(source, target)
        assert source.read_bytes() == original
