"""Test contract: opal.data_sensemaker.load_schema self-heals a cached
schema against the file's current content instead of trusting a filename
match forever.

How: hand-write schema__*.json fixtures directly (load_schema's staleness
logic doesn't need a live LLM call to exercise) paired with a real
tmp_path source file. A legacy schema (no source_sha256) gets the hash
backfilled in place rather than re-ingested unless a caller supplies a
contradictory validated read plan. A schema whose cached hash no longer matches
the file's current bytes also triggers re-ingestion — verified by monkeypatching
ingest_file to a stub, since re-ingestion's own LLM-backed correctness is
covered separately. A matching hash and plan return the cache untouched.

Out of scope: ingest_file's own LLM-backed schema inference correctness.
"""

import json
from pathlib import Path

import pytest

from opal import data_sensemaker

pytestmark = pytest.mark.gate


def _write_source(tmp_path: Path, content: str = "a,b\n1,2\n") -> Path:
    source = tmp_path / "widgets.csv"
    source.write_text(content)
    return source


def _write_cached_schema(tmp_path: Path, stem: str, **fields) -> Path:
    schema_path = tmp_path / f"schema__{stem}.json"
    schema_path.write_text(json.dumps({"confirmed": False, "sheets": [], **fields}))
    return schema_path


def test_load_schema_backfills_hash_for_legacy_schema(tmp_path):
    """A schema written before hash tracking existed (no source_sha256 key)
    must get the hash stamped onto it in place, not be treated as stale
    and silently re-ingested — that would burn an LLM call and downgrade
    an already-confirmed schema back to a draft for every legacy file the
    moment this ships."""
    source = _write_source(tmp_path)
    schema_path = _write_cached_schema(tmp_path, source.stem, confirmed=True, marker="legacy")

    loaded = data_sensemaker.load_schema(str(source), data_dir=str(tmp_path))

    assert loaded["marker"] == "legacy"
    assert loaded["confirmed"] is True
    assert loaded["source_sha256"] == data_sensemaker._sha256_file(str(source))
    on_disk = json.loads(schema_path.read_text())
    assert on_disk["source_sha256"] == loaded["source_sha256"]


def test_load_schema_returns_cached_schema_when_hash_matches(tmp_path, monkeypatch):
    """When the cached hash still matches the file's current content, the
    cached schema is returned untouched and ingest_file is never called."""
    source = _write_source(tmp_path)
    current_hash = data_sensemaker._sha256_file(str(source))
    _write_cached_schema(tmp_path, source.stem, source_sha256=current_hash, marker="fresh")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("ingest_file should not be called when the hash matches")
    monkeypatch.setattr(data_sensemaker, "ingest_file", _fail_if_called)

    loaded = data_sensemaker.load_schema(str(source), data_dir=str(tmp_path))

    assert loaded["marker"] == "fresh"


def test_load_schema_reingests_legacy_schema_for_confirmed_read_plan(
    tmp_path,
    monkeypatch,
):
    """Legacy hash backfill must not preserve a schema that contradicts a
    supplied confirmed header plan; the effective plan requires re-ingestion."""
    source = _write_source(tmp_path)
    _write_cached_schema(tmp_path, source.stem, marker="legacy-default-read")
    calls = []

    def _stub_ingest(file_path, data_dir=None, read_plan=None):
        calls.append((file_path, data_dir, read_plan))
        return {"marker": "re-ingested-with-plan", "read_plan": read_plan}

    monkeypatch.setattr(data_sensemaker, "ingest_file", _stub_ingest)
    plan = {"sheet_header_rows": {"default": 2}}

    loaded = data_sensemaker.load_schema(
        str(source),
        data_dir=str(tmp_path),
        read_plan=plan,
    )

    assert loaded["marker"] == "re-ingested-with-plan"
    assert calls == [(str(source), str(tmp_path), plan)]


def test_load_schema_reingests_on_hash_mismatch(tmp_path, monkeypatch):
    """A cached source_sha256 that no longer matches the file's current
    bytes means the file changed under the same name — load_schema must
    re-ingest rather than silently returning stale semantics."""
    source = _write_source(tmp_path)
    _write_cached_schema(tmp_path, source.stem, source_sha256="stale" * 12, confirmed=False)

    calls = []

    def _stub_ingest(file_path, data_dir=None):
        calls.append((file_path, data_dir))
        return {"marker": "re-ingested", "confirmed": False}
    monkeypatch.setattr(data_sensemaker, "ingest_file", _stub_ingest)

    loaded = data_sensemaker.load_schema(str(source), data_dir=str(tmp_path))

    assert loaded["marker"] == "re-ingested"
    assert calls == [(str(source), str(tmp_path))]


def test_load_schema_reingests_confirmed_schema_on_hash_mismatch(tmp_path, monkeypatch):
    """Even a human-confirmed schema must be re-ingested on a hash
    mismatch — confirming stale column roles doesn't make them valid for
    different bytes."""
    source = _write_source(tmp_path)
    _write_cached_schema(
        tmp_path, source.stem, source_sha256="stale" * 12, confirmed=True, confirmed_by="jeff"
    )
    monkeypatch.setattr(
        data_sensemaker, "ingest_file",
        lambda file_path, data_dir=None: {"marker": "re-ingested", "confirmed": False},
    )

    loaded = data_sensemaker.load_schema(str(source), data_dir=str(tmp_path))

    assert loaded["marker"] == "re-ingested"
    assert loaded["confirmed"] is False


def test_ingest_file_output_unchanged_aside_from_source_sha256_field(tmp_path, monkeypatch):
    """ingest_file's schema output must gain exactly one new field
    (source_sha256) and change nothing else about its existing shape, so
    every downstream consumer of the schema dict is unaffected."""
    source = _write_source(tmp_path)
    monkeypatch.setattr(
        data_sensemaker, "_infer_schema_semantically",
        lambda df: {
            "feature_id_column": "a",
            "sample_columns": [{"name": "b"}],
            "conditions": [], "timepoints": [], "data_type": "unknown",
        },
    )

    schema = data_sensemaker.ingest_file(str(source), data_dir=str(tmp_path))

    assert schema["source_sha256"] == data_sensemaker._sha256_file(str(source))
    assert set(schema.keys()) - {"source_sha256"} == {
        "file", "file_path", "ingested_at", "file_size_bytes", "confirmed",
        "confirmed_by", "confirmed_at", "sheets", "file_type",
        "n_sheets_with_data", "total_features", "total_samples", "schema_path",
    }
