"""Test contract: opal.agentic_analysis.data_sensemaker.load_schema self-heals a cached
schema against the file's current content instead of trusting a filename
match forever.

How: hand-write schema__*.json fixtures directly (load_schema's staleness
logic doesn't need a live LLM call to exercise) paired with a real
tmp_path source file. A legacy schema (no source_sha256) gets the hash
backfilled in place rather than re-ingested unless a caller supplies a
contradictory validated read plan. A schema whose cached hash no longer matches
the file's current bytes also triggers re-ingestion, even when the edit keeps
the file size. Tests of the replaced schema file run the real ingest_file with
fixed column labels in place of the model's. A matching hash and plan return
the cache untouched. Expected hashes come from hashlib over the whole file.

Out of scope: ingest_file's own LLM-backed schema inference correctness.
"""

import hashlib
import json
from pathlib import Path

import pytest

from opal.agentic_analysis import data_sensemaker

pytestmark = pytest.mark.gate


# Over one megabyte, so a hash of only the leading bytes differs from the file's.
ORIGINAL_CSV = "a,b\n" + "1,2\n" * 300_000
# Only the last value differs from ORIGINAL_CSV, so both have the same size.
EDITED_CSV = ORIGINAL_CSV[:-2] + "3\n"


def _write_source(tmp_path: Path, content: str = ORIGINAL_CSV) -> Path:
    source = tmp_path / "widgets.csv"
    source.write_text(content)
    return source


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_cached_schema(schema_dir: Path, stem: str, **fields) -> Path:
    schema_dir.mkdir(exist_ok=True)
    schema_path = schema_dir / f"schema__{stem}.json"
    schema_path.write_text(json.dumps({"confirmed": False, "sheets": [], **fields}))
    return schema_path


def _use_fixed_column_labels(monkeypatch) -> list[list[str]]:
    """Replace only the model's column labelling, so ingest_file itself runs.

    Returns a list that gains the column names of each table ingest_file reads."""
    tables_read = []

    def _fixed_labels(df):
        tables_read.append([str(name) for name in df.columns])
        return {
            "feature_id_column": "a",
            "sample_columns": [{"name": "b"}],
            "conditions": [], "timepoints": [], "data_type": "unknown",
        }
    monkeypatch.setattr(data_sensemaker, "_infer_schema_semantically", _fixed_labels)
    return tables_read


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
    assert loaded["source_sha256"] == _sha256(source)
    on_disk = json.loads(schema_path.read_text())
    assert on_disk["source_sha256"] == loaded["source_sha256"]


def test_load_schema_returns_cached_schema_when_hash_matches(tmp_path, monkeypatch):
    """When the cached hash still matches the file's current content, the
    cached schema is returned untouched and ingest_file is never called."""
    source = _write_source(tmp_path)
    _write_cached_schema(tmp_path, source.stem, source_sha256=_sha256(source), marker="fresh")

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
    supplied confirmed header plan. The file has a banner row, so the default
    read cached two features and the plan's header row 2 leaves one. The file
    is read once with the plan, and both the returned schema and the stored
    one describe that read."""
    source = _write_source(tmp_path, "AVERAGE,\na,b\n1,2\n")
    schema_dir = tmp_path / "schemas"
    schema_path = _write_cached_schema(
        schema_dir, source.stem, sheets=[{"sheet": "default", "status": "ok", "n_features": 2}]
    )
    tables_read = _use_fixed_column_labels(monkeypatch)
    plan = {"sheet_header_rows": {"default": 2}}

    loaded = data_sensemaker.load_schema(
        str(source),
        data_dir=str(schema_dir),
        read_plan=plan,
    )

    assert tables_read == [["a", "b"]]
    for schema in (loaded, json.loads(schema_path.read_text())):
        assert schema.get("read_plan") == plan
        assert schema.get("source_sha256") == _sha256(source)
        assert [sheet["n_features"] for sheet in schema["sheets"]] == [1]


def test_load_schema_reingests_on_hash_mismatch(tmp_path, monkeypatch):
    """A cached source_sha256 that no longer matches the file's current
    bytes means the file changed under the same name — load_schema must
    re-ingest rather than silently returning stale semantics. This holds for
    the file's real hash before an edit that keeps its size, and for a cached
    value that is not a hash at all."""
    source = _write_source(tmp_path)
    hash_before_edit = _sha256(source)
    source.write_text(EDITED_CSV)

    calls = []

    def _stub_ingest(file_path, data_dir=None):
        calls.append((file_path, data_dir))
        return {"marker": "re-ingested", "confirmed": False}
    monkeypatch.setattr(data_sensemaker, "ingest_file", _stub_ingest)

    for cached_hash in (hash_before_edit, "not a hash"):
        _write_cached_schema(
            tmp_path, source.stem, marker="stale", source_sha256=cached_hash,
            file_size_bytes=source.stat().st_size, confirmed=False,
        )
        loaded = data_sensemaker.load_schema(str(source), data_dir=str(tmp_path))
        assert loaded["marker"] == "re-ingested"
    assert calls == [(str(source), str(tmp_path))] * 2


def test_load_schema_reingests_confirmed_schema_on_hash_mismatch(tmp_path, monkeypatch):
    """Even a human-confirmed schema must be re-ingested on a hash
    mismatch — confirming stale column roles doesn't make them valid for
    different bytes. The returned schema and the stored one both carry the
    edited file's hash and none of the earlier confirmation."""
    source = _write_source(tmp_path)
    schema_dir = tmp_path / "schemas"
    schema_path = _write_cached_schema(
        schema_dir, source.stem,
        source_sha256=_sha256(source), file_size_bytes=source.stat().st_size,
        confirmed=True, confirmed_by="jeff", confirmed_at="2026-01-05T09:00:00+00:00",
    )
    source.write_text(EDITED_CSV)
    _use_fixed_column_labels(monkeypatch)

    loaded = data_sensemaker.load_schema(str(source), data_dir=str(schema_dir))

    for schema in (loaded, json.loads(schema_path.read_text())):
        assert schema["source_sha256"] == _sha256(source)
        assert schema["confirmed"] is False
        assert schema["confirmed_by"] is None
        assert schema["confirmed_at"] is None


def test_ingest_file_output_unchanged_aside_from_source_sha256_field(tmp_path, monkeypatch):
    """ingest_file's schema output must gain exactly one new field
    (source_sha256) and change nothing else about its existing shape, so
    every downstream consumer of the schema dict is unaffected."""
    source = _write_source(tmp_path)
    _use_fixed_column_labels(monkeypatch)

    schema = data_sensemaker.ingest_file(str(source), data_dir=str(tmp_path))

    assert schema["source_sha256"] == _sha256(source)
    assert set(schema.keys()) - {"source_sha256"} == {
        "file", "file_path", "ingested_at", "file_size_bytes", "confirmed",
        "confirmed_by", "confirmed_at", "sheets", "file_type",
        "n_sheets_with_data", "total_features", "total_samples", "schema_path",
    }
