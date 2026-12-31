"""Stage a read-only edition of the Yarrowia production study into an independent demo store.

The selected findings, question, hypothesis and their dataset ancestors retain their original
IDs, authors, scope, time, wording and declared provenance. A curated display title is added.
The edition omits previous readers' delivery receipts and capture-session commentary. Each
scientific record is pinned to its reviewed edition digest and checked against the supplied
source on every launch. Start with project_science_evidence and stage_science_evidence.
"""

import hashlib
import json
import os
from pathlib import Path
import tempfile


# Semantic keys are for navigation. The ID and hash identify the original record and the reviewed edition.
_REVIEWED = (
    ("protein_dataset", "697cec8e-3686-42ba-9f5a-daa0bf09d7b2",
     "Proteomics dataset · 2,759 proteins", "8e14333ecd9b8b1da78fd46c6701b540c0fa6da2e229bee1411e4381e9e42ac2"),
    ("proteomics_pca", "2a9030ad-2e01-4374-83f8-e900dd0c52cb",
     "Proteomics PCA · 53 samples", "64e20514b72953bccd4c09bc958f60d6c64f3e094072230c15ac1a6bee82f2a2"),
    ("protein_comparison", "f96fc118-7cd8-4469-9778-0d489337603e",
     "Proteomics · Control versus Oscillation", "1a78349870bb81aa76541d7a0eb1e4b84fd2fee4f4a38fba8760c47c194576a2"),
    ("enrichment", "7d5bad03-c70a-4593-9d99-980eeea859f2",
     "Functional enrichment in differential proteins", "ba74b15cb2587c8044b97139cab09cb78075e8e360bb96d8d837c19f4810c25f"),
    ("redox_finding", "32576e57-616c-491d-b85c-328b6f412491",
     "Jeff’s redox and phosphorylation finding", "50e57f9ede7e3c041bb68909c5b983a6646fcdfa89009c2ac3945c6199cb94b2"),
    ("hypothesis", "143ba48f-f6e4-4750-bbfe-6a9676959f1b",
     "Does oxidative stress drive lipid remodeling?", "61666da5cb612b290956823a3318f66477e495d8396c4f5daa30f6b253d11bdd"),
    ("question", "9e049884-c306-4e9e-a326-5696af78a3ce",
     "Does ceramide respond directly to dissolved oxygen?", "a007681458307d8967f9581a9c3681cf63ac8a8dfec64636e1f3f45a27243175"),
    ("lipid_dataset", "653b7c90-d801-4293-ad6d-33b1d986b03c",
     "Lipidomics dataset · 419 features", "365065315df9cdf1ab1461f04e8b2cba8c59a1d194b6ccb0b38a0d7cc3ed6ceb"),
    ("lipid_comparison", "646a18ec-6a4c-4fa9-a78b-dd3776830363",
     "Lummy’s lipid comparison · Control versus Oscillation", "83f2419d8b6af36f30e75c27924b683eb111cfcbb6cb2b46f7e0297ec241f05f"),
    ("lipidomics_pca", "966a0e45-c3a2-4f3f-80cf-a456eb2a6bde",
     "Lipidomics PCA · 54 samples", "5bd1944989e3d7258af9e1c1dbfcb050aac075fde0afe1fa791fbecf04dbbcbb"),
    ("cross_omics_correlation", "ef2e4406-1487-4c44-bcbf-3b364d52c712",
     "Proteomics and lipidomics · matched-sample correlations", "7cc97e51963bda34eadb8e6045043b5502dd6ce09ef25915419781ff1992a2d1"),
)

EVIDENCE_IDS = {key: entry_id for key, entry_id, title, digest in _REVIEWED}
EVIDENCE_TITLES = {entry_id: title for key, entry_id, title, digest in _REVIEWED}
_EDITION_DIGESTS = {entry_id: digest for key, entry_id, title, digest in _REVIEWED}


def _digest(row):
    encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _selected_rows(path, *, check_new_qualifications=False):
    selected = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            entry_id = row["entry_id"]
            if entry_id not in EVIDENCE_TITLES:
                metadata = row.get("metadata") or {}
                if (check_new_qualifications and row.get("entry_type") == "relationship"
                        and not row.get("stale") and not metadata.get("revoked")
                        and metadata.get("target_id") in EVIDENCE_TITLES
                        and metadata.get("predicate") in {"refines", "challenges"}):
                    raise ValueError("A new qualification needs review before this edition can be served")
                continue
            if entry_id in selected:
                raise ValueError(f"Ambiguous science evidence {entry_id}")
            selected[entry_id] = row
    missing = EVIDENCE_TITLES.keys() - selected.keys()
    if missing:
        raise ValueError(f"The source edition lacks required records {sorted(missing)}")
    return selected


def _reviewed_row(row, sources):
    entry_id = row["entry_id"]
    if row.get("share_scope") != "workspace" or row.get("stale") is not False:
        raise ValueError(f"Science record is no longer current and workspace-shared: {entry_id}")
    if not isinstance(row.get("derived_from"), list) or any(key not in sources for key in row["derived_from"]):
        raise ValueError(f"Incomplete scientific ancestry for {entry_id}")
    metadata = dict(row["metadata"])
    if metadata.get("revoked") or metadata.get("browser_inputs"):
        raise ValueError(f"Science record has restricted inputs: {entry_id}")
    metadata.pop("surfaced_to", None)
    metadata.pop("context", None)
    expected_title = EVIDENCE_TITLES[entry_id]
    if "title" in metadata and metadata["title"] != expected_title:
        raise ValueError(f"Unreviewed scientific title for {entry_id}")
    projected = {**row, "metadata": {**metadata, "title": expected_title}}
    if _digest(projected) != _EDITION_DIGESTS[entry_id]:
        raise ValueError(f"Scientific evidence or its access metadata changed: {entry_id}")
    return projected


def project_science_evidence(source: Path) -> list[dict]:
    """Read the original JSONL or a staged edition and verify every included row and ancestor."""
    rows = _selected_rows(Path(source), check_new_qualifications=True)
    return [_reviewed_row(row, rows) for row in rows.values()]


def _verify_existing(destination, expected):
    rows = _selected_rows(destination)
    if rows != {row["entry_id"]: row for row in expected}:
        raise ValueError("The staged scientific records differ from the authorized source edition")


def stage_science_evidence(source: Path, destination: Path) -> tuple[str, ...]:
    """Install an owner-only edition once before starting the demo, retaining subsequent local actions."""
    source, destination = Path(source), Path(destination)
    if destination.is_symlink() or destination.resolve() == source.resolve():
        raise ValueError("Select an independent science demo store")
    if source.parent.name == "prod" and destination.resolve().is_relative_to(source.resolve().parent):
        raise ValueError("Keep the scientific demo outside the production workspace")
    rows = project_science_evidence(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or destination.stat().st_nlink != 1:
            raise ValueError("Select an independent science demo file")
        _verify_existing(destination, rows)
    else:
        _install_new_edition(destination, rows)
    return tuple(row["entry_id"] for row in rows)


def _install_new_edition(destination, rows):
    # The hard link makes publication atomic and fails if another initializer won the race.
    # Only the private temporary and destination files are linked, never a production file.
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                _verify_existing(destination, rows)
        finally:
            temporary.unlink(missing_ok=True)
