"""Store and reuse a domain-neutral reading strategy for any workspace file,
keyed by exact content hash rather than filename.

Strategy: the calling agent does the actual inspection and inference — this
module only persists and validates the resulting envelope. A profile starts
as a draft (`save_draft`), is later promoted to `confirmed` once a human has
reviewed it and a real task has validated the reading strategy (`confirm`).
Exact-hash reuse (`get`) is the only form of automatic trust; profiles from
similarly-typed files (`candidates`) are returned as suggestions only and
must be revalidated, never treated as confirmed for the file at hand.
`observed_structure` and `semantic_details` accept arbitrary JSON and are
interpreted by the agent. ``read_guidance.sheet_header_rows`` is the one
bounded deterministic option: a confirmed exact-hash profile may map sheet
names to one-based physical header rows, and the production tabular tool
boundary passes that plan into schema generation and analysis.

Entry points:
  get(path)            load the profile for the file's current content hash.
  save_draft(path, ..) validate and persist the agent's inference as a draft.
  confirm(path, ..)    merge corrections, promote a draft to confirmed.
  candidates(path)     confirmed profiles from similarly-typed files, as
                        suggestions only.
  confirmed_tabular_read_plan(path)
                       bounded header rows from the confirmed exact-hash
                       profile, or None when no effective plan exists.
  state_for_hash(hash) 'uninspected'|'draft'|'confirmed' for an already-
                        computed hash, for workspace_files(op='list').

This module does not replace data_sensemaker.py's CSV/XLSX schema inference
and does not call it — the tool layer may use a schema as evidence when
building a draft envelope, but that composition happens above this module.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROFILE_VERSION = 1

_VALID_STATES = {"draft", "confirmed"}
_VALID_READ_METHODS = {"structured_tool", "generated_python", "team_tool"}
_MAX_PLANNED_SHEETS = 100
_MAX_HEADER_ROW = 1000

_AGENT_OWNED_FIELDS = (
    "observed_structure",
    "semantic_summary",
    "semantic_details",
    "read_guidance",
    "uncertainties",
    "validation",
)

_CONTAINER_TYPE_BY_EXTENSION = {
    ".csv": "tabular",
    ".xlsx": "tabular",
    ".xls": "tabular",
    ".json": "structured",
    ".docx": "document",
    ".doc": "document",
    ".pdf": "document",
    ".txt": "text",
    ".md": "text",
    ".tif": "image",
    ".tiff": "image",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
}


def get(file_path: str, *, schema_dir: str) -> Optional[Dict[str, Any]]:
    """Exact-hash lookup only. None if no profile exists for the file's
    CURRENT content — including a file that changed since it was last
    profiled. Raises FileNotFoundError if file_path itself doesn't exist."""
    sha256 = _sha256_file(file_path)
    path = _profile_path(schema_dir, sha256)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_draft(file_path: str, profile: Dict[str, Any], *, schema_dir: str) -> Dict[str, Any]:
    """Validate the agent-owned fields of `profile`, recompute source
    identity (relative_path/sha256/size_bytes) from the live file rather
    than trusting the caller, and force state='draft' with no confirmation
    provenance regardless of what `profile` contains for those keys.

    Raises ValueError if a CONFIRMED profile already exists for this exact
    hash — corrections to a confirmed profile go through confirm(), so a
    re-draft can never silently erase confirmation provenance.
    """
    _validate_agent_fields(profile)
    sha256 = _sha256_file(file_path)
    path = _profile_path(schema_dir, sha256)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("state") == "confirmed":
            raise ValueError(
                f"a confirmed profile already exists for {file_path!r} "
                f"(hash {sha256}); use confirm() with corrections instead "
                "of save_draft() to avoid discarding confirmation provenance"
            )

    saved = {
        "profile_version": PROFILE_VERSION,
        "source": {
            "relative_path": file_path,
            "sha256": sha256,
            "size_bytes": Path(file_path).stat().st_size,
        },
        "state": "draft",
        "confirmed_by": None,
        "confirmed_at": None,
    }
    for key in _AGENT_OWNED_FIELDS:
        saved[key] = profile[key]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2))
    return saved


def confirm(
    file_path: str, corrections: Dict[str, Any], user_id: str, *, schema_dir: str
) -> Dict[str, Any]:
    """Merge `corrections` (a subset of the agent-owned fields) onto the
    existing draft for this exact hash, then promote it to confirmed with
    `user_id`/timestamp provenance. `corrections` may be empty to confirm
    the profile as inferred.

    Raises ValueError if no profile exists for this hash yet, or if
    `corrections` tries to set anything outside the agent-owned fields
    (source identity, profile_version, state, and confirmation provenance
    stay function-owned).
    """
    current = get(file_path, schema_dir=schema_dir)
    if current is None:
        raise ValueError(
            f"no draft profile exists for {file_path!r} at its current "
            "content hash; call save_draft() first"
        )

    unknown = set(corrections) - set(_AGENT_OWNED_FIELDS)
    if unknown:
        raise ValueError(
            f"confirm() corrections may not set {sorted(unknown)}; only "
            f"{sorted(_AGENT_OWNED_FIELDS)} may be corrected"
        )

    merged = dict(current)
    for key in _AGENT_OWNED_FIELDS:
        if key in corrections:
            merged[key] = corrections[key]
    _validate_agent_fields(merged)

    merged["state"] = "confirmed"
    merged["confirmed_by"] = user_id
    merged["confirmed_at"] = datetime.now(timezone.utc).isoformat()

    path = _profile_path(schema_dir, current["source"]["sha256"])
    path.write_text(json.dumps(merged, indent=2))
    return merged


def candidates(file_path: str, *, schema_dir: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Confirmed profiles from other files of the same coarse container
    type (by extension, including TIFF images), excluding the exact-hash match
    for file_path,
    newest-confirmed-first. Returns trimmed projections — never the full
    envelope, and never a bare 'state' key — so a caller cannot mistake a
    candidate for a confirmation of THIS file. These are suggestions only
    and must be revalidated against the current file, never assumed."""
    self_sha256 = _sha256_file(file_path)
    self_type = _coarse_container_type(file_path)

    schema_dir_path = Path(schema_dir)
    if not schema_dir_path.is_dir():
        return []

    matches = []
    for candidate_path in schema_dir_path.glob("profile__*.json"):
        try:
            data = json.loads(candidate_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("state") != "confirmed":
            continue
        source = data.get("source") or {}
        if source.get("sha256") == self_sha256:
            continue
        if _coarse_container_type(source.get("relative_path", "")) != self_type:
            continue
        matches.append(data)

    matches.sort(key=lambda d: d.get("confirmed_at") or "", reverse=True)
    return [_candidate_projection(d) for d in matches[:limit]]


def state_for_hash(sha256: str, *, schema_dir: str) -> str:
    """'uninspected' | 'draft' | 'confirmed' for an already-computed hash,
    without re-reading or re-hashing the source file. Used by
    workspace_files(op='list') to avoid re-deriving the profile__<hash>.json
    naming convention outside this module."""
    path = _profile_path(schema_dir, sha256)
    if not path.exists():
        return "uninspected"
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return "uninspected"
    state = data.get("state")
    return state if state in _VALID_STATES else "uninspected"


def confirmed_tabular_read_plan(
    file_path: str,
    *,
    schema_dir: str,
) -> Optional[Dict[str, Dict[str, int]]]:
    """Return bounded sheet header rows only from this hash's confirmed profile."""
    profile = get(file_path, schema_dir=schema_dir)
    if profile is None or profile.get("state") != "confirmed":
        return None
    read_guidance = profile.get("read_guidance") or {}
    sheet_header_rows = read_guidance.get("sheet_header_rows")
    if not sheet_header_rows:
        return None
    normalized = dict(sheet_header_rows)
    if Path(file_path).suffix.lower() == ".csv":
        if len(normalized) != 1:
            raise ValueError(
                "confirmed CSV sheet_header_rows must contain exactly one entry"
            )
        normalized = {"default": next(iter(normalized.values()))}
    return {"sheet_header_rows": normalized}


def _candidate_projection(profile: Dict[str, Any]) -> Dict[str, Any]:
    source = profile.get("source") or {}
    return {
        "sha256": source.get("sha256"),
        "relative_path": source.get("relative_path"),
        "semantic_summary": profile.get("semantic_summary"),
        "read_guidance": profile.get("read_guidance"),
        "confirmed_at": profile.get("confirmed_at"),
        "note": "candidate suggestion only — not confirmed for this file",
    }


def _profile_path(schema_dir: str, sha256: str) -> Path:
    return Path(schema_dir) / f"profile__{sha256}.json"


def _coarse_container_type(file_path: str) -> str:
    return _CONTAINER_TYPE_BY_EXTENSION.get(Path(file_path).suffix.lower(), "other")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_agent_fields(profile: Dict[str, Any]) -> None:
    if "profile_version" not in profile:
        raise ValueError("file profile missing required field 'profile_version'")
    if profile["profile_version"] != PROFILE_VERSION:
        raise ValueError(
            f"unsupported profile_version {profile['profile_version']!r}; "
            f"expected {PROFILE_VERSION}"
        )
    for key in _AGENT_OWNED_FIELDS:
        if key not in profile:
            raise ValueError(f"file profile missing required field {key!r}")

    _validate_dict_field("observed_structure", profile["observed_structure"])
    _validate_str_field("semantic_summary", profile["semantic_summary"])
    _validate_dict_field("semantic_details", profile["semantic_details"])
    _validate_read_guidance(profile["read_guidance"])
    _validate_list_field("uncertainties", profile["uncertainties"])
    _validate_validation_field(profile["validation"])


def _validate_read_guidance(value: Any) -> None:
    _validate_dict_field("read_guidance", value)
    for subkey in ("method", "requirements", "instructions"):
        if subkey not in value:
            raise ValueError(f"read_guidance missing required field {subkey!r}")
    if value["method"] not in _VALID_READ_METHODS:
        raise ValueError(
            f"read_guidance.method must be one of {sorted(_VALID_READ_METHODS)}, "
            f"got {value['method']!r}"
        )
    _validate_list_field("read_guidance.requirements", value["requirements"])
    _validate_str_field("read_guidance.instructions", value["instructions"])
    if "sheet_header_rows" in value:
        _validate_sheet_header_rows(value["sheet_header_rows"])


def _validate_sheet_header_rows(value: Any) -> None:
    _validate_dict_field("read_guidance.sheet_header_rows", value)
    if len(value) > _MAX_PLANNED_SHEETS:
        raise ValueError(
            "read_guidance.sheet_header_rows may contain at most "
            f"{_MAX_PLANNED_SHEETS} sheets"
        )
    for sheet_name, physical_row in value.items():
        if not isinstance(sheet_name, str) or not sheet_name.strip():
            raise ValueError(
                "read_guidance.sheet_header_rows keys must be non-empty sheet names"
            )
        if isinstance(physical_row, bool) or not isinstance(physical_row, int):
            raise ValueError(
                "read_guidance.sheet_header_rows values must be integer physical rows"
            )
        if physical_row < 1 or physical_row > _MAX_HEADER_ROW:
            raise ValueError(
                "read_guidance.sheet_header_rows values must be between "
                f"1 and {_MAX_HEADER_ROW}; got {physical_row} for {sheet_name!r}"
            )


def _validate_validation_field(value: Any) -> None:
    _validate_dict_field("validation", value)
    for subkey in ("task", "evidence", "result"):
        if subkey not in value:
            raise ValueError(f"validation missing required field {subkey!r}")
        _validate_str_field(f"validation.{subkey}", value[subkey])


def _validate_dict_field(name: str, value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"file profile field {name!r} must be an object, got {type(value).__name__}")


def _validate_str_field(name: str, value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError(f"file profile field {name!r} must be a string, got {type(value).__name__}")


def _validate_list_field(name: str, value: Any) -> None:
    if not isinstance(value, list):
        raise ValueError(f"file profile field {name!r} must be a list, got {type(value).__name__}")
