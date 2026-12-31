"""Read stored investigation notebooks without executing or modifying them.

The reader resolves one authoritative relative path inside a workspace, parses
one strict cell selector, and returns either a bounded table of contents,
selected stored cells, or the explicitly requested full notebook. Path and
selector failures use structured errors that never expose a host path.

Use ``read_investigation_notebook`` from tool executors that already decided
which entry or task authorizes the notebook path.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath


_CELL_SELECTOR_PATTERN = re.compile(r"^\d+(?:\s*,\s*\d+)*$")


def read_investigation_notebook(
    workspace_root: Path,
    notebook_path: str,
    cells: str = "",
) -> dict:
    """Return stored notebook evidence selected by a strict, read-only contract."""
    resolved_path, path_error = _resolve_notebook_path(workspace_root, notebook_path)
    if path_error is not None:
        return path_error
    if not resolved_path.is_file():
        return _missing_evidence_response(notebook_path)

    try:
        notebook = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return _invalid_evidence_response(notebook_path)

    if not _has_valid_notebook_shape(notebook):
        return _invalid_evidence_response(notebook_path)

    selector, selector_error = _parse_cell_selector(cells, len(notebook["cells"]))
    if selector_error is not None:
        return selector_error
    if selector is None:
        return _notebook_toc(notebook)
    if selector == "all":
        return notebook
    return _selected_cells(notebook, selector)


def _resolve_notebook_path(
    workspace_root: Path,
    notebook_path: str,
) -> tuple[Path | None, dict | None]:
    if not isinstance(notebook_path, str) or not notebook_path.strip():
        return None, _unsafe_evidence_path_response()

    relative_path = Path(notebook_path)
    posix_path = PurePosixPath(notebook_path)
    windows_path = PureWindowsPath(notebook_path)
    has_parent_segment = ".." in posix_path.parts or ".." in windows_path.parts
    if relative_path.is_absolute() or windows_path.is_absolute() or has_parent_segment:
        return None, _unsafe_evidence_path_response()

    try:
        root = workspace_root.resolve()
        candidate = (root / relative_path).resolve()
    except (OSError, ValueError):
        return None, _unsafe_evidence_path_response()
    try:
        relative = candidate.relative_to(root)
        if relative.parts and relative.parts[0].casefold() == "browser-investigations":
            return None, _unsafe_evidence_path_response()
    except ValueError:
        return None, _unsafe_evidence_path_response()
    return candidate, None


def _parse_cell_selector(
    cells: str,
    cell_count: int,
) -> tuple[list[int] | str | None, dict | None]:
    if not isinstance(cells, str):
        return None, _invalid_cells_response()

    selector = cells.strip()
    if not selector:
        return None, None
    if selector == "all":
        return "all", None
    if not _CELL_SELECTOR_PATTERN.fullmatch(selector):
        return None, _invalid_cells_response()

    try:
        indices = [int(value.strip()) for value in selector.split(",")]
    except ValueError:
        return None, _invalid_cells_response()
    if len(indices) != len(set(indices)):
        return None, _invalid_cells_response("Cell indices must not be duplicated.")
    if any(index >= cell_count for index in indices):
        return None, _invalid_cells_response(
            f"Cell indices must be between 0 and {max(cell_count - 1, 0)}."
        )
    return indices, None


def _has_valid_notebook_shape(notebook: object) -> bool:
    if not isinstance(notebook, dict):
        return False
    cells = notebook.get("cells")
    return isinstance(cells, list) and all(isinstance(cell, dict) for cell in cells)


def _notebook_toc(notebook: dict) -> dict:
    toc = []
    for index, cell in enumerate(notebook.get("cells", [])):
        opal_metadata = _opal_metadata(cell)
        source = _source_text(cell)
        if cell.get("cell_type") == "code":
            summary = source.split("\n", 1)[0][:120]
        else:
            summary = source.replace("\n", " ").strip()[:120]
        toc.append({
            "cell_index": index,
            "cell_type": cell.get("cell_type"),
            "tool": opal_metadata.get("tool"),
            "role": opal_metadata.get("role"),
            "summary": summary,
        })

    opal_metadata = _opal_metadata(notebook)
    return {
        "task_id": opal_metadata.get("task_id"),
        "n_cells": len(toc),
        "tool_chain": opal_metadata.get("tool_chain"),
        "cells": toc,
    }


def _selected_cells(notebook: dict, indices: list[int]) -> dict:
    all_cells = notebook.get("cells", [])
    selected = [
        {**all_cells[index], "cell_index": index}
        for index in indices
    ]
    task_id = _opal_metadata(notebook).get("task_id")
    return {"task_id": task_id, "cells": selected}


def _opal_metadata(container: dict) -> dict:
    metadata = container.get("metadata")
    if not isinstance(metadata, dict):
        return {}
    opal_metadata = metadata.get("opal")
    return opal_metadata if isinstance(opal_metadata, dict) else {}


def _source_text(cell: dict) -> str:
    source = cell.get("source") or []
    if isinstance(source, str):
        return source
    if isinstance(source, list) and all(isinstance(line, str) for line in source):
        return "".join(source)
    return ""


def _unsafe_evidence_path_response() -> dict:
    return {
        "error": {
            "code": "unsafe_evidence_path",
            "message": "Stored notebook path must remain inside the workspace.",
        }
    }


def _missing_evidence_response(notebook_path: str) -> dict:
    return {
        "error": {
            "code": "missing_evidence",
            "message": "Investigation notebook is unavailable.",
            "notebook_path": notebook_path,
        }
    }


def _invalid_evidence_response(notebook_path: str) -> dict:
    return {
        "error": {
            "code": "invalid_evidence",
            "message": "Investigation notebook could not be read as stored JSON.",
            "notebook_path": notebook_path,
        }
    }


def _invalid_cells_response(message: str | None = None) -> dict:
    return {
        "error": {
            "code": "invalid_cells",
            "message": message or (
                "cells must be empty, 'all', or unique comma-separated "
                "non-negative cell indices."
            ),
        }
    }
