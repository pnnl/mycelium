"""Extract bounded, source-located text from PDF and DOCX workspace files.

The module validates container structure (PDF signature; DOCX zip member),
classifies encrypted, malformed, and image-only-with-no-text documents as
explicit structured outcomes, and returns only an explicitly selected page
range (PDF) or body-order element range (DOCX) per call. No OCR, no
semantic summarization, no page-image rendering; this module performs no
LLM call and no interpretation of the extracted text.

Start with ``validate_document_bytes`` for uploads and ``inspect_document``
for workspace files.

Scope: DOCX extraction covers paragraph and table text, in document order.
Headers, footers, footnotes, comments, tracked changes, and embedded images
are explicitly out of scope and are reported as such in every metadata
result, never silently dropped without a scope note.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pypdf import PdfReader
from pypdf._encryption import PasswordType


MAX_DOCUMENT_FILE_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 2_000
MAX_DOCX_ELEMENTS = 20_000
MAX_PAGES_PER_TEXT_REQUEST = 20
MAX_ELEMENTS_PER_TEXT_REQUEST = 200
MAX_CHARS_PER_PAGE = 20_000
MAX_CHARS_PER_ELEMENT = 20_000
MAX_TABLE_ROWS_PER_TABLE_ELEMENT = 500

_PDF_MAGIC = b"%PDF-"
_DOCX_REQUIRED_MEMBERS = ("[Content_Types].xml", "word/document.xml")
_DOCUMENT_SUFFIXES = (".pdf", ".docx")

_OUT_OF_SCOPE_DOCX_ELEMENTS = (
    "headers", "footers", "footnotes", "comments",
    "tracked_changes", "embedded_images",
)


def is_supported_document_name(filename: str) -> bool:
    """Return whether a filename names a supported PDF or DOCX document."""
    return filename.lower().endswith(_DOCUMENT_SUFFIXES)


def validate_document_bytes(filename: str, data: bytes) -> None:
    """Validate PDF/DOCX upload bytes without extracting text.

    Raises ``ValueError`` with a user-facing reason when the filename,
    container signature, or structure is invalid. An encrypted PDF is a
    valid upload — encryption is a read-time outcome that ``inspect_document``
    reports explicitly, not an upload rejection.
    """
    if not is_supported_document_name(filename):
        raise ValueError(f"{filename} is not a supported PDF or DOCX filename.")
    if not data:
        raise ValueError("Document upload is empty.")
    if len(data) > MAX_DOCUMENT_FILE_BYTES:
        raise ValueError(
            f"Document upload exceeds the {MAX_DOCUMENT_FILE_BYTES}-byte file limit."
        )
    if filename.lower().endswith(".pdf"):
        _validate_pdf_bytes(data)
    else:
        _validate_docx_bytes(data)


def _validate_pdf_bytes(data: bytes) -> None:
    if not data.startswith(_PDF_MAGIC):
        raise ValueError("Upload does not have a valid PDF signature.")
    try:
        PdfReader(io.BytesIO(data))
    except Exception as error:
        raise ValueError(f"PDF container could not be parsed: {error}.") from error


def _validate_docx_bytes(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile as error:
        raise ValueError(f"DOCX container could not be parsed: {error}.") from error
    missing = [member for member in _DOCX_REQUIRED_MEMBERS if member not in names]
    if missing:
        raise ValueError(f"DOCX is missing required member(s): {missing}.")


def inspect_document(
    file_path: str,
    *,
    op: str = "metadata",
    page_start: int = 1,
    page_end: int = 0,
    element_start: int = 0,
    element_end: int = 0,
) -> str:
    """Return bounded PDF/DOCX metadata or one selected page/element text range.

    Expected-format and resource failures are returned as structured JSON
    errors, never raised past this boundary.
    """
    path = Path(file_path)
    identity = _file_identity(path)
    try:
        _validate_inspection_request(path, op)
        if path.suffix.lower() == ".pdf":
            return _inspect_pdf(path, identity, op, page_start, page_end)
        return _inspect_docx(path, identity, op, element_start, element_end)
    except DocumentInspectionError as error:
        return _json_error(identity, error.code, str(error))
    except Exception as error:
        return _json_error(identity, "malformed_document", f"Document inspection failed: {error}.")


class DocumentInspectionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _file_identity(path: Path) -> dict[str, Any]:
    identity: dict[str, Any] = {"file": str(path)}
    try:
        identity["size_bytes"] = path.stat().st_size
    except OSError:
        pass
    return identity


def _validate_inspection_request(path: Path, op: str) -> None:
    if op not in {"metadata", "text"}:
        raise DocumentInspectionError(
            "invalid_operation", "op must be 'metadata' or 'text'."
        )
    if not is_supported_document_name(path.name):
        raise DocumentInspectionError(
            "unsupported_extension",
            f"{path.name} is not a supported PDF or DOCX filename.",
        )
    try:
        size_bytes = path.stat().st_size
    except FileNotFoundError as error:
        raise DocumentInspectionError("file_not_found", f"{path} does not exist.") from error
    if size_bytes > MAX_DOCUMENT_FILE_BYTES:
        raise DocumentInspectionError(
            "file_too_large",
            f"Document is {size_bytes} bytes; limit is {MAX_DOCUMENT_FILE_BYTES} bytes.",
        )


def _bounds_block() -> dict[str, int]:
    return {
        "max_document_file_bytes": MAX_DOCUMENT_FILE_BYTES,
        "max_pdf_pages": MAX_PDF_PAGES,
        "max_docx_elements": MAX_DOCX_ELEMENTS,
        "max_pages_per_text_request": MAX_PAGES_PER_TEXT_REQUEST,
        "max_elements_per_text_request": MAX_ELEMENTS_PER_TEXT_REQUEST,
        "max_chars_per_page": MAX_CHARS_PER_PAGE,
        "max_chars_per_element": MAX_CHARS_PER_ELEMENT,
        "max_table_rows_per_table_element": MAX_TABLE_ROWS_PER_TABLE_ELEMENT,
    }


def _scope_block() -> dict[str, str]:
    return {name: "out_of_scope" for name in _OUT_OF_SCOPE_DOCX_ELEMENTS}


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _open_pdf(path: Path) -> PdfReader:
    with path.open("rb") as file_handle:
        signature = file_handle.read(len(_PDF_MAGIC))
    if signature != _PDF_MAGIC:
        raise DocumentInspectionError(
            "invalid_pdf_magic", "File does not have a valid PDF signature."
        )
    try:
        reader = PdfReader(path)
    except Exception as error:
        raise DocumentInspectionError(
            "malformed_pdf", f"PDF could not be parsed: {error}."
        ) from error
    if reader.is_encrypted:
        try:
            result = reader.decrypt("")
        except Exception as error:
            raise DocumentInspectionError(
                "encrypted_pdf", f"PDF requires a password: {error}."
            ) from error
        if result == PasswordType.NOT_DECRYPTED:
            raise DocumentInspectionError(
                "encrypted_pdf", "PDF is encrypted with a password this tool does not have."
            )
    try:
        page_count = len(reader.pages)
    except Exception as error:
        raise DocumentInspectionError(
            "malformed_pdf", f"PDF page list could not be read: {error}."
        ) from error
    if page_count > MAX_PDF_PAGES:
        raise DocumentInspectionError(
            "resource_limit", f"PDF has {page_count} pages; limit is {MAX_PDF_PAGES}."
        )
    return reader


def _pdf_page_text(reader: PdfReader, index: int) -> str:
    try:
        return reader.pages[index].extract_text() or ""
    except Exception as error:
        raise DocumentInspectionError(
            "malformed_pdf", f"Page {index + 1} text could not be extracted: {error}."
        ) from error


def _pdf_has_extractable_text(reader: PdfReader) -> bool:
    for index in range(len(reader.pages)):
        if _pdf_page_text(reader, index).strip():
            return True
    return False


def _inspect_pdf(
    path: Path, identity: dict[str, Any], op: str, page_start: int, page_end: int
) -> str:
    reader = _open_pdf(path)
    identity["page_count"] = len(reader.pages)
    if op == "metadata":
        metadata = {
            "status": "ok",
            **identity,
            "format": "pdf",
            "extractable_text": _pdf_has_extractable_text(reader),
            "scope": _scope_block(),
            "bounds": _bounds_block(),
        }
        metadata["ocr_required"] = not metadata["extractable_text"]
        return _json_result(metadata)

    start, end = _resolve_pdf_range(len(reader.pages), page_start, page_end)
    pages = []
    any_text = False
    for page_number in range(start, end + 1):
        text = _pdf_page_text(reader, page_number - 1)
        if text.strip():
            any_text = True
        truncated = len(text) > MAX_CHARS_PER_PAGE
        pages.append({
            "page": page_number,
            "text": text[:MAX_CHARS_PER_PAGE],
            "truncated": truncated,
        })
    if not any_text:
        raise DocumentInspectionError(
            "no_extractable_text",
            f"Pages {start}-{end} have no extractable text; this may be an "
            "image-only/scanned PDF.",
        )
    return _json_result({
        "status": "ok",
        **identity,
        "format": "pdf",
        "selection": {"page_start": start, "page_end": end},
        "pages": pages,
    })


def _resolve_pdf_range(page_count: int, page_start: int, page_end: int) -> tuple[int, int]:
    if page_start < 1 or page_start > page_count:
        raise DocumentInspectionError(
            "selection_out_of_range",
            f"page_start {page_start} is outside 1..{page_count}.",
        )
    end = page_end if page_end > 0 else min(page_start + MAX_PAGES_PER_TEXT_REQUEST - 1, page_count)
    if end < page_start or end > page_count:
        raise DocumentInspectionError(
            "selection_out_of_range",
            f"page_end {page_end} is outside {page_start}..{page_count}.",
        )
    if end - page_start + 1 > MAX_PAGES_PER_TEXT_REQUEST:
        raise DocumentInspectionError(
            "resource_limit",
            f"Requested {end - page_start + 1} pages; limit is "
            f"{MAX_PAGES_PER_TEXT_REQUEST} pages per call.",
        )
    return page_start, end


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

class _BodyElement:
    def __init__(self, kind: str, index: int, payload: dict[str, Any]):
        self.kind = kind
        self.index = index
        self.payload = payload


def _open_docx(path: Path) -> DocxDocument:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile as error:
        raise DocumentInspectionError(
            "invalid_docx_container", f"DOCX could not be parsed: {error}."
        ) from error
    missing = [member for member in _DOCX_REQUIRED_MEMBERS if member not in names]
    if missing:
        raise DocumentInspectionError(
            "invalid_docx_container", f"DOCX is missing required member(s): {missing}."
        )
    try:
        return DocxDocument(str(path))
    except Exception as error:
        raise DocumentInspectionError(
            "malformed_docx", f"DOCX could not be opened: {error}."
        ) from error


def _docx_body_elements(document: DocxDocument) -> list[_BodyElement]:
    elements: list[_BodyElement] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = DocxParagraph(child, document)
            elements.append(_BodyElement("paragraph", len(elements), {
                "style": paragraph.style.name if paragraph.style else "",
                "text": paragraph.text,
            }))
        elif child.tag == qn("w:tbl"):
            table = DocxTable(child, document)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            elements.append(_BodyElement("table", len(elements), {
                "row_count": len(rows),
                "column_count": len(rows[0]) if rows else 0,
                "rows": rows,
            }))
        if len(elements) > MAX_DOCX_ELEMENTS:
            raise DocumentInspectionError(
                "resource_limit",
                f"DOCX has more than {MAX_DOCX_ELEMENTS} body elements.",
            )
    return elements


def _docx_has_extractable_text(elements: list[_BodyElement]) -> bool:
    for element in elements:
        if element.kind == "paragraph" and element.payload["text"].strip():
            return True
        if element.kind == "table" and any(
            cell.strip() for row in element.payload["rows"] for cell in row
        ):
            return True
    return False


def _inspect_docx(
    path: Path, identity: dict[str, Any], op: str, element_start: int, element_end: int
) -> str:
    document = _open_docx(path)
    elements = _docx_body_elements(document)
    identity["element_count"] = len(elements)
    identity["paragraph_count"] = sum(1 for e in elements if e.kind == "paragraph")
    identity["table_count"] = sum(1 for e in elements if e.kind == "table")
    if op == "metadata":
        metadata = {
            "status": "ok",
            **identity,
            "format": "docx",
            "extractable_text": _docx_has_extractable_text(elements),
            "scope": _scope_block(),
            "bounds": _bounds_block(),
        }
        metadata["ocr_required"] = not metadata["extractable_text"]
        return _json_result(metadata)

    start, end = _resolve_docx_range(len(elements), element_start, element_end)
    selected = elements[start:end + 1]
    if not _docx_has_extractable_text(selected):
        raise DocumentInspectionError(
            "no_extractable_text",
            f"Elements {start}-{end} have no extractable text.",
        )
    return _json_result({
        "status": "ok",
        **identity,
        "format": "docx",
        "selection": {"element_start": start, "element_end": end},
        "elements": [_bounded_element(e) for e in selected],
    })


def _bounded_element(element: _BodyElement) -> dict[str, Any]:
    if element.kind == "paragraph":
        text = element.payload["text"]
        return {
            "kind": "paragraph",
            "index": element.index,
            "style": element.payload["style"],
            "text": text[:MAX_CHARS_PER_ELEMENT],
            "truncated": len(text) > MAX_CHARS_PER_ELEMENT,
        }
    rows = element.payload["rows"][:MAX_TABLE_ROWS_PER_TABLE_ELEMENT]
    truncated_rows = len(element.payload["rows"]) > MAX_TABLE_ROWS_PER_TABLE_ELEMENT
    bounded_rows = []
    any_cell_truncated = False
    for row in rows:
        bounded_row = []
        for cell in row:
            if len(cell) > MAX_CHARS_PER_ELEMENT:
                any_cell_truncated = True
            bounded_row.append(cell[:MAX_CHARS_PER_ELEMENT])
        bounded_rows.append(bounded_row)
    return {
        "kind": "table",
        "index": element.index,
        "row_count": element.payload["row_count"],
        "column_count": element.payload["column_count"],
        "rows": bounded_rows,
        "truncated": truncated_rows or any_cell_truncated,
    }


def _resolve_docx_range(
    element_count: int, element_start: int, element_end: int
) -> tuple[int, int]:
    if element_count == 0:
        raise DocumentInspectionError(
            "no_extractable_text", "DOCX has no body elements."
        )
    if element_start < 0 or element_start >= element_count:
        raise DocumentInspectionError(
            "selection_out_of_range",
            f"element_start {element_start} is outside 0..{element_count - 1}.",
        )
    end = (
        element_end
        if element_end > 0
        else min(element_start + MAX_ELEMENTS_PER_TEXT_REQUEST - 1, element_count - 1)
    )
    if end < element_start or end >= element_count:
        raise DocumentInspectionError(
            "selection_out_of_range",
            f"element_end {element_end} is outside {element_start}..{element_count - 1}.",
        )
    if end - element_start + 1 > MAX_ELEMENTS_PER_TEXT_REQUEST:
        raise DocumentInspectionError(
            "resource_limit",
            f"Requested {end - element_start + 1} elements; limit is "
            f"{MAX_ELEMENTS_PER_TEXT_REQUEST} elements per call.",
        )
    return element_start, end


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _json_result(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=2, allow_nan=False)


def _json_error(identity: dict[str, Any], code: str, message: str) -> str:
    return _json_result({
        "status": "error",
        **identity,
        "error": {"code": code, "message": message},
    })
