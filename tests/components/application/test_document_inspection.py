"""Test contract: PDF/DOCX inputs are inspected through bounded deterministic views.

How: build small synthetic PDF (fpdf2) and DOCX (python-docx) fixtures inline,
then assert validation, page/element-scoped text retrieval with document-order
preservation, encrypted/malformed/image-only-with-no-text handling, resource
guards, and path containment through the bound executor.
Out of scope: OCR, semantic summarization, and pilot-specific scientific joins.
"""

from __future__ import annotations

import json
import zipfile
from io import BytesIO

import docx
import pytest
from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

from opal import document_inspection
from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import _list_workspace_files, build_tool_executors


pytestmark = pytest.mark.gate

FACT_PAGE_1 = "SENTINEL-ALPHA appears only on page 1."
FACT_PAGE_3 = "SENTINEL-BETA appears only on page 3."
FACT_PARAGRAPH = "SENTINEL-GAMMA lives in a paragraph."
FACT_TABLE_CELL = "SENTINEL-DELTA lives in a table cell."


def _read_result(path, **kwargs) -> dict:
    return json.loads(document_inspection.inspect_document(str(path), **kwargs))


def _write_sentinel_pdf(path) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    pdf.add_page()
    pdf.multi_cell(0, 10, FACT_PAGE_1)
    pdf.add_page()
    pdf.multi_cell(0, 10, "filler text unrelated to either sentinel fact.")
    pdf.add_page()
    pdf.multi_cell(0, 10, FACT_PAGE_3)
    pdf.output(str(path))


def _write_encrypted_pdf(path, source_pdf) -> None:
    reader = PdfReader(str(source_pdf))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(user_password="realsecret", owner_password="ownersecret")
    with open(path, "wb") as file_handle:
        writer.write(file_handle)


def _write_image_only_pdf(path) -> None:
    import numpy as np
    from PIL import Image

    image_path = path.with_suffix(".png")
    Image.fromarray((np.random.rand(20, 20, 3) * 255).astype("uint8")).save(image_path)
    pdf = FPDF()
    pdf.add_page()
    pdf.image(str(image_path), x=10, y=10, w=100)
    pdf.output(str(path))


def _write_sentinel_docx(path) -> None:
    document = docx.Document()
    document.add_paragraph("Leading unrelated paragraph.")
    document.add_paragraph(FACT_PARAGRAPH)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "key"
    table.cell(0, 1).text = FACT_TABLE_CELL
    document.add_paragraph("Trailing unrelated paragraph.")
    document.save(str(path))


def test_upload_validation_accepts_pdf_and_docx_case_insensitively(tmp_path):
    """Valid PDF and DOCX bytes pass regardless of extension case."""
    pdf_path = tmp_path / "source.pdf"
    _write_sentinel_pdf(pdf_path)
    docx_path = tmp_path / "source.docx"
    _write_sentinel_docx(docx_path)

    document_inspection.validate_document_bytes("REPORT.PDF", pdf_path.read_bytes())
    document_inspection.validate_document_bytes("REPORT.DOCX", docx_path.read_bytes())


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("report.txt", b"not a document", "not a supported PDF or DOCX"),
        ("report.pdf", b"not a pdf", "valid PDF signature"),
        ("report.pdf", b"%PDF-1.4\nnot really a pdf" + b"\x00" * 20, "could not be parsed"),
        ("report.docx", b"not a zip", "could not be parsed"),
    ],
)
def test_upload_validation_rejects_bad_extension_signature_and_container(filename, data, message):
    """Bad filename, magic, and container structure each fail before upload writes."""
    with pytest.raises(ValueError, match=message):
        document_inspection.validate_document_bytes(filename, data)


def test_upload_validation_rejects_docx_missing_required_member(tmp_path):
    """A zip file that isn't a real DOCX (missing word/document.xml) is rejected."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
    with pytest.raises(ValueError, match="missing required member"):
        document_inspection.validate_document_bytes("report.docx", buffer.getvalue())


def test_pdf_metadata_reports_page_count_scope_and_bounds(tmp_path):
    """Metadata reports page count, extractable-text flag, out-of-scope elements, and bounds."""
    path = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(path)

    result = _read_result(path)

    assert result["status"] == "ok"
    assert result["format"] == "pdf"
    assert result["page_count"] == 3
    assert result["extractable_text"] is True
    assert result["ocr_required"] is False
    assert result["scope"]["embedded_images"] == "out_of_scope"
    assert result["bounds"]["max_pages_per_text_request"] == document_inspection.MAX_PAGES_PER_TEXT_REQUEST


def test_pdf_text_selection_returns_only_the_requested_page_with_correct_page_number(tmp_path):
    """Requesting page 1 returns fact A but not fact B, and vice versa for page 3."""
    path = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(path)

    page_one = _read_result(path, op="text", page_start=1, page_end=1)
    page_three = _read_result(path, op="text", page_start=3, page_end=3)

    assert page_one["selection"] == {"page_start": 1, "page_end": 1}
    assert FACT_PAGE_1 in page_one["pages"][0]["text"]
    assert FACT_PAGE_3 not in page_one["pages"][0]["text"]
    assert FACT_PAGE_3 in page_three["pages"][0]["text"]
    assert FACT_PAGE_1 not in page_three["pages"][0]["text"]


def test_docx_metadata_reports_element_counts_scope_and_bounds(tmp_path):
    """Metadata reports paragraph/table counts and the out-of-scope element list."""
    path = tmp_path / "sentinel.docx"
    _write_sentinel_docx(path)

    result = _read_result(path)

    assert result["status"] == "ok"
    assert result["format"] == "docx"
    assert result["element_count"] == 4
    assert result["paragraph_count"] == 3
    assert result["table_count"] == 1
    assert result["extractable_text"] is True
    assert result["scope"]["tracked_changes"] == "out_of_scope"


def test_docx_text_selection_preserves_document_order_across_paragraphs_and_tables(tmp_path):
    """Both the paragraph fact and the table-cell fact are retrievable with correct kind/coordinates."""
    path = tmp_path / "sentinel.docx"
    _write_sentinel_docx(path)

    result = _read_result(path, op="text", element_start=0, element_end=3)
    elements = result["elements"]

    assert [element["kind"] for element in elements] == ["paragraph", "paragraph", "table", "paragraph"]
    assert elements[1]["text"] == FACT_PARAGRAPH
    table_element = elements[2]
    assert any(FACT_TABLE_CELL in cell for row in table_element["rows"] for cell in row)


def test_encrypted_pdf_returns_structured_error_without_guessing_content(tmp_path):
    """A PDF requiring a real unknown password returns encrypted_pdf, not fabricated text."""
    source = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(source)
    encrypted = tmp_path / "encrypted.pdf"
    _write_encrypted_pdf(encrypted, source)

    result = _read_result(encrypted)

    assert result["status"] == "error"
    assert result["error"]["code"] == "encrypted_pdf"


@pytest.mark.parametrize(
    ("filename", "write_fixture"),
    [
        ("malformed.pdf", lambda path: path.write_bytes(b"%PDF-1.4\ngarbage" + b"\x00" * 20)),
        ("malformed.docx", lambda path: path.write_bytes(b"not a zip at all")),
    ],
)
def test_malformed_pdf_and_docx_return_structured_errors(tmp_path, filename, write_fixture):
    """A file that passes the extension check but fails to parse returns a malformed_* code."""
    path = tmp_path / filename
    write_fixture(path)

    result = _read_result(path)

    assert result["status"] == "error"
    assert result["error"]["code"] in {"malformed_pdf", "invalid_docx_container"}


def test_image_only_pdf_reports_no_extractable_text_and_ocr_required(tmp_path):
    """A raster-only PDF reports ocr_required in metadata and fails op='text' explicitly."""
    path = tmp_path / "image_only.pdf"
    _write_image_only_pdf(path)

    metadata = _read_result(path)
    text_result = _read_result(path, op="text", page_start=1, page_end=1)

    assert metadata["extractable_text"] is False
    assert metadata["ocr_required"] is True
    assert text_result["status"] == "error"
    assert text_result["error"]["code"] == "no_extractable_text"


def test_selection_out_of_range_returns_structured_error(tmp_path):
    """A page range beyond the document's real page count is rejected."""
    path = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(path)

    out_of_range = _read_result(path, op="text", page_start=5, page_end=5)

    assert out_of_range["error"]["code"] == "selection_out_of_range"


def test_resource_limit_rejects_a_request_wider_than_the_per_call_cap(tmp_path):
    """A page range within the document but wider than the per-call cap is rejected,
    distinct from a range that falls outside the document's real page count."""
    path = tmp_path / "wide.pdf"
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for page_number in range(document_inspection.MAX_PAGES_PER_TEXT_REQUEST + 5):
        pdf.add_page()
        pdf.cell(0, 10, f"page {page_number}")
    pdf.output(str(path))

    over_cap = _read_result(
        path, op="text", page_start=1,
        page_end=document_inspection.MAX_PAGES_PER_TEXT_REQUEST + 1,
    )

    assert over_cap["error"]["code"] == "resource_limit"


def test_file_not_found_returns_structured_error(tmp_path):
    """A missing file returns file_not_found rather than raising."""
    result = _read_result(tmp_path / "missing.pdf")

    assert result["status"] == "error"
    assert result["error"]["code"] == "file_not_found"


def test_workspace_discovery_classifies_pdf_and_docx_as_documents(tmp_path):
    """Nested PDF/DOCX files are classified as documents in workspace listings."""
    data_dir = tmp_path / "data"
    nested_dir = data_dir / "reports"
    nested_dir.mkdir(parents=True)
    _write_sentinel_pdf(nested_dir / "report.pdf")
    _write_sentinel_docx(nested_dir / "report.docx")

    listing = _list_workspace_files(str(data_dir), str(tmp_path / "schemas"))

    kinds = {entry["file"]: entry["kind"] for entry in listing}
    assert kinds["reports/report.pdf"] == "document"
    assert kinds["reports/report.docx"] == "document"


def test_workspace_executor_resolves_nested_document_and_returns_bounded_text(tmp_path):
    """The bound executor reads a nested workspace-relative path through containment."""
    data_dir = tmp_path / "data"
    nested_dir = data_dir / "reports"
    nested_dir.mkdir(parents=True)
    _write_sentinel_pdf(nested_dir / "report.pdf")
    workspace_store = tmp_path / "store" / "scientific-workspace"
    workspace_store.mkdir(parents=True)
    store = KnowledgeStore(str(workspace_store / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(tmp_path / "schemas"),
    )

    result = json.loads(executors["inspect_document"](
        file_path="reports/report.pdf",
        op="text",
        page_start=1,
        page_end=1,
    ))

    assert result["status"] == "ok"
    assert FACT_PAGE_1 in result["pages"][0]["text"]
