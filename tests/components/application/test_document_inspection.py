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

from opal.agentic_analysis import document_inspection
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import (
    DataPathEscapeError,
    _list_workspace_files,
    build_tool_executors,
)


pytestmark = pytest.mark.gate

FACT_PAGE_1 = "SENTINEL-ALPHA appears only on page 1."
FILLER_PAGE_2 = "filler text unrelated to either sentinel fact."
FACT_PAGE_3 = "SENTINEL-BETA appears only on page 3."
FACT_PARAGRAPH = "SENTINEL-GAMMA lives in a paragraph."
FACT_TABLE_CELL = "SENTINEL-DELTA lives in a table cell."

UNEXTRACTED_ELEMENTS = {
    "headers", "footers", "footnotes", "comments", "tracked_changes", "embedded_images",
}


def _read_result(path, **kwargs) -> dict:
    return json.loads(document_inspection.inspect_document(str(path), **kwargs))


def _numbered_text(result) -> list[tuple[int, str]]:
    return [(page["page"], page["text"].strip()) for page in result["pages"]]


def _assert_scope_names_only_unextracted_elements(scope) -> None:
    out_of_scope = {name for name, status in scope.items() if status == "out_of_scope"}
    assert UNEXTRACTED_ELEMENTS <= out_of_scope
    assert not out_of_scope & {"paragraphs", "tables"}


def _write_sentinel_pdf(path) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    pdf.add_page()
    pdf.multi_cell(0, 10, FACT_PAGE_1)
    pdf.add_page()
    pdf.multi_cell(0, 10, FILLER_PAGE_2)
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


def _add_image_page(pdf, image_path) -> None:
    import numpy as np
    from PIL import Image

    Image.fromarray((np.random.rand(20, 20, 3) * 255).astype("uint8")).save(image_path)
    pdf.add_page()
    pdf.image(str(image_path), x=10, y=10, w=100)


def _write_image_only_pdf(path) -> None:
    pdf = FPDF()
    _add_image_page(pdf, path.with_suffix(".png"))
    pdf.output(str(path))


def _write_image_then_text_pdf(path) -> None:
    pdf = FPDF()
    _add_image_page(pdf, path.with_suffix(".png"))
    pdf.set_font("Helvetica", size=12)
    pdf.add_page()
    pdf.multi_cell(0, 10, FACT_PARAGRAPH)
    pdf.output(str(path))


def _write_sentinel_docx(path) -> None:
    document = docx.Document()
    document.add_paragraph("Leading unrelated paragraph.")
    document.add_paragraph(FACT_PARAGRAPH)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "key"
    table.cell(0, 1).text = "value"
    table.cell(1, 0).text = "location"
    table.cell(1, 1).text = FACT_TABLE_CELL
    document.add_paragraph("Trailing unrelated paragraph.")
    document.save(str(path))


def _write_docx_with_unreadable_members(path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "not xml")
        archive.writestr("word/document.xml", "not xml")


def test_upload_validation_accepts_pdf_and_docx_case_insensitively(tmp_path):
    """Valid PDF and DOCX bytes pass with lower, upper and mixed case extensions."""
    pdf_path = tmp_path / "source.pdf"
    _write_sentinel_pdf(pdf_path)
    docx_path = tmp_path / "source.docx"
    _write_sentinel_docx(docx_path)

    for filename in ("report.pdf", "REPORT.PDF", "Report.Pdf"):
        document_inspection.validate_document_bytes(filename, pdf_path.read_bytes())
    for filename in ("report.docx", "REPORT.DOCX", "Report.DocX"):
        document_inspection.validate_document_bytes(filename, docx_path.read_bytes())


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("report.txt", b"not a document", "not a supported PDF or DOCX"),
        ("report.pdf", b"not a pdf", "valid PDF signature"),
        ("report.pdf", b"%PDF-1.4\nnot really a pdf" + b"\x00" * 20, "could not be parsed"),
        ("report.docx", b"not a zip", "could not be parsed"),
        ("report.pdf", b"", "empty"),
        ("report.docx", b"", "empty"),
    ],
)
def test_upload_validation_rejects_bad_extension_signature_and_container(filename, data, message):
    """A bad filename, signature or container, or an empty upload, is refused with its own reason."""
    with pytest.raises(ValueError, match=message):
        document_inspection.validate_document_bytes(filename, data)


def test_upload_validation_rejects_a_document_one_byte_over_the_file_limit(tmp_path):
    """A valid PDF and a valid DOCX, each padded to one byte past the limit, are refused for size.

    Trailing padding leaves the PDF readable and leading padding leaves the DOCX zip readable."""
    pdf_path = tmp_path / "source.pdf"
    _write_sentinel_pdf(pdf_path)
    docx_path = tmp_path / "source.docx"
    _write_sentinel_docx(docx_path)
    size_over_limit = document_inspection.MAX_DOCUMENT_FILE_BYTES + 1

    with pytest.raises(ValueError, match="limit"):
        document_inspection.validate_document_bytes(
            "report.pdf", pdf_path.read_bytes().ljust(size_over_limit, b"\n"))
    with pytest.raises(ValueError, match="limit"):
        document_inspection.validate_document_bytes(
            "report.docx", docx_path.read_bytes().rjust(size_over_limit, b"\n"))


def test_upload_validation_rejects_docx_missing_required_member(tmp_path):
    """A zip holding only one of the two members every DOCX needs is rejected, naming the other."""
    for present, missing in [
        ("[Content_Types].xml", "word/document.xml"),
        ("word/document.xml", "[Content_Types].xml"),
    ]:
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(present, "<xml/>")
        with pytest.raises(ValueError, match="missing required member") as refusal:
            document_inspection.validate_document_bytes("report.docx", buffer.getvalue())
        assert missing in str(refusal.value)


def test_pdf_metadata_reports_page_count_scope_and_bounds(tmp_path):
    """Metadata reports page count, extractable text, every unextracted element, and the PDF bounds."""
    path = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(path)

    result = _read_result(path)

    assert result["status"] == "ok"
    assert result["format"] == "pdf"
    assert result["page_count"] == 3
    assert result["extractable_text"] is True
    assert result["ocr_required"] is False
    _assert_scope_names_only_unextracted_elements(result["scope"])
    pdf_bounds = {
        "max_document_file_bytes": document_inspection.MAX_DOCUMENT_FILE_BYTES,
        "max_pdf_pages": document_inspection.MAX_PDF_PAGES,
        "max_pages_per_text_request": document_inspection.MAX_PAGES_PER_TEXT_REQUEST,
        "max_chars_per_page": document_inspection.MAX_CHARS_PER_PAGE,
    }
    assert pdf_bounds.items() <= result["bounds"].items()


def test_pdf_text_selection_returns_only_the_requested_page_with_correct_page_number(tmp_path):
    """Each request returns its own pages only, every page numbered as in the source document."""
    path = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(path)

    page_one = _read_result(path, op="text", page_start=1, page_end=1)
    page_three = _read_result(path, op="text", page_start=3, page_end=3)
    last_two_pages = _read_result(path, op="text", page_start=2, page_end=3)

    assert page_one["selection"] == {"page_start": 1, "page_end": 1}
    assert _numbered_text(page_one) == [(1, FACT_PAGE_1)]
    assert page_three["selection"] == {"page_start": 3, "page_end": 3}
    assert _numbered_text(page_three) == [(3, FACT_PAGE_3)]
    assert last_two_pages["selection"] == {"page_start": 2, "page_end": 3}
    assert _numbered_text(last_two_pages) == [(2, FILLER_PAGE_2), (3, FACT_PAGE_3)]


def test_docx_metadata_reports_element_counts_scope_and_bounds(tmp_path):
    """Metadata reports paragraph/table counts, every unextracted element, and the DOCX bounds."""
    path = tmp_path / "sentinel.docx"
    _write_sentinel_docx(path)

    result = _read_result(path)

    assert result["status"] == "ok"
    assert result["format"] == "docx"
    assert result["element_count"] == 4
    assert result["paragraph_count"] == 3
    assert result["table_count"] == 1
    assert result["extractable_text"] is True
    _assert_scope_names_only_unextracted_elements(result["scope"])
    docx_bounds = {
        "max_document_file_bytes": document_inspection.MAX_DOCUMENT_FILE_BYTES,
        "max_docx_elements": document_inspection.MAX_DOCX_ELEMENTS,
        "max_elements_per_text_request": document_inspection.MAX_ELEMENTS_PER_TEXT_REQUEST,
        "max_chars_per_element": document_inspection.MAX_CHARS_PER_ELEMENT,
        "max_table_rows_per_table_element": document_inspection.MAX_TABLE_ROWS_PER_TABLE_ELEMENT,
    }
    assert docx_bounds.items() <= result["bounds"].items()


def test_docx_text_selection_preserves_document_order_across_paragraphs_and_tables(tmp_path):
    """Every element keeps its kind, body-order index and cell positions, and a narrower request
    returns the same elements with the same indexes and nothing else."""
    path = tmp_path / "sentinel.docx"
    _write_sentinel_docx(path)

    result = _read_result(path, op="text", element_start=0, element_end=3)
    middle = _read_result(path, op="text", element_start=1, element_end=2)
    elements = result["elements"]

    assert [element["kind"] for element in elements] == ["paragraph", "paragraph", "table", "paragraph"]
    assert [element["index"] for element in elements] == [0, 1, 2, 3]
    assert elements[1]["text"] == FACT_PARAGRAPH
    assert elements[2]["rows"] == [["key", "value"], ["location", FACT_TABLE_CELL]]
    assert middle["selection"] == {"element_start": 1, "element_end": 2}
    assert middle["elements"] == elements[1:3]


def test_docx_text_over_a_limit_is_cut_and_flagged(tmp_path):
    """Paragraph text, cell text and table rows past their limits are cut there and flagged truncated.

    A paragraph exactly at the limit comes back whole and unflagged, so the flag means missing content.
    """
    path = tmp_path / "long.docx"
    text_at_limit = "x" * document_inspection.MAX_CHARS_PER_ELEMENT
    row_limit = document_inspection.MAX_TABLE_ROWS_PER_TABLE_ELEMENT
    document = docx.Document()
    document.add_paragraph(text_at_limit)
    document.add_paragraph(text_at_limit + "y")
    document.add_table(rows=1, cols=1).cell(0, 0).text = text_at_limit + "y"
    many_rows = document.add_table(rows=row_limit + 1, cols=1)
    for row_number, cell in enumerate(many_rows.columns[0].cells, start=1):
        cell.text = f"row {row_number}"
    document.save(str(path))

    result = _read_result(path, op="text", element_start=0, element_end=3)
    paragraph_at_limit, long_paragraph, long_cell, long_table = result["elements"]

    assert paragraph_at_limit["text"] == text_at_limit
    assert paragraph_at_limit["truncated"] is False
    assert long_paragraph["text"] == text_at_limit
    assert long_paragraph["truncated"] is True
    assert long_cell["rows"] == [[text_at_limit]]
    assert long_cell["truncated"] is True
    assert len(long_table["rows"]) == row_limit
    assert long_table["rows"][-1] == [f"row {row_limit}"]
    assert long_table["truncated"] is True


def test_encrypted_pdf_returns_structured_error_without_guessing_content(tmp_path):
    """A PDF requiring an unknown password returns encrypted_pdf for metadata and text requests,
    and each result holds only the file's identity and the failure, with no field for content."""
    source = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(source)
    encrypted = tmp_path / "encrypted.pdf"
    _write_encrypted_pdf(encrypted, source)

    metadata_result = _read_result(encrypted)
    text_result = _read_result(encrypted, op="text", page_start=1, page_end=1)

    for result in (metadata_result, text_result):
        assert result["status"] == "error"
        assert result["error"]["code"] == "encrypted_pdf"
        assert set(result) <= {"status", "file", "size_bytes", "error"}
        assert set(result["error"]) <= {"code", "message"}


@pytest.mark.parametrize(
    ("filename", "write_fixture"),
    [
        ("malformed.pdf", lambda path: path.write_bytes(b"%PDF-1.4\ngarbage" + b"\x00" * 20)),
        ("malformed.docx", lambda path: path.write_bytes(b"not a zip at all")),
        ("unreadable.docx", _write_docx_with_unreadable_members),
    ],
)
def test_malformed_pdf_and_docx_return_structured_errors(tmp_path, filename, write_fixture):
    """Each file that fails to parse returns the code for its own format: a PDF without a usable
    structure, a DOCX that is not a zip, and a DOCX zip whose members are not a Word document."""
    expected_codes = {
        "malformed.pdf": "malformed_pdf",
        "malformed.docx": "invalid_docx_container",
        "unreadable.docx": "malformed_docx",
    }
    path = tmp_path / filename
    write_fixture(path)

    result = _read_result(path)

    assert result["status"] == "error"
    assert result["error"]["code"] == expected_codes[filename]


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


def test_mixed_pdf_reports_no_extractable_text_only_for_its_raster_page(tmp_path):
    """A raster page followed by a text page has extractable text as a document, yet selecting
    the raster page alone fails and selecting the text page alone returns its text."""
    path = tmp_path / "mixed.pdf"
    _write_image_then_text_pdf(path)

    metadata = _read_result(path)
    raster_page = _read_result(path, op="text", page_start=1, page_end=1)
    text_page = _read_result(path, op="text", page_start=2, page_end=2)

    assert metadata["extractable_text"] is True
    assert raster_page["status"] == "error"
    assert raster_page["error"]["code"] == "no_extractable_text"
    assert text_page["status"] == "ok"
    assert _numbered_text(text_page) == [(2, FACT_PARAGRAPH)]


def test_selection_out_of_range_returns_structured_error(tmp_path):
    """A selection that starts before, starts after, ends after or runs backwards within the
    three pages of a PDF or the four elements of a DOCX is rejected rather than clipped."""
    pdf_path = tmp_path / "sentinel.pdf"
    _write_sentinel_pdf(pdf_path)
    docx_path = tmp_path / "sentinel.docx"
    _write_sentinel_docx(docx_path)

    for page_start, page_end in [(5, 5), (4, 4), (2, 4), (3, 2), (0, 1)]:
        result = _read_result(pdf_path, op="text", page_start=page_start, page_end=page_end)
        assert result["status"] == "error", (page_start, page_end)
        assert result["error"]["code"] == "selection_out_of_range"

    for element_start, element_end in [(4, 4), (2, 4), (3, 2), (-1, 1)]:
        result = _read_result(docx_path, op="text", element_start=element_start, element_end=element_end)
        assert result["status"] == "error", (element_start, element_end)
        assert result["error"]["code"] == "selection_out_of_range"


def test_resource_limit_rejects_a_request_wider_than_the_per_call_cap(tmp_path):
    """A page range within the document but one page wider than the per-call cap is rejected,
    distinct from a range that falls outside the document's real page count. A range of
    exactly the cap is returned in full, even though it ends past the cap's page number."""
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
    at_cap = _read_result(
        path, op="text", page_start=5,
        page_end=document_inspection.MAX_PAGES_PER_TEXT_REQUEST + 4,
    )

    assert over_cap["status"] == "error"
    assert over_cap["error"]["code"] == "resource_limit"
    assert at_cap["status"] == "ok"
    assert len(at_cap["pages"]) == document_inspection.MAX_PAGES_PER_TEXT_REQUEST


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
    """The bound executor reads exactly the requested pages of a nested workspace-relative path,
    and refuses a document in a sibling directory by relative or absolute path."""
    data_dir = tmp_path / "data"
    nested_dir = data_dir / "reports"
    nested_dir.mkdir(parents=True)
    _write_sentinel_pdf(nested_dir / "report.pdf")
    sibling_document = tmp_path / "data-private" / "report.pdf"
    sibling_document.parent.mkdir()
    _write_sentinel_pdf(sibling_document)
    workspace_store = tmp_path / "store" / "scientific-workspace"
    workspace_store.mkdir(parents=True)
    store = KnowledgeStore(str(workspace_store / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(tmp_path / "schemas"),
    )

    first_page = json.loads(executors["inspect_document"](
        file_path="reports/report.pdf",
        op="text",
        page_start=1,
        page_end=1,
    ))
    last_two_pages = json.loads(executors["inspect_document"](
        file_path="reports/report.pdf",
        op="text",
        page_start=2,
        page_end=3,
    ))

    assert first_page["status"] == "ok"
    assert _numbered_text(first_page) == [(1, FACT_PAGE_1)]
    assert last_two_pages["status"] == "ok"
    assert _numbered_text(last_two_pages) == [(2, FILLER_PAGE_2), (3, FACT_PAGE_3)]
    for outside_path in ("../data-private/report.pdf", str(sibling_document)):
        with pytest.raises(DataPathEscapeError):
            executors["inspect_document"](file_path=outside_path, op="text")
