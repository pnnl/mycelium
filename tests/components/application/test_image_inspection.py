"""Test contract: TIFF/OME-TIFF inputs are inspected through bounded deterministic views.

How: write small synthetic TIFF containers and assert validation, OME metadata,
selected-page statistics, thumbnail limits, and pre-decompression resource guards.
Out of scope: semantic image interpretation and pilot-specific scientific joins.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from opal import image_inspection
from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import _list_workspace_files, build_tool_executors


pytestmark = pytest.mark.gate


def _read_result(path, **kwargs) -> dict:
    return json.loads(image_inspection.inspect_image(str(path), **kwargs))


def test_upload_validation_accepts_classic_and_ome_tiff_case_insensitively(tmp_path):
    """Valid TIFF bytes pass for supported filename variants regardless of case."""
    path = tmp_path / "source.tif"
    tifffile.imwrite(path, np.arange(16, dtype=np.uint16).reshape(4, 4))
    data = path.read_bytes()

    image_inspection.validate_image_bytes("IMAGE.TIFF", data)
    image_inspection.validate_image_bytes("IMAGE.OME.TIF", data)


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("image.png", b"not an image", "not a supported TIFF"),
        ("image.tif", b"not a tiff", "valid TIFF or BigTIFF signature"),
        ("image.tif", b"II*\x00broken", "no readable image directories"),
    ],
)
def test_upload_validation_rejects_extension_signature_and_parse_failures(
    filename,
    data,
    message,
):
    """Bad filename, magic, and directory structure each fail before upload writes."""
    with pytest.raises(ValueError, match=message):
        image_inspection.validate_image_bytes(filename, data)


def test_metadata_reports_ome_dimensions_channels_and_physical_sizes(tmp_path):
    """OME metadata exposes bounded dimensions, channels, pixel type, and calibrated size."""
    path = tmp_path / "stack.ome.tiff"
    pixels = np.zeros((2, 3, 8, 10), dtype=np.uint16)
    tifffile.imwrite(
        path,
        pixels,
        ome=True,
        metadata={
            "axes": "ZCYX",
            "PhysicalSizeX": 0.25,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": 0.5,
            "PhysicalSizeYUnit": "µm",
        },
    )

    result = _read_result(path)
    series = result["series"][0]

    assert result["status"] == "ok"
    assert result["container"] == "ome-tiff"
    assert result["ome_xml"]["status"] == "present"
    assert series["axes"] == "ZCYX"
    assert series["dimensions"] == {"Z": 2, "C": 3, "Y": 8, "X": 10}
    assert series["pixel_type"] == "uint16"
    assert series["channel_count"] == 3
    assert series["plane_count"] == 6
    assert series["physical_pixel_sizes"]["X"] == {"value": 0.25, "unit": "µm"}


def test_directory_bound_admits_observed_scils_scale_and_rejects_larger_series():
    """A 20,929-plane SCiLS series fits the bounded metadata path, while a series beyond 25,000 planes is rejected."""
    observed_export = SimpleNamespace(
        series=[SimpleNamespace(pages=range(20_929))],
        pages=[object()],
    )
    oversized_export = SimpleNamespace(
        series=[SimpleNamespace(pages=range(25_001))],
        pages=[object()],
    )

    image_inspection._validate_directory_bounds(observed_export)
    with pytest.raises(ValueError, match="25001 pages; limit is 25000"):
        image_inspection._validate_directory_bounds(oversized_export)


def test_workspace_discovery_classifies_nested_images(tmp_path):
    """Nested TIFFs are classified as images in workspace listings."""
    data_dir = tmp_path / "data"
    nested_dir = data_dir / "batch" / "field"
    nested_dir.mkdir(parents=True)
    tifffile.imwrite(nested_dir / "CELL.OME.TIF", np.zeros((2, 2), dtype=np.uint8))

    listing = _list_workspace_files(str(data_dir), str(tmp_path / "schemas"))

    assert [entry["file"] for entry in listing] == ["batch/field/CELL.OME.TIF"]
    assert listing[0]["kind"] == "image"
    assert listing[0]["profile_state"] == "uninspected"


def test_workspace_executor_resolves_nested_image_and_writes_thumbnail_to_store(tmp_path):
    """The bound executor reads a nested data path and writes its preview under the store."""
    data_dir = tmp_path / "data"
    image_dir = data_dir / "maldi"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "field.ome.tif"
    pixels = np.arange(2 * 3 * 8 * 10, dtype=np.uint16).reshape(2, 3, 8, 10)
    tifffile.imwrite(image_path, pixels, ome=True, metadata={"axes": "ZCYX"})
    workspace_store = tmp_path / "store" / "scientific-workspace"
    workspace_store.mkdir(parents=True)
    store = KnowledgeStore(str(workspace_store / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(tmp_path / "schemas"),
    )

    result = json.loads(executors["inspect_image"](
        file_path="maldi/field.ome.tif",
        op="thumbnail",
        plane_index=2,
        thumbnail_size=64,
    ))
    thumbnail_path = Path(result["thumbnail"]["path"])

    assert result["status"] == "ok"
    assert result["series"][0]["axes"] == "ZCYX"
    assert result["plane_summary"]["mean"] == 199.5
    assert thumbnail_path.is_relative_to(workspace_store / "image_previews")
    assert list(data_dir.rglob("*.png")) == []


def test_metadata_distinguishes_absent_and_malformed_ome_xml(tmp_path):
    """Plain TIFF and malformed OME XML remain parseable with explicit XML states."""
    plain = tmp_path / "plain.tif"
    malformed = tmp_path / "malformed.ome.tif"
    tifffile.imwrite(plain, np.zeros((3, 3), dtype=np.uint8))
    tifffile.imwrite(
        malformed,
        np.zeros((3, 3), dtype=np.uint8),
        description="<OME>",
    )

    plain_result = _read_result(plain)
    malformed_result = _read_result(malformed)

    assert plain_result["ome_xml"] == {"status": "absent"}
    assert malformed_result["ome_xml"]["status"] == "malformed"
    assert "error" in malformed_result["ome_xml"]


def test_non_finite_physical_size_remains_text_without_losing_metadata(tmp_path):
    """A non-finite OME calibration is reported verbatim instead of breaking JSON output."""
    path = tmp_path / "nonfinite.ome.tif"
    ome_xml = """<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT"
        Type="uint8" SizeX="2" SizeY="2" SizeZ="1" SizeC="1" SizeT="1"
        PhysicalSizeX="inf"><Channel ID="Channel:0:0"/>
        <TiffData IFD="0" PlaneCount="1"/>
      </Pixels></Image></OME>"""
    tifffile.imwrite(
        path,
        np.zeros((2, 2), dtype=np.uint8),
        description=ome_xml,
        metadata=None,
    )

    result = _read_result(path)

    assert result["status"] == "ok"
    assert result["series"][0]["physical_pixel_sizes"]["X"]["value"] == "inf"


def test_metadata_inspection_never_decompresses_pixels(tmp_path, monkeypatch):
    """Metadata reads TIFF directories and OME XML without calling page.asarray."""
    path = tmp_path / "metadata-only.ome.tif"
    tifffile.imwrite(
        path,
        np.zeros((2, 3, 8, 10), dtype=np.uint16),
        ome=True,
        metadata={"axes": "ZCYX"},
    )
    decode_calls = []
    original_asarray = tifffile.TiffPage.asarray

    def record_decode(page, *args, **kwargs):
        decode_calls.append(page.index)
        return original_asarray(page, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_decode)

    result = _read_result(path, op="metadata")

    assert result["status"] == "ok"
    assert decode_calls == []


def test_selected_page_summary_reads_only_the_requested_plane(tmp_path):
    """The selected flattened page determines the reported statistics and identity."""
    path = tmp_path / "pages.ome.tif"
    pixels = np.stack([
        np.full((4, 5), 3, dtype=np.uint16),
        np.full((4, 5), 17, dtype=np.uint16),
    ])
    tifffile.imwrite(path, pixels, ome=True, metadata={"axes": "ZYX"})

    result = _read_result(path, op="plane_summary", plane_index=1)

    assert result["selection"]["plane_index"] == 1
    assert result["selection"]["page_shape"] == [4, 5]
    assert result["plane_summary"]["minimum"] == 17.0
    assert result["plane_summary"]["maximum"] == 17.0
    assert "thumbnail" not in result


def test_selected_series_is_independent_from_selected_page(tmp_path):
    """Multi-series TIFF selection reports statistics from the requested series only."""
    path = tmp_path / "series.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.full((3, 4), 5, dtype=np.uint8))
        writer.write(np.full((2, 6), 29, dtype=np.uint8))

    result = _read_result(path, op="plane_summary", series_index=1)

    assert result["series_count"] == 2
    assert result["selection"]["series_index"] == 1
    assert result["plane_summary"]["mean"] == 29.0


def test_thumbnail_writes_a_capped_png_and_returns_only_a_small_grid(tmp_path):
    """Thumbnail output is a bounded derived file plus at most a 32-by-32 grid."""
    path = tmp_path / "wide.tiff"
    preview_dir = tmp_path / "previews"
    pixels = np.arange(400 * 200, dtype=np.uint16).reshape(200, 400)
    tifffile.imwrite(path, pixels)

    result = _read_result(
        path,
        op="thumbnail",
        thumbnail_size=128,
        preview_dir=preview_dir,
    )
    thumbnail = result["thumbnail"]

    assert thumbnail["width"] <= 128
    assert thumbnail["height"] <= 128
    assert thumbnail["grid_width"] <= image_inspection.MAX_PREVIEW_GRID_SIZE
    assert thumbnail["grid_height"] <= image_inspection.MAX_PREVIEW_GRID_SIZE
    assert thumbnail["path"].endswith(".png")
    assert (preview_dir / result["sha256"]).is_dir()


def test_thumbnail_supports_rgb_pages_with_a_grayscale_context_grid(tmp_path):
    """RGB TIFF pages retain color in PNG output while the context grid stays two-dimensional."""
    path = tmp_path / "rgb.tif"
    pixels = np.zeros((12, 20, 3), dtype=np.uint8)
    pixels[..., 0] = 200
    pixels[..., 1] = np.arange(20, dtype=np.uint8)
    tifffile.imwrite(path, pixels, photometric="rgb")

    result = _read_result(path, op="thumbnail", preview_dir=tmp_path / "previews")
    grid = result["thumbnail"]["normalized_uint8_grid"]

    assert result["status"] == "ok"
    assert isinstance(grid[0][0], int)
    assert result["thumbnail"]["grid_width"] <= image_inspection.MAX_PREVIEW_GRID_SIZE


def test_plane_resource_limit_is_checked_before_decompression(tmp_path, monkeypatch):
    """A selected page over the value limit returns resource_limit without decoding it."""
    path = tmp_path / "limited.tif"
    tifffile.imwrite(path, np.arange(16, dtype=np.uint16).reshape(4, 4))
    monkeypatch.setattr(image_inspection, "MAX_PLANE_PIXELS", 15)
    decode_calls = []
    original_asarray = tifffile.TiffPage.asarray

    def record_decode(page, *args, **kwargs):
        decode_calls.append(page.index)
        return original_asarray(page, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_decode)

    result = _read_result(path, op="plane_summary")

    assert result["status"] == "error"
    assert result["error"]["code"] == "resource_limit"
    assert decode_calls == []


def test_integer_summary_avoids_full_plane_finite_mask(tmp_path, monkeypatch):
    """Integer statistics remain exact without applying a full-array finite mask."""
    path = tmp_path / "integers.tif"
    tifffile.imwrite(path, np.arange(16, dtype=np.uint16).reshape(4, 4))
    original_isfinite = image_inspection.np.isfinite

    def reject_integer_mask(values):
        if values.dtype.kind in "bui":
            raise AssertionError("integer planes do not need an isfinite mask")
        return original_isfinite(values)

    monkeypatch.setattr(image_inspection.np, "isfinite", reject_integer_mask)

    result = _read_result(path, op="plane_summary")

    assert result["status"] == "ok"
    assert result["plane_summary"]["mean"] == 7.5
    assert result["plane_summary"]["standard_deviation"] == pytest.approx(
        np.std(np.arange(16, dtype=np.uint16))
    )


def test_out_of_range_series_and_plane_return_structured_errors(tmp_path):
    """Invalid explicit selections report selection_out_of_range rather than raising."""
    path = tmp_path / "single.tif"
    tifffile.imwrite(path, np.zeros((4, 4), dtype=np.uint8))

    series_result = _read_result(path, op="plane_summary", series_index=2)
    plane_result = _read_result(path, op="plane_summary", plane_index=2)

    assert series_result["error"]["code"] == "selection_out_of_range"
    assert plane_result["error"]["code"] == "selection_out_of_range"
