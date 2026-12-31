"""Test contract: TIFF/OME-TIFF inputs are inspected through bounded deterministic views.

How: write small synthetic TIFF containers and assert validation, OME metadata,
selected-page statistics, thumbnail limits, and pre-decompression resource guards.
Out of scope: semantic image interpretation and pilot-specific scientific joins.
"""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image

from opal.agentic_analysis import image_inspection
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import (
    _list_workspace_files,
    build_tool_executors,
    write_browser_uploaded_workspace_file,
)


pytestmark = pytest.mark.gate


def _read_result(path, **kwargs) -> dict:
    return json.loads(image_inspection.inspect_image(str(path), **kwargs))


def _preview_pixels(preview: dict) -> np.ndarray:
    """Decode a reported preview as RGB, failing when its file is not a readable PNG."""
    try:
        with Image.open(preview["path"], formats=["PNG"]) as image:
            return np.asarray(image.convert("RGB")).astype(int)
    except OSError as error:
        pytest.fail(f"The reported preview is not a readable PNG: {error}")


def _make_planes_undecodable(path, planes) -> None:
    """Move each (series, plane) pair past the end of the file so that decoding it fails.

    Unlike damaged pixel bytes, a missing plane fails even when it is uncompressed.
    All offsets move by one multiple of 16 bytes, so planes stay aligned and
    contiguous and a memory-mapped read is attempted instead of being ruled out.
    """
    displacement = 16 * path.stat().st_size
    with tifffile.TiffFile(path, mode="r+") as tif:
        for series_index, plane_index in planes:
            page = tif.series[series_index].pages[plane_index].aspage()
            offsets = page.tags["StripOffsets"]
            offsets.overwrite([offset + displacement for offset in offsets.value])


def test_upload_validation_accepts_classic_and_ome_tiff_case_insensitively(tmp_path):
    """Valid TIFF bytes pass for supported filename variants regardless of case.

    The variants cover the classic and BigTIFF signatures in both byte orders,
    and OME content in each of the two containers.
    """
    variants = [
        ("IMAGE.TIFF", {}),
        ("IMAGE.OME.TIF", {}),
        ("IMAGE.TIF", {"byteorder": ">"}),
        ("IMAGE.TIF", {"bigtiff": True}),
        ("IMAGE.TIFF", {"bigtiff": True, "byteorder": ">"}),
        ("IMAGE.OME.TIF", {"ome": True}),
        ("IMAGE.OME.TIFF", {"ome": True, "bigtiff": True}),
    ]
    path = tmp_path / "source.tif"

    for filename, options in variants:
        tifffile.imwrite(path, np.arange(16, dtype=np.uint16).reshape(4, 4), **options)
        image_inspection.validate_image_bytes(filename, path.read_bytes())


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
    tmp_path,
):
    """Bad filename, magic, and directory structure each fail before upload writes.

    The validator names the cause, and a browser upload of the same bytes is
    refused without leaving a file in the workspace data directory.
    """
    with pytest.raises(ValueError, match=message):
        image_inspection.validate_image_bytes(filename, data)
    with pytest.raises(ValueError):
        write_browser_uploaded_workspace_file(
            data_dir=str(tmp_path),
            filename=filename,
            data=data,
        )
    assert list(tmp_path.iterdir()) == []


def test_metadata_reports_ome_dimensions_channels_and_physical_sizes(tmp_path):
    """OME metadata exposes bounded dimensions, channels, pixel type, and calibrated size.

    Each axis has its own calibration, so a value or unit taken from another axis fails.
    A second file calibrates X alone, and X alone must be reported for it.
    """
    path = tmp_path / "stack.ome.tiff"
    partly_calibrated = tmp_path / "plane.ome.tiff"
    pixels = np.zeros((2, 3, 8, 10), dtype=np.uint16)
    tifffile.imwrite(
        path,
        pixels,
        ome=True,
        metadata={
            "axes": "ZCYX",
            "PhysicalSizeX": 0.25,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": 500.0,
            "PhysicalSizeYUnit": "nm",
            "PhysicalSizeZ": 0.002,
            "PhysicalSizeZUnit": "mm",
        },
    )
    tifffile.imwrite(
        partly_calibrated,
        pixels[0, 0],
        ome=True,
        metadata={"axes": "YX", "PhysicalSizeX": 0.25, "PhysicalSizeXUnit": "µm"},
    )

    result = _read_result(path)
    series = result["series"][0]
    partly_calibrated_series = _read_result(partly_calibrated)["series"][0]

    assert result["status"] == "ok"
    assert result["container"] == "ome-tiff"
    assert result["ome_xml"]["status"] == "present"
    assert series["axes"] == "ZCYX"
    assert series["dimensions"] == {"Z": 2, "C": 3, "Y": 8, "X": 10}
    assert series["pixel_type"] == "uint16"
    assert series["channel_count"] == 3
    assert series["plane_count"] == 6
    assert series["physical_pixel_sizes"]["X"] == {"value": 0.25, "unit": "µm"}
    assert series["physical_pixel_sizes"]["Y"] == {"value": 500.0, "unit": "nm"}
    assert series["physical_pixel_sizes"]["Z"] == {"value": 0.002, "unit": "mm"}
    assert partly_calibrated_series["physical_pixel_sizes"] == {
        "X": {"value": 0.25, "unit": "µm"},
    }


def test_directory_bound_admits_observed_scils_scale_and_rejects_larger_series():
    """A 20,929-plane SCiLS series fits the bounded metadata path, while a series beyond 25,000 planes is rejected.

    A series of exactly 25,000 planes is within the limit and also fits.
    """
    observed_export = SimpleNamespace(
        series=[SimpleNamespace(pages=range(20_929))],
        pages=[object()],
    )
    largest_export = SimpleNamespace(
        series=[SimpleNamespace(pages=range(25_000))],
        pages=[object()],
    )
    oversized_export = SimpleNamespace(
        series=[SimpleNamespace(pages=range(25_001))],
        pages=[object()],
    )

    image_inspection._validate_directory_bounds(observed_export)
    image_inspection._validate_directory_bounds(largest_export)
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
    """The bound executor reads a nested data path and writes a readable preview under the store.

    The selected plane is an 8-by-10 ramp, so its preview keeps that shape and
    brightens from the first pixel to the last.
    """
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
    preview = _preview_pixels(result["thumbnail"])

    assert result["status"] == "ok"
    assert result["series"][0]["axes"] == "ZCYX"
    assert result["plane_summary"]["mean"] == 199.5
    assert thumbnail_path.resolve().is_relative_to((workspace_store / "image_previews").resolve())
    assert list(data_dir.rglob("*.png")) == []
    assert preview.shape[:2] == (8, 10)
    assert preview[0, 0, 0] < preview[-1, -1, 0]


def test_metadata_distinguishes_absent_and_malformed_ome_xml(tmp_path):
    """Plain TIFF and malformed or oversized OME XML remain parseable with explicit XML states.

    Two files left unclosed at different elements must report different errors,
    because one fixed message would not help a user find the fault. OME XML
    longer than 1 MiB is reported as too large although it is well formed.
    """
    plain = tmp_path / "plain.tif"
    malformed = tmp_path / "malformed.ome.tif"
    malformed_later = tmp_path / "malformed-later.ome.tif"
    oversized = tmp_path / "oversized.ome.tif"
    pixels = np.zeros((3, 3), dtype=np.uint8)
    tifffile.imwrite(plain, pixels)
    tifffile.imwrite(malformed, pixels, description="<OME>")
    tifffile.imwrite(malformed_later, pixels, description="<OME>\n<Image>\n<OME>")
    tifffile.imwrite(
        oversized,
        pixels,
        description="<OME>" + " " * 1024 * 1024 + "</OME>",
    )

    plain_result = _read_result(plain)
    malformed_result = _read_result(malformed)
    malformed_later_result = _read_result(malformed_later)
    oversized_result = _read_result(oversized)

    assert plain_result["ome_xml"] == {"status": "absent"}
    assert malformed_result["ome_xml"]["status"] == "malformed"
    assert "error" in malformed_result["ome_xml"]
    assert malformed_later_result["ome_xml"]["status"] == "malformed"
    assert malformed_later_result["ome_xml"] != malformed_result["ome_xml"]
    assert oversized_result["status"] == "ok"
    assert oversized_result["ome_xml"]["status"] == "too_large"


def test_non_finite_physical_size_remains_text_without_losing_metadata(tmp_path):
    """A non-finite OME calibration is reported verbatim instead of breaking JSON output.

    Positive infinity, negative infinity and NaN each keep their text. X and Z
    keep their own units, while Y has no unit in the file and reports its value
    alone.
    """
    path = tmp_path / "nonfinite.ome.tif"
    ome_xml = """<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT"
        Type="uint8" SizeX="2" SizeY="2" SizeZ="1" SizeC="1" SizeT="1"
        PhysicalSizeX="inf" PhysicalSizeXUnit="nm"
        PhysicalSizeY="-INF"
        PhysicalSizeZ="NaN" PhysicalSizeZUnit="cm"><Channel ID="Channel:0:0"/>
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
    assert result["series"][0]["physical_pixel_sizes"] == {
        "X": {"value": "inf", "unit": "nm"},
        "Y": {"value": "-INF"},
        "Z": {"value": "NaN", "unit": "cm"},
    }


@pytest.mark.parametrize("compression", [None, "zlib"], ids=["uncompressed", "compressed"])
def test_metadata_inspection_never_decompresses_pixels(tmp_path, monkeypatch, compression):
    """Metadata reads TIFF directories and OME XML without calling page.asarray or another decoder.

    No plane can be decoded, in an uncompressed or a compressed stack, so
    metadata that needs pixel values from another decoder or a memory map fails
    the inspection. The final plane summary shows that decoding does fail.
    """
    path = tmp_path / "metadata-only.ome.tif"
    tifffile.imwrite(
        path,
        np.zeros((2, 3, 8, 10), dtype=np.uint16),
        ome=True,
        compression=compression,
        metadata={"axes": "ZCYX"},
    )
    _make_planes_undecodable(path, [(0, plane_index) for plane_index in range(6)])
    decode_calls = []
    original_asarray = tifffile.TiffPage.asarray

    def record_decode(page, *args, **kwargs):
        decode_calls.append(page.index)
        return original_asarray(page, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_decode)

    result = _read_result(path, op="metadata")

    assert result["status"] == "ok"
    assert decode_calls == []
    summary_result = _read_result(path, op="plane_summary")
    assert summary_result["error"]["code"] == "decompression_failed"


def test_selected_page_summary_reads_only_the_requested_plane(tmp_path):
    """The selected flattened page determines the reported statistics and identity.

    The planes before and after it cannot be decoded, so reading either one
    fails the inspection.
    """
    path = tmp_path / "pages.ome.tif"
    pixels = np.stack([
        np.full((4, 5), 3, dtype=np.uint16),
        np.full((4, 5), 17, dtype=np.uint16),
        np.full((4, 5), 40, dtype=np.uint16),
    ])
    tifffile.imwrite(
        path,
        pixels,
        ome=True,
        compression="zlib",
        metadata={"axes": "ZYX"},
    )
    _make_planes_undecodable(path, [(0, 0), (0, 2)])

    result = _read_result(path, op="plane_summary", plane_index=1)

    assert result["status"] == "ok"
    assert result["selection"]["plane_index"] == 1
    assert result["selection"]["page_shape"] == [4, 5]
    assert result["plane_summary"]["minimum"] == 17.0
    assert result["plane_summary"]["maximum"] == 17.0
    assert "thumbnail" not in result


@pytest.mark.parametrize("compression", [None, "zlib"], ids=["uncompressed", "compressed"])
def test_selected_series_is_independent_from_selected_page(tmp_path, compression):
    """Multi-series TIFF selection reports statistics from the requested series only.

    The third plane of the second series is requested. No other plane in either
    series can be decoded, so reading one fails the inspection, whether the
    pages are compressed or are uncompressed and open to a memory-mapped read.
    """
    path = tmp_path / "series.tif"
    first_series = np.stack([np.full((3, 4), value, dtype=np.uint8) for value in (5, 6)])
    second_series = np.stack([np.full((2, 6), value, dtype=np.uint8) for value in (29, 31, 37)])
    with tifffile.TiffWriter(path) as writer:
        writer.write(first_series, compression=compression, photometric="minisblack")
        writer.write(second_series, compression=compression, photometric="minisblack")
    _make_planes_undecodable(path, [(0, 0), (0, 1), (1, 0), (1, 1)])

    result = _read_result(path, op="plane_summary", series_index=1, plane_index=2)

    assert result["status"] == "ok"
    assert result["series_count"] == 2
    assert result["selection"]["series_index"] == 1
    assert result["selection"]["plane_index"] == 2
    assert result["plane_summary"]["mean"] == 37.0


def test_thumbnail_writes_a_capped_png_and_returns_only_a_small_grid(tmp_path):
    """Thumbnail output is a readable bounded PNG plus at most a 32-by-32 grid.

    The source brightens downward until its values wrap near row 164 of 200, so
    the middle of the preview is brighter than its top.
    """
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
    preview = _preview_pixels(thumbnail)
    grid_shape = np.shape(thumbnail["normalized_uint8_grid"])

    assert thumbnail["width"] <= 128
    assert thumbnail["height"] <= 128
    assert preview.shape[:2] == (thumbnail["height"], thumbnail["width"])
    assert preview[0].mean() < preview[len(preview) // 2].mean()
    assert thumbnail["grid_width"] <= 32
    assert thumbnail["grid_height"] <= 32
    assert grid_shape == (thumbnail["grid_height"], thumbnail["grid_width"])
    assert thumbnail["path"].endswith(".png")
    assert (preview_dir / result["sha256"]).is_dir()


def test_thumbnail_supports_rgb_pages_with_a_grayscale_context_grid(tmp_path):
    """RGB TIFF pages retain color in PNG output while the context grid stays two-dimensional.

    Red brightens rightward, green downward and blue leftward, so a gray
    preview or one with a lost or exchanged channel breaks a direction. A second
    page whose red and blue channels are constant, and so have no range to
    normalize, must still give a readable full-size thumbnail and a grid that is
    not blank.
    """
    path = tmp_path / "rgb.tif"
    constant_channels_path = tmp_path / "constant-channels.tif"
    pixels = np.zeros((48, 80, 3), dtype=np.uint8)
    pixels[..., 0] = np.arange(80, dtype=np.uint8)
    pixels[..., 1] = np.arange(48, dtype=np.uint8)[:, np.newaxis]
    pixels[..., 2] = np.arange(80, dtype=np.uint8)[::-1]
    constant_channels = pixels.copy()
    constant_channels[..., 0] = 200
    constant_channels[..., 2] = 0
    tifffile.imwrite(path, pixels, photometric="rgb")
    tifffile.imwrite(constant_channels_path, constant_channels, photometric="rgb")

    result = _read_result(path, op="thumbnail", preview_dir=tmp_path / "previews")
    constant_channels_result = _read_result(
        constant_channels_path,
        op="thumbnail",
        preview_dir=tmp_path / "previews",
    )
    grid = result["thumbnail"]["normalized_uint8_grid"]
    red, green, blue = np.moveaxis(_preview_pixels(result["thumbnail"]), -1, 0)

    assert result["status"] == "ok"
    assert red[0, 0] < red[0, -1]
    assert green[0, 0] < green[-1, 0]
    assert blue[0, 0] > blue[0, -1]
    assert np.ndim(grid) == 2
    assert isinstance(grid[0][0], int)
    assert result["thumbnail"]["grid_width"] <= 32
    assert constant_channels_result["status"] == "ok"
    assert _preview_pixels(constant_channels_result["thumbnail"]).shape[:2] == (48, 80)
    assert np.ptp(constant_channels_result["thumbnail"]["normalized_uint8_grid"]) > 0


@pytest.mark.parametrize("compression", [None, "zlib"], ids=["uncompressed", "compressed"])
@pytest.mark.parametrize(
    ("photometric", "shape"),
    [("rgb", (2, 3, 3)), ("minisblack", (3, 6))],
    ids=["rgb", "grayscale"],
)
def test_plane_resource_limit_is_checked_before_decompression(
    tmp_path, monkeypatch, compression, photometric, shape,
):
    """A selected page over the value or byte limit returns resource_limit without decoding it.

    The RGB page has six pixels of three two-byte samples and the grayscale page
    has 18 two-byte pixels, so each decodes to 18 values in 36 bytes. Each
    exceeds a limit of 17 values or of 35 bytes, although the RGB pixel count
    does not, and is accepted when the limits are exactly 18 and 36. The same
    limits hold for an uncompressed page and for a compressed one, whose stored
    size alone would be within them.
    """
    path = tmp_path / "limited.tif"
    pixels = np.zeros(shape, dtype=np.uint16)
    tifffile.imwrite(path, pixels, photometric=photometric, compression=compression)
    decode_calls = []
    original_asarray = tifffile.TiffPage.asarray

    def record_decode(page, *args, **kwargs):
        decode_calls.append(page.index)
        return original_asarray(page, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_decode)

    monkeypatch.setattr(image_inspection, "MAX_PLANE_PIXELS", 17)
    too_many_values = _read_result(path, op="plane_summary")
    monkeypatch.setattr(image_inspection, "MAX_PLANE_PIXELS", 18)
    monkeypatch.setattr(image_inspection, "MAX_DECOMPRESSED_PLANE_BYTES", 35)
    too_many_bytes = _read_result(path, op="plane_summary")
    decodes_over_limit = list(decode_calls)
    monkeypatch.setattr(image_inspection, "MAX_DECOMPRESSED_PLANE_BYTES", 36)
    at_both_limits = _read_result(path, op="plane_summary")

    assert too_many_values["status"] == "error"
    assert too_many_values["error"]["code"] == "resource_limit"
    assert too_many_bytes["status"] == "error"
    assert too_many_bytes["error"]["code"] == "resource_limit"
    assert decodes_over_limit == []
    assert at_both_limits["status"] == "ok"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_integer_summary_avoids_full_plane_finite_mask(tmp_path, monkeypatch, dtype):
    """Integer statistics remain exact without a full-array finite mask or floating-point copy.

    One million one-byte or two-byte values hold 0 to 249 four thousand times
    each, in 34 chunks of which the last is short, with both extremes in a
    middle chunk. The standard deviation must agree to one part in 10^9, because
    dividing by one value fewer changes it by only five parts in 10^7. Peak
    memory stays below the four million bytes that a 32-bit copy needs.
    """
    path = tmp_path / "integers.tif"
    ascending = np.repeat(np.arange(250, dtype=dtype), 4_000)
    tifffile.imwrite(path, np.roll(ascending, 500_000).reshape(1_000, 1_000))
    monkeypatch.setattr(image_inspection, "MAX_SUMMARY_CHUNK_VALUES", 30_000)
    monkeypatch.setattr(image_inspection, "MAX_PERCENTILE_SAMPLE_VALUES", 30_000)
    original_isfinite = image_inspection.np.isfinite

    def reject_integer_mask(values):
        if values.dtype.kind in "bui":
            raise AssertionError("integer planes do not need an isfinite mask")
        return original_isfinite(values)

    monkeypatch.setattr(image_inspection.np, "isfinite", reject_integer_mask)

    tracemalloc.start()
    result = _read_result(path, op="plane_summary")
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result["status"] == "ok"
    assert result["plane_summary"]["mean"] == pytest.approx(124.5, rel=1e-12)
    assert result["plane_summary"]["standard_deviation"] == pytest.approx(
        np.std(np.arange(250)), rel=1e-9
    )
    assert result["plane_summary"]["minimum"] == 0
    assert result["plane_summary"]["maximum"] == 249
    assert result["plane_summary"]["nonzero_count"] == 996_000
    assert peak_bytes < 4_000_000


def test_out_of_range_series_and_plane_return_structured_errors(tmp_path):
    """Invalid explicit selections report selection_out_of_range rather than raising.

    The file has one series of one plane, so only index 0 is valid: a negative
    index does not count from the end, and index 1 is already past it.
    """
    path = tmp_path / "single.tif"
    tifffile.imwrite(path, np.zeros((4, 4), dtype=np.uint8))

    for invalid_index in (-1, 1, 2):
        series_result = _read_result(path, op="plane_summary", series_index=invalid_index)
        plane_result = _read_result(path, op="plane_summary", plane_index=invalid_index)

        assert series_result["status"] == "error"
        assert series_result["error"]["code"] == "selection_out_of_range"
        assert plane_result["status"] == "error"
        assert plane_result["error"]["code"] == "selection_out_of_range"
