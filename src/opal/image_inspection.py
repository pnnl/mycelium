"""Create bounded metadata and pixel summaries for TIFF/OME-TIFF and for the
common raster formats (PNG, JPEG), plus a full-resolution (bounded) image
result for genuine visual interpretation by a connected model.

The module validates container structure, extracts bounded series and OME
metadata, and decodes only one explicitly selected TIFF plane (or a whole
raster image) for numeric summaries, a small capped thumbnail preview, or a
vision-resolution image. Resource checks run before pixel decompression.

Start with ``validate_image_bytes`` for TIFF uploads and ``inspect_image``
for workspace files. This module performs no biological or semantic image
interpretation and never calls an LLM: ``op='vision'`` returns real pixel
bytes for whichever model is calling the tool boundary above this module to
interpret — the interpretation itself happens outside this module entirely,
and this module's own JSON return type never changes shape, image content
included, to keep that boundary firm. See ``opal.tool_executors`` for where
those bytes get attached to an actual MCP image content block.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from PIL import Image
import tifffile


MAX_IMAGE_FILE_BYTES = 25 * 1024 * 1024
MAX_OME_XML_BYTES = 1024 * 1024
MAX_SERIES = 64
MAX_PAGES_PER_SERIES = 25_000
MAX_PLANE_PIXELS = 16_777_216
MAX_DECOMPRESSED_PLANE_BYTES = 64 * 1024 * 1024
MAX_THUMBNAIL_SIZE = 256
# Claude's vision processing effectively caps out around this size on the
# long edge -- sending more pixels than this doesn't improve interpretation,
# only payload size. Chosen so op='vision' delivers full interpretive
# quality at a bounded, predictable cost rather than the original file's
# raw resolution.
MAX_VISION_IMAGE_SIZE = 1568
MAX_PREVIEW_GRID_SIZE = 32
MAX_SUMMARY_CHUNK_VALUES = 1_000_000
MAX_PERCENTILE_SAMPLE_VALUES = 1_000_000

_TIFF_MAGICS = (
    b"II*\x00",
    b"MM\x00*",
    b"II+\x00",
    b"MM\x00+",
)
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_TIFF_SUFFIXES = (".ome.tiff", ".ome.tif", ".tiff", ".tif")
_RASTER_SUFFIXES = (".png", ".jpg", ".jpeg")
_IMAGE_SUFFIXES = _TIFF_SUFFIXES + _RASTER_SUFFIXES
_VALID_OPS = {"metadata", "plane_summary", "thumbnail", "vision"}


def is_supported_image_name(filename: str) -> bool:
    """Return whether a filename names a supported image container."""
    return filename.lower().endswith(_IMAGE_SUFFIXES)


def _is_tiff_family(filename: str) -> bool:
    return filename.lower().endswith(_TIFF_SUFFIXES)


def validate_image_bytes(filename: str, data: bytes) -> None:
    """Validate TIFF upload bytes without decompressing pixel planes.

    Raises ``ValueError`` with a user-facing reason when the filename,
    container signature, size, or TIFF directory structure is invalid.

    Upload validation currently covers TIFF/OME-TIFF only. PNG/JPEG files
    already present in a workspace can be read through ``inspect_image``;
    safe *upload* support for those formats is a separate, not-yet-built
    piece of GitLab issue #128 and is intentionally not covered here.
    """
    if not filename.lower().endswith(_TIFF_SUFFIXES):
        raise ValueError(
            f"{filename} is not a supported TIFF or OME-TIFF filename."
        )
    if not data:
        raise ValueError("TIFF upload is empty.")
    if len(data) > MAX_IMAGE_FILE_BYTES:
        raise ValueError(
            f"TIFF upload exceeds the {MAX_IMAGE_FILE_BYTES}-byte file limit."
        )
    if not data.startswith(_TIFF_MAGICS):
        raise ValueError("Upload does not have a valid TIFF or BigTIFF signature.")
    try:
        with tifffile.TiffFile(io.BytesIO(data)) as tif:
            _validate_directory_bounds(tif)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"TIFF container could not be parsed: {error}.") from error


def inspect_image(
    file_path: str,
    *,
    op: str = "metadata",
    series_index: int = 0,
    plane_index: int = 0,
    thumbnail_size: int = MAX_THUMBNAIL_SIZE,
    image_size: int = MAX_VISION_IMAGE_SIZE,
    preview_dir: str | Path | None = None,
) -> str:
    """Return bounded image metadata, one-plane statistics, a small capped
    thumbnail preview, or a vision-resolution image identity.

    ``op='vision'`` writes a preview bounded to ``image_size`` on its long
    edge (same disk-backed pattern as ``op='thumbnail'``, just larger and
    without the numeric grid) and reports its identity in the returned JSON
    — this function's return type is always a plain JSON string, for every
    op, TIFF or raster. Reading those bytes and attaching them to an actual
    model-visible image happens one layer up, in the tool adapter that
    calls this function, never here.

    Expected format and resource failures are returned as structured JSON
    errors rather than raised, for every op.
    """
    path = Path(file_path)
    identity = _file_identity(path)
    try:
        _validate_inspection_request(path, op, thumbnail_size, image_size)
        identity["sha256"] = _sha256_file(path)
        if _is_tiff_family(path.name):
            return _inspect_tiff(
                path, identity, op, series_index, plane_index,
                thumbnail_size, image_size, preview_dir,
            )
        return _inspect_raster(
            path, identity, op, thumbnail_size, image_size, preview_dir,
        )
    except ImageInspectionError as error:
        return _json_error(identity, error.code, str(error))
    except Exception as error:
        return _json_error(identity, "malformed_image", f"Image inspection failed: {error}.")


class ImageInspectionError(ValueError):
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


def _validate_inspection_request(
    path: Path, op: str, thumbnail_size: int, image_size: int
) -> None:
    if op not in _VALID_OPS:
        raise ImageInspectionError(
            "invalid_operation",
            "op must be 'metadata', 'plane_summary', 'thumbnail', or 'vision'.",
        )
    if not is_supported_image_name(path.name):
        raise ImageInspectionError(
            "unsupported_extension",
            f"{path.name} is not a supported TIFF, OME-TIFF, PNG, or JPEG filename.",
        )
    try:
        size_bytes = path.stat().st_size
    except FileNotFoundError as error:
        raise ImageInspectionError("file_not_found", f"{path} does not exist.") from error
    if size_bytes > MAX_IMAGE_FILE_BYTES:
        raise ImageInspectionError(
            "file_too_large",
            f"Image is {size_bytes} bytes; limit is {MAX_IMAGE_FILE_BYTES} bytes.",
        )
    if thumbnail_size < 1 or thumbnail_size > MAX_THUMBNAIL_SIZE:
        raise ImageInspectionError(
            "resource_limit",
            f"thumbnail_size must be between 1 and {MAX_THUMBNAIL_SIZE}.",
        )
    if image_size < 1 or image_size > MAX_VISION_IMAGE_SIZE:
        raise ImageInspectionError(
            "resource_limit",
            f"image_size must be between 1 and {MAX_VISION_IMAGE_SIZE}.",
        )
    with path.open("rb") as file_handle:
        signature = file_handle.read(8)
    if _is_tiff_family(path.name):
        if not signature.startswith(_TIFF_MAGICS):
            raise ImageInspectionError(
                "invalid_tiff_magic",
                "File does not have a valid TIFF or BigTIFF signature.",
            )
    elif not (signature.startswith(_PNG_MAGIC) or signature.startswith(_JPEG_MAGIC)):
        raise ImageInspectionError(
            "invalid_image_magic",
            "File does not have a valid PNG or JPEG signature.",
        )


def _validate_directory_bounds(tif: tifffile.TiffFile) -> None:
    if not tif.series or not tif.pages:
        raise ValueError("TIFF container has no readable image directories.")
    if len(tif.series) > MAX_SERIES:
        raise ValueError(
            f"TIFF has {len(tif.series)} series; limit is {MAX_SERIES}."
        )
    for index, series in enumerate(tif.series):
        if len(series.pages) > MAX_PAGES_PER_SERIES:
            raise ValueError(
                f"TIFF series {index} has {len(series.pages)} pages; "
                f"limit is {MAX_PAGES_PER_SERIES}."
            )


def _bounds_block() -> dict[str, Any]:
    return {
        "max_file_bytes": MAX_IMAGE_FILE_BYTES,
        "max_decompressed_plane_bytes": MAX_DECOMPRESSED_PLANE_BYTES,
        "max_plane_pixels": MAX_PLANE_PIXELS,
        "max_summary_chunk_values": MAX_SUMMARY_CHUNK_VALUES,
        "max_percentile_sample_values": MAX_PERCENTILE_SAMPLE_VALUES,
        "max_thumbnail_size": MAX_THUMBNAIL_SIZE,
        "max_vision_image_size": MAX_VISION_IMAGE_SIZE,
    }


def _inspect_tiff(
    path: Path,
    identity: dict[str, Any],
    op: str,
    series_index: int,
    plane_index: int,
    thumbnail_size: int,
    image_size: int,
    preview_dir: str | Path | None,
) -> str:
    with tifffile.TiffFile(path) as tif:
        _validate_directory_bounds(tif)
        metadata = _metadata_result(tif, identity)
        if op == "metadata":
            return _json_result(metadata)

        page, selection = _select_page(tif, series_index, plane_index)
        plane = _decode_plane(page)
        metadata["selection"] = selection
        metadata["plane_summary"] = _summarize_plane(plane)
        selection_label = f"series-{series_index}-plane-{plane_index}"
        if op == "thumbnail":
            metadata["thumbnail"] = _write_bounded_preview(
                Image.fromarray(_normalize_plane(plane)),
                path, identity, selection_label, thumbnail_size, preview_dir,
                include_grid=True,
            )
        elif op == "vision":
            metadata["vision_image"] = _write_bounded_preview(
                Image.fromarray(_normalize_plane(plane)),
                path, identity, selection_label, image_size, preview_dir,
                include_grid=False,
            )
        return _json_result(metadata)


def _inspect_raster(
    path: Path,
    identity: dict[str, Any],
    op: str,
    thumbnail_size: int,
    image_size: int,
    preview_dir: str | Path | None,
) -> str:
    try:
        image = Image.open(path)
    except Exception as error:
        raise ImageInspectionError(
            "malformed_image", f"Image container could not be opened: {error}."
        ) from error

    with image:
        # Header-only at this point -- PIL defers pixel decoding until an
        # explicit load(), so the pixel-count bound is checked before any
        # decompression happens, same principle as the TIFF path.
        width, height = image.size
        pixel_count = width * height
        if pixel_count > MAX_PLANE_PIXELS:
            raise ImageInspectionError(
                "resource_limit",
                f"Image has {pixel_count} pixels; limit is {MAX_PLANE_PIXELS}.",
            )
        metadata = _raster_metadata_result(image, identity)
        if op == "metadata":
            return _json_result(metadata)

        try:
            image.load()
        except Exception as error:
            raise ImageInspectionError(
                "decompression_failed", f"Image could not be decompressed: {error}."
            ) from error

        array = np.asarray(image)
        if array.nbytes > MAX_DECOMPRESSED_PLANE_BYTES:
            raise ImageInspectionError(
                "resource_limit",
                f"Image requires {array.nbytes} decompressed bytes; "
                f"limit is {MAX_DECOMPRESSED_PLANE_BYTES}.",
            )
        # Whole-image statistic across all channels together (not per-channel)
        # -- a coarse global summary, not a scientific per-band measurement.
        # Photographic files are the target here; use the TIFF path for
        # genuine per-channel scientific arrays.
        metadata["plane_summary"] = _summarize_plane(array)

        if op == "thumbnail":
            metadata["thumbnail"] = _write_bounded_preview(
                image, path, identity, "raster", thumbnail_size, preview_dir,
                include_grid=True,
            )
        elif op == "vision":
            metadata["vision_image"] = _write_bounded_preview(
                image, path, identity, "raster", image_size, preview_dir,
                include_grid=False,
            )
    return _json_result(metadata)


def _raster_metadata_result(image: Image.Image, identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "ok",
        **identity,
        "container": (image.format or "unknown").lower(),
        "mode": image.mode,
        "width": image.width,
        "height": image.height,
        "bounds": _bounds_block(),
    }


def _metadata_result(tif: tifffile.TiffFile, identity: dict[str, Any]) -> dict[str, Any]:
    ome = _parse_ome_metadata(tif.ome_metadata)
    series_metadata = []
    for index, series in enumerate(tif.series):
        ome_pixels = ome["pixels"][index] if index < len(ome["pixels"]) else None
        series_metadata.append(_series_metadata(index, series, ome_pixels))
    container = "ome-tiff" if ome["status"] != "absent" else "tiff"
    return {
        "status": "ok",
        **identity,
        "container": container,
        "ome_xml": {
            "status": ome["status"],
            **({"error": ome["error"]} if ome.get("error") else {}),
        },
        "series_count": len(tif.series),
        "series": series_metadata,
        "bounds": _bounds_block(),
    }


def _parse_ome_metadata(xml: str | None) -> dict[str, Any]:
    if not xml:
        return {"status": "absent", "pixels": []}
    if len(xml.encode("utf-8")) > MAX_OME_XML_BYTES:
        return {
            "status": "too_large",
            "pixels": [],
            "error": f"OME XML exceeds {MAX_OME_XML_BYTES} bytes.",
        }
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as error:
        return {"status": "malformed", "pixels": [], "error": str(error)}
    pixels = []
    for element in root.iter():
        if _local_name(element.tag) != "Pixels":
            continue
        pixels.append(dict(element.attrib))
    return {"status": "present", "pixels": pixels}


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _series_metadata(
    index: int,
    series: tifffile.TiffPageSeries,
    ome_pixels: dict[str, str] | None,
) -> dict[str, Any]:
    axes = str(series.axes)
    shape = [int(value) for value in series.shape]
    dimensions = {axis: size for axis, size in zip(axes, shape)}
    result: dict[str, Any] = {
        "index": index,
        "name": series.name or "",
        "axes": axes,
        "shape": shape,
        "dtype": str(series.dtype),
        "dimensions": dimensions,
        "page_count": len(series.pages),
    }
    if ome_pixels is None:
        result.update({
            "pixel_type": str(series.dtype),
            "dimension_order": axes,
            "channel_count": dimensions.get("C"),
            "plane_count": len(series.pages),
            "physical_pixel_sizes": {},
        })
        return result

    result.update({
        "pixel_type": ome_pixels.get("Type", str(series.dtype)),
        "dimension_order": ome_pixels.get("DimensionOrder", axes),
        "channel_count": _optional_int(ome_pixels.get("SizeC")),
        "plane_count": _ome_plane_count(ome_pixels, len(series.pages)),
        "physical_pixel_sizes": _physical_pixel_sizes(ome_pixels),
    })
    return result


def _optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _ome_plane_count(pixels: dict[str, str], fallback: int) -> int:
    sizes = [_optional_int(pixels.get(f"Size{axis}")) for axis in "ZCT"]
    if any(size is None for size in sizes):
        return fallback
    return math.prod(size for size in sizes if size is not None)


def _physical_pixel_sizes(pixels: dict[str, str]) -> dict[str, Any]:
    sizes: dict[str, Any] = {}
    for axis in "XYZ":
        value = pixels.get(f"PhysicalSize{axis}")
        if value is None:
            continue
        item: dict[str, Any] = {"value": _number_or_text(value)}
        unit = pixels.get(f"PhysicalSize{axis}Unit")
        if unit:
            item["unit"] = unit
        sizes[axis] = item
    return sizes


def _number_or_text(value: str) -> float | str:
    try:
        number = float(value)
    except ValueError:
        return value
    if not math.isfinite(number):
        return value
    return number


def _select_page(
    tif: tifffile.TiffFile,
    series_index: int,
    plane_index: int,
) -> tuple[tifffile.TiffPage, dict[str, Any]]:
    if series_index < 0 or series_index >= len(tif.series):
        raise ImageInspectionError(
            "selection_out_of_range",
            f"series_index {series_index} is outside 0..{len(tif.series) - 1}.",
        )
    series = tif.series[series_index]
    if plane_index < 0 or plane_index >= len(series.pages):
        raise ImageInspectionError(
            "selection_out_of_range",
            f"plane_index {plane_index} is outside 0..{len(series.pages) - 1} "
            f"for series {series_index}.",
        )
    page = series.pages[plane_index]
    selection = {
        "series_index": series_index,
        "plane_index": plane_index,
        "series_axes": str(series.axes),
        "series_shape": [int(value) for value in series.shape],
        "page_shape": [int(value) for value in page.shape],
        "page_dtype": str(page.dtype),
    }
    return page, selection


def _decode_plane(page: tifffile.TiffPage) -> np.ndarray:
    shape = tuple(int(value) for value in page.shape)
    pixel_count = math.prod(shape)
    dtype = np.dtype(page.dtype)
    decompressed_bytes = pixel_count * dtype.itemsize
    if pixel_count > MAX_PLANE_PIXELS:
        raise ImageInspectionError(
            "resource_limit",
            f"Selected plane has {pixel_count} values; limit is {MAX_PLANE_PIXELS}.",
        )
    if decompressed_bytes > MAX_DECOMPRESSED_PLANE_BYTES:
        raise ImageInspectionError(
            "resource_limit",
            f"Selected plane requires {decompressed_bytes} decompressed bytes; "
            f"limit is {MAX_DECOMPRESSED_PLANE_BYTES}.",
        )
    if dtype.kind not in "buif":
        raise ImageInspectionError(
            "unsupported_pixel_type",
            f"Selected plane dtype {dtype} is not numeric.",
        )
    try:
        return np.asarray(page.asarray())
    except Exception as error:
        raise ImageInspectionError(
            "decompression_failed",
            f"Selected plane could not be decompressed: {error}.",
        ) from error


def _summarize_plane(plane: np.ndarray) -> dict[str, Any]:
    values = plane.reshape(-1)
    statistics = _accumulate_plane_statistics(values)
    total = int(values.size)
    finite_count = statistics["finite_count"]
    summary: dict[str, Any] = {
        "value_count": total,
        "finite_count": finite_count,
        "nan_or_infinite_count": total - finite_count,
    }
    if finite_count == 0:
        return summary

    percentile_values = _percentile_sample(values)
    percentiles = np.percentile(percentile_values, [1, 25, 50, 75, 99])
    summary.update({
        "minimum": statistics["minimum"],
        "maximum": statistics["maximum"],
        "mean": statistics["mean"],
        "standard_deviation": math.sqrt(statistics["mean_squared_deviation"]),
        "percentiles": {
            "p01": float(percentiles[0]),
            "p25": float(percentiles[1]),
            "p50": float(percentiles[2]),
            "p75": float(percentiles[3]),
            "p99": float(percentiles[4]),
        },
        "percentile_sample_values": int(percentile_values.size),
        "percentiles_are_approximate": values.size > MAX_PERCENTILE_SAMPLE_VALUES,
        "nonzero_count": statistics["nonzero_count"],
        "nonzero_fraction": statistics["nonzero_count"] / finite_count,
    })
    return summary


def _accumulate_plane_statistics(values: np.ndarray) -> dict[str, Any]:
    finite_count = 0
    mean = 0.0
    mean_squared_deviation = 0.0
    minimum = math.inf
    maximum = -math.inf
    nonzero_count = 0

    for start in range(0, values.size, MAX_SUMMARY_CHUNK_VALUES):
        chunk = values[start:start + MAX_SUMMARY_CHUNK_VALUES]
        if values.dtype.kind == "f":
            chunk = chunk[np.isfinite(chunk)]
        chunk_count = int(chunk.size)
        if chunk_count == 0:
            continue
        numeric = chunk.astype(np.float64, copy=False)
        chunk_mean = float(np.mean(numeric))
        chunk_deviation = float(np.var(numeric)) * chunk_count
        combined_count = finite_count + chunk_count
        delta = chunk_mean - mean
        mean_squared_deviation += chunk_deviation
        mean_squared_deviation += delta * delta * finite_count * chunk_count / combined_count
        mean += delta * chunk_count / combined_count
        finite_count = combined_count
        minimum = min(minimum, float(np.min(chunk)))
        maximum = max(maximum, float(np.max(chunk)))
        nonzero_count += int(np.count_nonzero(chunk))

    return {
        "finite_count": finite_count,
        "mean": mean,
        "mean_squared_deviation": mean_squared_deviation / finite_count
        if finite_count
        else 0.0,
        "minimum": minimum,
        "maximum": maximum,
        "nonzero_count": nonzero_count,
    }


def _percentile_sample(values: np.ndarray) -> np.ndarray:
    step = max(1, math.ceil(values.size / MAX_PERCENTILE_SAMPLE_VALUES))
    sample = values[::step][:MAX_PERCENTILE_SAMPLE_VALUES]
    if values.dtype.kind == "f":
        sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        sample = _first_finite_values(values)
    return sample.astype(np.float64, copy=False)


def _first_finite_values(values: np.ndarray) -> np.ndarray:
    for start in range(0, values.size, MAX_SUMMARY_CHUNK_VALUES):
        chunk = values[start:start + MAX_SUMMARY_CHUNK_VALUES]
        finite = chunk[np.isfinite(chunk)]
        if finite.size:
            return finite[:MAX_PERCENTILE_SAMPLE_VALUES]
    return np.zeros(1, dtype=np.float64)


def _write_bounded_preview(
    image: Image.Image,
    source_path: Path,
    identity: dict[str, Any],
    selection_label: str,
    max_size: int,
    preview_dir: str | Path | None,
    *,
    include_grid: bool,
) -> dict[str, Any]:
    """Resize `image` to fit within max_size on its long edge, write it to
    the bounded preview directory, and report its identity. `include_grid`
    additionally reports a small (<= MAX_PREVIEW_GRID_SIZE) normalized
    grayscale grid for non-visual, numeric-only consumers -- the thumbnail
    op wants this, the larger vision op does not need it and skips the
    extra work.
    """
    resized = image.copy()
    resized.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    if resized.mode not in ("L", "RGB", "RGBA"):
        resized = resized.convert("RGB")

    if preview_dir is None:
        target_root = source_path.parent / ".image_previews"
    else:
        target_root = Path(preview_dir)
    source_hash = str(identity.get("sha256", "unknown"))
    target_dir = target_root / source_hash
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{selection_label}-size-{max_size}.png"
    temporary = target.with_suffix(".png.tmp")
    resized.save(temporary, format="PNG", optimize=True)
    os.replace(temporary, target)

    result: dict[str, Any] = {
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "sha256": _sha256_file(target),
        "width": resized.width,
        "height": resized.height,
    }
    if include_grid:
        grid = _preview_grid(resized)
        result["normalized_uint8_grid"] = grid
        result["grid_width"] = len(grid[0]) if grid else 0
        result["grid_height"] = len(grid)
    return result


def _normalize_plane(plane: np.ndarray) -> np.ndarray:
    squeezed = np.squeeze(plane)
    if squeezed.ndim == 2:
        return _normalize_values(squeezed)
    if squeezed.ndim == 3 and squeezed.shape[-1] in {3, 4}:
        channels = [
            _normalize_values(squeezed[..., index])
            for index in range(squeezed.shape[-1])
        ]
        return np.stack(channels, axis=-1)
    raise ImageInspectionError(
        "unsupported_plane_shape",
        "Thumbnail/vision requires a 2D grayscale or RGB(A) page; "
        f"selected page shape is {plane.shape}.",
    )


def _normalize_values(values: np.ndarray) -> np.ndarray:
    flat_values = values.reshape(-1)
    statistics = _accumulate_plane_statistics(flat_values)
    if statistics["finite_count"] == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    sample = _percentile_sample(flat_values)
    low, high = np.percentile(sample, [1, 99])
    if high <= low:
        low = statistics["minimum"]
        high = statistics["maximum"]
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)

    normalized = np.empty(flat_values.shape, dtype=np.uint8)
    scale = 255.0 / (high - low)
    for start in range(0, flat_values.size, MAX_SUMMARY_CHUNK_VALUES):
        stop = start + MAX_SUMMARY_CHUNK_VALUES
        chunk = flat_values[start:stop].astype(np.float64, copy=True)
        np.nan_to_num(chunk, copy=False, nan=low, posinf=high, neginf=low)
        np.clip(chunk, low, high, out=chunk)
        chunk -= low
        chunk *= scale
        np.rint(chunk, out=chunk)
        normalized[start:stop] = chunk.astype(np.uint8)
    return normalized.reshape(values.shape)


def _preview_grid(image: Image.Image) -> list[list[int]]:
    preview = image.convert("L")
    preview.thumbnail(
        (MAX_PREVIEW_GRID_SIZE, MAX_PREVIEW_GRID_SIZE),
        Image.Resampling.BILINEAR,
    )
    return np.asarray(preview, dtype=np.uint8).tolist()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_result(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=2, allow_nan=False)


def _json_error(identity: dict[str, Any], code: str, message: str) -> str:
    return _json_result({
        "status": "error",
        **identity,
        "error": {"code": code, "message": message},
    })
