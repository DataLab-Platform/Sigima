# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Tests for TIFF stack import."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from sigima.io import ImageIORegistry, read_image, read_images
from sigima.io.image.formats import ClassicsImageFormat
from sigima.worker import TextCallbackWorker


@pytest.mark.parametrize("width", [80, 2, 3, 4])
def test_read_grayscale_tiff_stack(tmp_path: Path, width: int) -> None:
    """Read every grayscale page without mistaking its width for color channels."""
    stack = np.arange(5 * 64 * width, dtype=np.uint16).reshape(5, 64, width) + 1000
    path = tmp_path / "stack.TIFF"
    tifffile.imwrite(path, stack, photometric="minisblack")

    images = read_images(str(path))

    assert len(images) == len(stack)
    for index, (image, frame) in enumerate(zip(images, stack)):
        assert image.data.dtype == frame.dtype
        np.testing.assert_array_equal(image.data, frame)
        assert image.title == f"{path.name} {index:02d}"
        assert image.metadata["source"] == str(path)
    np.testing.assert_array_equal(read_image(str(path)).data, stack[0])
    with pytest.raises(ValueError, match="use read_images"):
        ClassicsImageFormat.read_data(str(path))


@pytest.mark.parametrize("options", [{"imagej": True}, {"ome": True}])
def test_read_tiff_stack_with_depth_axis(
    tmp_path: Path, options: dict[str, bool]
) -> None:
    """Read explicit depth stacks, including those exposed via TIFF frames."""
    stack = np.arange(5 * 12 * 16, dtype=np.uint16).reshape(5, 12, 16)
    path = tmp_path / "depth.tif"
    tifffile.imwrite(
        path, stack, photometric="minisblack", metadata={"axes": "ZYX"}, **options
    )

    np.testing.assert_array_equal(
        [image.data for image in read_images(str(path))], stack
    )


@pytest.mark.parametrize("planar", [False, True])
def test_read_color_tiff_with_explicit_sample_axis(
    tmp_path: Path, planar: bool
) -> None:
    """Use the sample axis when the image width also looks like a channel count."""
    path = tmp_path / "color.tiff"
    rgb = np.broadcast_to(np.array([300, 1500, 2402], dtype=np.uint16), (8, 4, 3))
    data = np.dstack((rgb, np.full((8, 4), 65535, dtype=np.uint16))) if planar else rgb
    tifffile.imwrite(
        path,
        np.moveaxis(data, -1, 0) if planar else data,
        photometric="rgb",
        planarconfig="separate" if planar else "contig",
    )

    (image,) = read_images(str(path))

    assert image.title == path.name
    assert image.data.dtype == np.uint16
    np.testing.assert_array_equal(image.data, np.full((8, 4), 1401))
    np.testing.assert_array_equal(ClassicsImageFormat.read_data(str(path)), image.data)


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ("series", "exactly one image series"),
        ("pyramid", "pyramids|sub-IFDs"),
        ("multiple-axes", "one axis of 2D pages"),
        ("volume", "one axis of 2D pages"),
    ],
)
def test_reject_unsupported_tiff_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, message: str
) -> None:
    """Reject unsupported layouts without decoding the first image."""
    path = tmp_path / f"{layout}.tif"
    plane = np.zeros((8, 12), dtype=np.uint16)
    if layout in ("series", "pyramid"):
        with tifffile.TiffWriter(path) as writer:
            writer.write(plane, subifds=1 if layout == "pyramid" else None)
            writer.write(plane[::2, ::2], subfiletype=1 if layout == "pyramid" else 0)
    elif layout == "multiple-axes":
        tifffile.imwrite(
            path,
            np.broadcast_to(plane, (2, 5, *plane.shape)),
            imagej=True,
            metadata={"axes": "TZYX"},
        )
    else:
        tifffile.imwrite(
            path,
            np.broadcast_to(plane, (5, *plane.shape)),
            photometric="minisblack",
            volumetric=True,
        )

    def fail_if_decoded(_page: tifffile.TiffPage) -> None:
        pytest.fail("An unsupported TIFF layout must not decode pixels")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", fail_if_decoded)
    with pytest.raises(ValueError, match=message) as exc_info:
        read_images(str(path))
    assert path.name in str(exc_info.value)


def test_cancel_tiff_stack_read_before_next_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report progress and stop decoding as soon as the worker is canceled."""
    stack = np.arange(5 * 12, dtype=np.uint16).reshape(5, 4, 3)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, stack, photometric="minisblack")
    worker = TextCallbackWorker()
    asarray = tifffile.TiffPage.asarray
    decoded = []

    def record_page(page: tifffile.TiffPage) -> np.ndarray:
        decoded.append(page.index)
        return asarray(page)

    def cancel_on_progress(progress: float) -> None:
        assert progress == 1 / len(stack)
        worker.cancel()

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_page)
    monkeypatch.setattr(worker, "set_progress", cancel_on_progress)

    (image,) = ImageIORegistry.read(str(path), worker=worker)

    assert decoded == [0]
    np.testing.assert_array_equal(image.data, stack[0])
