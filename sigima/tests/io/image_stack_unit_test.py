# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Tests for the selection of images in files holding several images."""

from __future__ import annotations

from pathlib import Path
from struct import pack_into

import imageio.v3 as iio
import numpy as np
import pytest
import skimage.io
import tifffile
from guidata.config import ValidationMode, temporary_validation_mode

from sigima.io import (
    ImageStackImportParam,
    ImageStackInfo,
    get_image_stack_info,
    read_image,
    read_images,
)
from sigima.io.base import FormatInfo
from sigima.io.image import funcs
from sigima.io.image.base import MultipleImagesFormatBase
from sigima.tests.helpers import get_test_fnames
from sigima.worker import TextCallbackWorker

STACK = np.arange(5 * 3 * 4, dtype=np.uint16).reshape(5, 3, 4)


class FakeStackFormatBase(MultipleImagesFormatBase):
    """Multi-image format returning a constant stack (not registered)."""

    FORMAT_INFO = FormatInfo(name="Fake", extensions="*.fake", readable=True)
    reads = 0

    @staticmethod
    def read_data(filename: str) -> np.ndarray:
        FakeStackFormatBase.reads += 1
        return STACK


@pytest.fixture(name="fmt")
def fixture_fmt() -> FakeStackFormatBase:
    """Fake multi-image format."""
    FakeStackFormatBase.reads = 0
    return FakeStackFormatBase()


def test_param_create() -> None:
    """A single image is selected by default, unknown arguments are refused."""
    param = ImageStackImportParam.create(3)
    assert (param.first_slice, param.last_slice) == (3, 3)
    param = ImageStackImportParam.create(first_slice=1, last_slice=4)
    assert (param.first_slice, param.last_slice) == (1, 4)
    with pytest.raises(TypeError, match="first"):
        ImageStackImportParam.create(first=1)


@pytest.mark.parametrize(
    ("default_range", "count", "expected"),
    [("all", 5, (0, 4)), ("center", 5, (2, 2)), ("center", 4, (2, 2))],
)
def test_info_default_selection(
    default_range: str, count: int, expected: tuple[int, int]
) -> None:
    """Default selection follows the format suggestion."""
    info = ImageStackInfo(
        "f", "Fake", 4, 3, count, "uint8", "float32", default_range=default_range
    )
    assert info.default_selection == expected
    assert info.is_stack
    assert info.slice_nbytes == 4 * 3 * 4


def test_read_all_without_param(fmt: FakeStackFormatBase) -> None:
    """Every image is read once, with its index in the title and metadata."""
    images = fmt.read("a.fake")
    assert fmt.reads == 1
    assert [image.title for image in images] == [f"a.fake {i:02d}" for i in range(5)]
    for index, (image, data) in enumerate(zip(images, STACK)):
        np.testing.assert_array_equal(image.data, data)
        assert image.metadata["stack"] == {"index": index, "count": 5, "axis": "frame"}


def test_read_range(fmt: FakeStackFormatBase) -> None:
    """A range keeps the indices of the file."""
    param = ImageStackImportParam.create(first_slice=2, last_slice=3)
    images = fmt.read("a.fake", param=param)
    assert [image.title for image in images] == ["a.fake 02", "a.fake 03"]
    assert [image.metadata["stack"]["index"] for image in images] == [2, 3]
    np.testing.assert_array_equal(images[1].data, STACK[3])
    assert all(not np.shares_memory(image.data, STACK) for image in images)
    assert not np.shares_memory(fmt.read_first("a.fake").data, STACK)
    assert fmt.read_first("a.fake").title == "a.fake 00"


@pytest.mark.parametrize(
    ("first", "last"), [(-1, 0), (3, 2), (0, 5), (1.0, 2), (1, "2")]
)
def test_invalid_range(fmt: FakeStackFormatBase, first, last) -> None:
    """Invalid ranges are refused."""
    param = ImageStackImportParam()
    with temporary_validation_mode(ValidationMode.DISABLED):
        param.first_slice, param.last_slice = first, last
    with pytest.raises(ValueError, match="Invalid image selection"):
        fmt.read("a.fake", param=param)


def test_invalid_param_type(fmt: FakeStackFormatBase) -> None:
    """Parameters of another kind are refused."""
    with pytest.raises(TypeError, match="ImageStackImportParam"):
        fmt.read("a.fake", param=FormatInfo())


def test_cancel_returns_no_image(
    fmt: FakeStackFormatBase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling stops the reading and returns no image."""
    worker = TextCallbackWorker()
    progress = []

    def cancel_on_progress(value: float) -> None:
        progress.append(value)
        worker.cancel()

    monkeypatch.setattr(worker, "set_progress", cancel_on_progress)
    assert not fmt.read("a.fake", worker=worker)
    assert progress == [1 / 5]


def test_single_image_has_no_stack_metadata(tmp_path: Path) -> None:
    """Single images are not stacks: no info, no metadata."""
    path = tmp_path / "image.png"
    skimage.io.imsave(path, np.zeros((4, 5), dtype=np.uint8), check_contrast=False)
    assert get_image_stack_info(str(path)) is None
    assert "stack" not in read_image(str(path)).metadata


def test_sif_stack_info() -> None:
    """SIF files are described as stacks of frames."""
    fname = get_test_fnames("*.sif", "image_formats/sif_reader")[0]
    info = get_image_stack_info(fname)
    images = read_images(fname)
    assert info is not None and info.axis == "frame"
    assert info.slice_count == len(images)
    assert (info.height, info.width) == images[0].data.shape
    np.testing.assert_array_equal(read_image(fname).data, images[0].data)


# Partial reading --------------------------------------------------------------


def test_spe_reads_only_selected_frames(tmp_path, monkeypatch) -> None:
    """SPE inspection reads only the header, followed by indexed frame reads."""
    spe = pytest.importorskip("imageio.plugins.spe")
    path = str(tmp_path / "stack.spe")
    header = bytearray(4100)
    for dtype, offset, value in [
        ("<H", 42, 4),
        ("<h", 108, 3),
        ("<H", 656, 3),
        ("<i", 1446, len(STACK)),
        ("<f", 1992, 2.5),
    ]:
        pack_into(dtype, header, offset, value)
    Path(path).write_bytes(header + STACK.astype("<u2").tobytes())
    read = spe.SpePlugin.read
    decoded = []

    def record_frame(plugin, *, index=...):
        decoded.append(index)
        return read(plugin, index=index)

    monkeypatch.setattr(spe.SpePlugin, "read", record_frame)
    info = get_image_stack_info(path)
    assert not decoded
    assert info is not None and info.partial_read and info.slice_count == len(STACK)
    images = read_images(path, param=ImageStackImportParam.create(2, 3))
    assert decoded == [2, 3]
    assert images[0].metadata["stack"] == {"index": 2, "count": 5, "axis": "frame"}
    np.testing.assert_array_equal([image.data for image in images], STACK[2:4])


def test_imageio_tiff_reads_selected_pages_of_first_series(
    tmp_path, monkeypatch
) -> None:
    """The indexed reader preserves the series chosen by imageio's full read."""
    pytest.importorskip("imageio.plugins.tifffile_v3")
    path = str(tmp_path / "stack.rec")
    with tifffile.TiffWriter(path) as writer:
        writer.write(STACK, photometric="minisblack")
        writer.write(np.zeros((2, 2), dtype=np.uint16))
    expected = iio.imread(path)
    asarray = tifffile.TiffPage.asarray
    decoded = []

    def record_page(page, **kwargs):
        decoded.append(page.index)
        return asarray(page, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_page)
    info = get_image_stack_info(path)
    assert not decoded
    assert info is not None and info.partial_read and info.slice_count == len(STACK)
    images = read_images(path, param=ImageStackImportParam.create(2, 3))
    assert decoded == [2, 3]
    np.testing.assert_array_equal([image.data for image in images], expected[2:4])


def test_imageio_rgb_page_is_not_a_stack(tmp_path) -> None:
    """An explicit TIFF sample axis is not a frame axis."""
    pytest.importorskip("imageio.plugins.tifffile_v3")
    path = str(tmp_path / "rgb.gel")
    rgb = np.stack([STACK[0], STACK[0] + 3, STACK[0] + 6], axis=-1)
    tifffile.imwrite(path, rgb, photometric="rgb")
    info = get_image_stack_info(path)
    assert info is not None and not info.is_stack
    (image,) = read_images(path)
    np.testing.assert_array_equal(image.data, STACK[0] + 3)
    assert "stack" not in image.metadata


def test_imageio_tiff_falls_back_for_unqualified_layout(tmp_path) -> None:
    """A layout not qualified for selective reads keeps the full-decode path."""
    pytest.importorskip("imageio.plugins.tifffile_v3")
    path = str(tmp_path / "stack.ome.gel")
    tifffile.imwrite(
        path, STACK, ome=True, metadata={"axes": "TYX"}, photometric="minisblack"
    )
    info = get_image_stack_info(path)
    assert info is not None and not info.partial_read
    (image,) = read_images(path, param=ImageStackImportParam.create(2))
    np.testing.assert_array_equal(image.data, STACK[2])
    assert image.data.base is None


def test_tiff_reads_only_selected_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the selected pages of a TIFF stack are decoded."""
    path = str(tmp_path / "stack.tif")
    tifffile.imwrite(path, STACK, photometric="minisblack")
    info = get_image_stack_info(path)
    assert info == ImageStackInfo(
        path, "TIFF", 4, 3, 5, "uint16", "uint16", axis="page"
    )
    asarray = tifffile.TiffPage.asarray
    decoded = []

    def record_page(page: tifffile.TiffPage) -> np.ndarray:
        decoded.append(page.index)
        return asarray(page)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", record_page)
    param = ImageStackImportParam.create(first_slice=1, last_slice=3)
    images = read_images(path, param=param)
    assert decoded == [1, 2, 3]
    assert [image.title for image in images] == [
        f"stack.tif {i:02d}" for i in (1, 2, 3)
    ]
    assert images[0].metadata["stack"] == {"index": 1, "count": 5, "axis": "page"}
    np.testing.assert_array_equal(images[2].data, STACK[3])
    decoded.clear()
    np.testing.assert_array_equal(read_image(path).data, STACK[0])
    assert decoded == [0]


def test_single_page_tiff(tmp_path: Path) -> None:
    """A single-page TIFF is not a stack."""
    path = str(tmp_path / "single.tif")
    tifffile.imwrite(path, STACK[0])
    info = get_image_stack_info(path)
    assert info is not None and not info.is_stack
    (image,) = read_images(path)
    assert image.title == "single.tif"
    assert "stack" not in image.metadata
    with pytest.raises(TypeError, match="does not accept"):
        read_images(str(tmp_path / "x.png"), param=ImageStackImportParam.create(0))


def test_invalid_tiff_stack_info(tmp_path: Path) -> None:
    """An invalid TIFF raises the inspection API's ValueError."""
    path = tmp_path / "invalid.tif"
    path.write_bytes(b"not a TIFF")
    with pytest.raises(ValueError, match="Invalid TIFF file .*invalid.tif"):
        get_image_stack_info(str(path))


def write_sif_with_background(path: Path) -> str:
    """Write a single-frame SIF file followed by a background image."""
    source = get_test_fnames("raman1.sif", "image_formats/sif_reader")[0]
    sif = funcs.SIFFile(source)
    background = np.arange(sif.width * sif.height, dtype=np.float32)
    with open(source, "rb") as file:
        content = file.read()
    trailer = b"\nCounts\n1\n2\n3\n4\n" + background.tobytes()
    path.write_bytes(content + trailer)
    return str(path)


@pytest.mark.parametrize("background", [False, True])
def test_sif_reads_only_selected_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, background: bool
) -> None:
    """SIF frames, background included, are read without decoding the file."""
    if background:
        fname = write_sif_with_background(tmp_path / "background.sif")
    else:
        fname = get_test_fnames("nd_lum_image_no_glue.sif")[0]
    expected = funcs.SIFFile(fname).read()
    assert len(expected) == (2 if background else 10)

    def fail_full_read(_self) -> np.ndarray:
        pytest.fail("SIF frames must be read one by one")

    monkeypatch.setattr(funcs.SIFFile, "read", fail_full_read)
    info = get_image_stack_info(fname)
    assert info.slice_count == len(expected)
    images = read_images(fname)
    np.testing.assert_array_equal([image.data for image in images], expected)
    last = len(expected) - 1
    (image,) = read_images(fname, param=ImageStackImportParam.create(last))
    np.testing.assert_array_equal(image.data, expected[last])
    assert image.title.endswith(f" {last:02d}")


def test_truncated_sif(tmp_path: Path) -> None:
    """A truncated SIF frame gives an explicit error."""
    source = get_test_fnames("nd_lum_image_no_glue.sif")[0]
    sif = funcs.SIFFile(source)
    path = tmp_path / "truncated.sif"
    with open(source, "rb") as file:
        path.write_bytes(file.read(sif.m_offset + sif.width * sif.height * 4 * 3))
    param = ImageStackImportParam.create(first_slice=8, last_slice=9)
    with pytest.raises(ValueError, match="truncated"):
        read_images(str(path), param=param)
