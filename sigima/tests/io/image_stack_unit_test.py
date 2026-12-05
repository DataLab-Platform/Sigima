# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Tests for the selection of images in files holding several images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import skimage.io
from guidata.config import ValidationMode, temporary_validation_mode

from sigima.io import (
    ImageStackImportParam,
    ImageStackInfo,
    get_image_stack_info,
    read_image,
    read_images,
)
from sigima.io.base import FormatInfo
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
