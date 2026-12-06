# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Image I/O registry
"""

from __future__ import annotations

import abc
import dataclasses
import os.path as osp
from typing import ClassVar, Iterator, Literal, Sequence, cast

import guidata.dataset as gds
import numpy as np
from tifffile import TiffFileError

from sigima.config import _
from sigima.io.base import (
    BaseIORegistry,
    FormatBase,
    IOAction,
    UnsupportedFormatOperationError,
)
from sigima.objects.image import ImageObj, create_image
from sigima.worker import CallbackWorkerProtocol


class ImageIORegistry(BaseIORegistry):
    """Metaclass for registering image I/O handler classes"""

    REGISTRY_INFO: str = _("Image I/O formats")

    _io_format_instances: list[ImageFormatBase] = []

    @classmethod
    def read(
        mcs,
        filename: str,
        worker: CallbackWorkerProtocol | None = None,
        *,
        param: gds.DataSet | None = None,
    ) -> Sequence[ImageObj]:
        """Read image objects from a file.

        Args:
            filename: File name
            worker: Callback worker object
            param: Optional format-specific read parameters

        Returns:
            List of image objects
        """
        fmt = cast(ImageFormatBase, mcs.get_format(filename, IOAction.LOAD))
        if param is None:
            return fmt.read(filename, worker)
        return fmt.read(filename, worker, param=param)

    @classmethod
    def get_filters(mcs, action: IOAction) -> str:
        """Return grouped load filters or format-specific save filters."""
        if action == IOAction.LOAD:
            return super().get_filters(action)
        assert action == IOAction.SAVE
        classic_format_name = "BMP, JPEG, PNG, TIFF, JPEG2000"
        classic_save_filters = (
            "BMP (*.bmp)",
            "JPEG (*.jpg *.jpeg)",
            "PNG (*.png)",
            "TIFF (*.tif *.tiff)",
            "JPEG 2000 (*.jp2)",
        )
        filters = []
        for fmt in mcs.get_formats():
            file_filter = fmt.get_filter(action)
            if file_filter is None:
                continue
            if fmt.info.name == classic_format_name:
                filters.extend(classic_save_filters)
            else:
                filters.append(file_filter)
        return "\n".join(filters)


class ImageFormatBaseMeta(ImageIORegistry, abc.ABCMeta):
    """Mixed metaclass to avoid conflicts"""


class ImageFormatBase(abc.ABC, FormatBase, metaclass=ImageFormatBaseMeta):
    """Base image format object.

    This class is used to define the interface for image I/O formats.
    It is an abstract base class that defines the methods that must be
    implemented by any image format class.
    """

    def validate_read_param(self, param: gds.DataSet | None) -> None:
        """Reject read parameters for formats that do not support them."""
        if param is not None:
            raise TypeError(f"{self.info.name} does not accept read parameters")

    @abc.abstractmethod
    def read(
        self,
        filename: str,
        worker: CallbackWorkerProtocol | None = None,
        *,
        param: gds.DataSet | None = None,
    ) -> Sequence[ImageObj]:
        """Read list of image objects from file

        Args:
            filename: File name
            worker: Callback worker object
            param: Optional format-specific read parameters

        Returns:
            List of image objects
        """

    @abc.abstractmethod
    def write(self, filename: str, obj: ImageObj) -> None:
        """Write data to file

        Args:
            filename: file name
            obj: native object (signal or image)

        Raises:
            NotImplementedError: if format is not supported
        """

    def write_with_options(
        self, filename: str, obj: ImageObj, writer_options: dict[str, object]
    ) -> None:
        """Write an image with format-specific options.

        Args:
            filename: File name
            obj: Image object
            writer_options: Format-specific writer options

        Raises:
            ValueError: If this format does not support writer options
        """
        if writer_options:
            raise ValueError(f"{self.info.name} does not support export options")
        self.write(filename, obj)


class SingleImageFormatBase(ImageFormatBase):
    """Base image format object for single image (e.g., TIFF, PNG, etc.)."""

    @staticmethod
    def create_object(filename: str, index: int | None = None) -> ImageObj:
        """Create empty object

        Args:
            filename: File name
            index: Index of object in file

        Returns:
            Image object
        """
        name = osp.basename(filename)
        if index is not None:
            name += f" {index:02d}"
        return create_image(name, metadata={"source": filename})

    def read(
        self,
        filename: str,
        worker: CallbackWorkerProtocol | None = None,
        *,
        param: gds.DataSet | None = None,
    ) -> list[ImageObj]:
        """Read list of image objects from file

        Args:
            filename: File name
            worker: Callback worker object
            param: Optional format-specific read parameters

        Returns:
            List of image objects
        """
        self.validate_read_param(param)
        return [self._create_image_from_data(filename, self.read_data(filename))]

    def _create_image_from_data(
        self, filename: str, data: np.ndarray, index: int | None = None
    ) -> ImageObj:
        """Create an image and set its LUT range if it has only two values."""
        obj = self.create_object(filename, index)
        obj.data = data
        unique_values = np.unique(data)
        if len(unique_values) == 2:
            # Binary image: set LUT range to unique values
            obj.zscalemin, obj.zscalemax = unique_values.tolist()
        return obj

    @staticmethod
    @abc.abstractmethod
    def read_data(filename: str) -> np.ndarray:
        """Read data and return it

        Args:
            filename: File name

        Returns:
            Image array data
        """

    def write(self, filename: str, obj: ImageObj) -> None:
        """Write data to file

        Args:
            filename: file name
            obj: native object (signal or image)

        Raises:
            NotImplementedError: if format is not supported
        """
        data = obj.data
        self.write_data(filename, data)

    @staticmethod
    def write_data(filename: str, data: np.ndarray) -> None:
        """Write data to file

        Args:
            filename: File name
            data: Image array data
        """
        raise UnsupportedFormatOperationError(f"Writing to {filename} is not supported")


#: Metadata key of the position of an image in the stack it was read from
STACK_METADATA_KEY = "stack"

#: Axes along which the images of a stack are indexed
StackAxis = Literal["slice", "page", "frame"]


class ImageStackImportParam(gds.DataSet, title=_("Image stack import")):
    """Range of images to read from a file holding several images.

    Bounds are included and indexed from zero, in the order of the file: slices of
    a NIfTI volume, pages of a TIFF stack, frames of an Andor SIF file, etc. A single
    image is a range whose bounds are equal.
    """

    first_slice = gds.IntItem(_("First image"), default=0, min=0)
    last_slice = gds.IntItem(_("Last image"), default=0, min=0)

    @staticmethod
    def create(
        first_slice: int = 0, last_slice: int | None = None, **kwargs
    ) -> ImageStackImportParam:
        """Create image stack import parameters.

        Args:
            first_slice: Index of the first image to read.
            last_slice: Index of the last image to read (included). Defaults to
             ``first_slice`` (single image).

        Returns:
            Image stack import parameters.
        """
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected image stack parameters: {names}")
        param = ImageStackImportParam()
        param.first_slice = first_slice
        param.last_slice = first_slice if last_slice is None else last_slice
        return param


@dataclasses.dataclass(frozen=True)
class ImageStackInfo:
    """Description of a file holding one or several images.

    Returned by :func:`sigima.io.get_image_stack_info`, e.g. to ask which images to
    read with :class:`ImageStackImportParam`.

    Attributes:
        filename: File name.
        format_name: Name of the format, e.g. ``"NIfTI-1"``, ``"TIFF"``.
        width: Number of columns of the images.
        height: Number of rows of the images.
        slice_count: Number of images of the file.
        data_dtype: Data type stored in the file.
        image_dtype: Data type of the images read.
        axis: Kind of the images of the stack: ``"slice"``, ``"page"`` or
         ``"frame"``.
        default_range: Selection suggested by default to applications:
         ``"center"`` (central image) or ``"all"`` (every image).
        spatial_unit: Spatial unit declared by the file, empty if unknown.
        details: Optional translated format-specific information.
        partial_read: Whether reading a range avoids decoding unselected images.
    """

    filename: str
    format_name: str
    width: int
    height: int
    slice_count: int
    data_dtype: str
    image_dtype: str
    axis: StackAxis = "frame"
    default_range: Literal["center", "all"] = "all"
    spatial_unit: str = ""
    details: str = ""
    partial_read: bool = True

    @property
    def axis_label(self) -> str:
        """Translated plural name of the images, e.g. ``"slices"``."""
        labels = {"slice": _("slices"), "page": _("pages"), "frame": _("frames")}
        return labels[self.axis]

    @property
    def is_stack(self) -> bool:
        """True if the file holds several images."""
        return self.slice_count > 1

    @property
    def slice_nbytes(self) -> int:
        """Memory size of one image read, in bytes."""
        return self.width * self.height * np.dtype(self.image_dtype).itemsize

    @property
    def default_selection(self) -> tuple[int, int]:
        """First and last indices (included) of the default selection."""
        if self.default_range == "center":
            center = self.slice_count // 2
            return center, center
        return 0, self.slice_count - 1


def get_slice_range(
    info: ImageStackInfo, param: ImageStackImportParam | None
) -> tuple[int, int]:
    """Validate and return the range of images to read.

    Args:
        info: Description of the file.
        param: Range of images, or None to read every image.

    Returns:
        First and last indices (included).

    Raises:
        ValueError: If the range is invalid.
    """
    count = info.slice_count
    if param is None:
        return 0, count - 1
    first, last = param.first_slice, param.last_slice
    if not (
        isinstance(first, (int, np.integer))
        and isinstance(last, (int, np.integer))
        and 0 <= first <= last < count
    ):
        raise ValueError(
            f"Invalid image selection [{first}, {last}] for "
            f"{osp.basename(info.filename)}: indices must satisfy "
            f"0 <= first <= last <= {count - 1}"
        )
    return int(first), int(last)


def iter_slice_indices(
    first: int, last: int, worker: CallbackWorkerProtocol | None
) -> Iterator[int]:
    """Iterate over a range of image indices, reporting progress to the worker.

    Iteration stops, before the next index, when the worker is cancelled.

    Args:
        first: First index.
        last: Last index (included).
        worker: Callback worker object.

    Yields:
        Image indices.
    """
    count = last - first + 1
    for position, index in enumerate(range(first, last + 1)):
        if worker is not None and worker.was_canceled():
            return
        yield index
        if worker is not None:
            worker.set_progress((position + 1) / count)


class ImageStackFormatBase(ImageFormatBase):
    """Base image format object for files holding several images.

    Reading takes an optional :class:`ImageStackImportParam`: without it, every
    image is read. Subclasses describe the file (:meth:`get_stack_info`) and read
    a range of images (:meth:`read_slices`), without full decoding when possible.
    Images of a stack get a ``stack`` metadata entry (``index``, ``count``,
    ``axis``). Cancelling the worker returns no image.
    """

    #: True if :meth:`read_slices` never decodes the images out of the range
    PARTIAL_READ: ClassVar[bool] = False

    def validate_read_param(self, param: gds.DataSet | None) -> None:
        """Accept only image stack import parameters."""
        if param is not None and not isinstance(param, ImageStackImportParam):
            raise TypeError(
                f"{self.info.name} reading requires ImageStackImportParam, "
                f"got {type(param).__name__}"
            )

    @abc.abstractmethod
    def get_stack_info(self, filename: str) -> ImageStackInfo | None:
        """Describe the images of a file without decoding pixels when possible.

        Args:
            filename: File name.

        Returns:
            Description of the file, or None if this format reads it as a single
            image without any selection.
        """

    @abc.abstractmethod
    def read_slices(
        self,
        filename: str,
        info: ImageStackInfo,
        first: int,
        last: int,
        worker: CallbackWorkerProtocol | None = None,
    ) -> list[ImageObj]:
        """Read a range of images of a file.

        Args:
            filename: File name.
            info: Description of the file.
            first: First index.
            last: Last index (included).
            worker: Callback worker object, which may stop the reading.

        Returns:
            Images ``first`` to ``last``, in this order.
        """

    @staticmethod
    def finish_stack(
        info: ImageStackInfo,
        first: int,
        images: list[ImageObj],
        worker: CallbackWorkerProtocol | None,
    ) -> list[ImageObj]:
        """Return the images read, or none if the worker was cancelled.

        Args:
            info: Description of the file.
            first: Index of the first image.
            images: Images read.
            worker: Callback worker object.

        Returns:
            Images with their ``stack`` metadata.
        """
        if worker is not None and worker.was_canceled():
            return []
        if info.is_stack:
            for index, image in enumerate(images, start=first):
                image.metadata[STACK_METADATA_KEY] = {
                    "index": index,
                    "count": info.slice_count,
                    "axis": info.axis,
                }
        return images

    def read(
        self,
        filename: str,
        worker: CallbackWorkerProtocol | None = None,
        *,
        param: gds.DataSet | None = None,
    ) -> list[ImageObj]:
        """Read a range of images of a file, or all of them.

        Args:
            filename: File name.
            worker: Callback worker object.
            param: Range of images (:class:`ImageStackImportParam`), or None to read
             every image.

        Returns:
            Images read, by increasing index, or an empty list if the worker was
            cancelled.

        Raises:
            TypeError: If ``param`` is not an image stack import parameter set.
            ValueError: If the file or the range is invalid.
        """
        self.validate_read_param(param)
        info = self.get_stack_info(filename)
        if info is None:
            raise ValueError(f"{osp.basename(filename)} is not an image stack")
        first, last = get_slice_range(info, param)
        images = self.read_slices(filename, info, first, last, worker)
        return self.finish_stack(info, first, images, worker)

    def read_first(self, filename: str) -> ImageObj:
        """Read only the first image of a file.

        Args:
            filename: File name.

        Returns:
            First image.
        """
        return self.read(filename, param=ImageStackImportParam.create(0))[0]


class MultipleImagesFormatBase(ImageStackFormatBase, SingleImageFormatBase, abc.ABC):
    """Base image format object for multiple images (e.g., SIF or SPE).

    Works with a ``read_data`` function returning a NumPy array of 3 dimensions,
    where the first dimension is the number of images: the file is read entirely,
    then the selected images are kept. Subclasses may read a range of images
    without decoding the others by overriding :meth:`get_stack_info` and
    :meth:`read_slices`, and setting ``PARTIAL_READ``.
    """

    def create_stack_info(self, filename: str, data: np.ndarray) -> ImageStackInfo:
        """Describe the images of an array returned by ``read_data``.

        Args:
            filename: File name.
            data: Image data.

        Returns:
            Description of the file.
        """
        if data.ndim < 2:
            raise ValueError(f"{filename!r} does not contain a 2D image or stack")
        count = data.shape[0] if data.ndim == 3 else 1
        dtype = str(data.dtype)
        return ImageStackInfo(
            filename=filename,
            format_name=self.info.name,
            width=int(data.shape[-1]),
            height=int(data.shape[-2]),
            slice_count=int(count),
            data_dtype=dtype,
            image_dtype=dtype,
            partial_read=False,
        )

    def get_stack_info(self, filename: str) -> ImageStackInfo:
        """Describe the images of a file (reads the whole file).

        Args:
            filename: File name.

        Returns:
            Description of the file.
        """
        return self.create_stack_info(filename, self.read_data(filename))

    def slice_data(
        self,
        filename: str,
        data: np.ndarray,
        first: int,
        last: int,
        worker: CallbackWorkerProtocol | None,
        *,
        copy_frames: bool = False,
    ) -> list[ImageObj]:
        """Create images from the selected range of a decoded array.

        Args:
            filename: File name.
            data: Selected image data (the first frame corresponds to ``first``).
            first: First index.
            last: Last index (included).
            worker: Callback worker object.
            copy_frames: Copy frames to detach them from the full stack.

        Returns:
            Images.
        """
        if data.ndim != 3:
            obj = self.create_object(filename)
            obj.data = data
            return [obj]
        images = []
        for index in iter_slice_indices(first, last, worker):
            obj = self.create_object(filename, index=index)
            frame = data[index - first]
            obj.data = frame.copy() if copy_frames else frame
            images.append(obj)
        return images

    def _select_decoded_frames(
        self,
        filename: str,
        data: np.ndarray,
        first: int,
        last: int,
        worker: CallbackWorkerProtocol | None,
    ) -> list[ImageObj]:
        if data.ndim != 3 or (first == 0 and last == data.shape[0] - 1):
            return self.slice_data(filename, data, first, last, worker)
        return self.slice_data(
            filename, data[first : last + 1], first, last, worker, copy_frames=True
        )

    def read_slices(
        self,
        filename: str,
        info: ImageStackInfo,
        first: int,
        last: int,
        worker: CallbackWorkerProtocol | None = None,
    ) -> list[ImageObj]:
        """Read a range of images of a file (reads the whole file).

        Args:
            filename: File name.
            info: Description of the file.
            first: First index.
            last: Last index (included).
            worker: Callback worker object.

        Returns:
            Images ``first`` to ``last``.
        """
        return self._select_decoded_frames(
            filename, self.read_data(filename), first, last, worker
        )

    def read(
        self,
        filename: str,
        worker: CallbackWorkerProtocol | None = None,
        *,
        param: gds.DataSet | None = None,
    ) -> list[ImageObj]:
        """Read a range of images of a file, or all of them.

        Args:
            filename: File name.
            worker: Callback worker object.
            param: Range of images (:class:`ImageStackImportParam`), or None to read
             every image.

        Returns:
            Images read, by increasing index, or an empty list if the worker was
            cancelled.
        """
        if self.PARTIAL_READ:
            return super().read(filename, worker, param=param)
        self.validate_read_param(param)
        assert param is None or isinstance(param, ImageStackImportParam)
        # Read the file once: it describes the stack and holds every image.
        return self._read_decoded_stack(
            filename, self.read_data(filename), worker, param
        )

    def _read_decoded_stack(
        self,
        filename: str,
        data: np.ndarray,
        worker: CallbackWorkerProtocol | None,
        param: ImageStackImportParam | None,
    ) -> list[ImageObj]:
        """Validate and extract the range from an already decoded array."""
        info = self.create_stack_info(filename, data)
        first, last = get_slice_range(info, param)
        images = self._select_decoded_frames(filename, data, first, last, worker)
        return self.finish_stack(info, first, images, worker)


def get_image_stack_info(filename: str) -> ImageStackInfo | None:
    """Describe the images of a file without decoding them, when possible.

    Args:
        filename: File name.

    Returns:
        Description of the file, or None if its format never holds several images.

    Raises:
        NotImplementedError: If no format reads the file.
        ImportError: If the format requires a missing optional package.
        ValueError: If the file is invalid.
    """
    fmt = ImageIORegistry.get_format(filename, IOAction.LOAD)
    if isinstance(fmt, ImageStackFormatBase):
        try:
            return fmt.get_stack_info(filename)
        except TiffFileError as exc:
            raise ValueError(f"Invalid TIFF file {filename}: {exc}") from exc
    return None
