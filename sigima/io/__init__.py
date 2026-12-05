# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
I/O (:mod:`sigima.io`)
-----------------------

This package provides input/output functionality for reading and writing
signals and images in various formats. It includes a registry for managing
the available formats and their associated read/write functions.

General purpose I/O functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This package provides functions to read and write signals and images, allowing users
to easily handle different file formats without needing to know the specifics
of each format.

It includes the following main functions:

- :py:func:`read_signals`: Read a list of signals from a file.
- :py:func:`read_signal`: Read a single signal from a file.
- :py:func:`write_signal`: Write a single signal to a file.
- :py:func:`write_signals`: Write a list of signals to a directory.
- :py:func:`read_images`: Read a list of images from a file.
- :py:func:`read_image`: Read a single image from a file.
- :py:func:`write_image`: Write a single image to a file.
- :py:func:`write_images`: Write a list of images to a directory.

.. autofunction:: read_signals
.. autofunction:: read_signal
.. autofunction:: write_signal
.. autofunction:: write_signals
.. autofunction:: read_images
.. autofunction:: read_image
.. autofunction:: write_image
.. autofunction:: write_images

TIFF image import
^^^^^^^^^^^^^^^^^

:py:func:`read_images` returns one image per page of a TIFF stack in file order.
Supported stacks contain a single series of 2D grayscale pages with the same
shape, data type and photometric interpretation, along one stack axis. Pixel
values are preserved exactly. :py:func:`read_image` returns the first image.

Pyramids, multiple series, volumes stored in a single page and color or
multidimensional stacks raise an error instead of returning only part of the
data. Single RGB or RGBA images are still converted to grayscale without
rescaling the intensity range.

RAW image import
^^^^^^^^^^^^^^^^

Headerless RAW files (``*.raw``) do not describe their binary layout. They are read
by passing a :py:class:`RawImageImportParam` instance to :py:func:`read_images` or
:py:func:`read_image`. The parameters define the pixel data type, the image width
and height, the offset to the first image, the number of images, the gap between
consecutive images and the byte order. When ``white_is_zero`` is set, pixel values
are left unchanged and the flag is stored in the image metadata, so that
applications can invert the display. Writing RAW files is not supported.

.. code-block:: python

    from sigima.io import RawImageImportParam, read_images

    param = RawImageImportParam.create(
        dtype="uint16", width=640, height=480, count=4, gap=128
    )
    images = read_images("acquisition.raw", param=param)

.. autodataset:: sigima.io.RawImageImportParam

Multi-image files
^^^^^^^^^^^^^^^^^

Some files hold several images of the same size: slices of a NIfTI volume, pages of
a TIFF stack, frames of an Andor SIF file or of other multi-frame formats. Without
read parameters, :py:func:`read_images` returns all of them, and
:py:func:`read_image` returns only the first one. An
:py:class:`ImageStackImportParam` instance selects a range of images, in the order
of the file: bounds are included and indexed from zero, and one image is returned
per index, by increasing index. NIfTI volumes, TIFF stacks and SIF files decode only
the selected images. :py:func:`get_image_stack_info` describes a file without
decoding its images (for the other multi-frame formats, the file may be read
entirely), e.g. to ask which images to read: it returns None for formats that hold
a single image. Images read from a file holding several images get a ``stack``
metadata entry: their index in the file (``index``), the number of images of the
file (``count``) and the kind of these images (``axis``: ``"slice"``, ``"page"`` or
``"frame"``).

.. code-block:: python

    from sigima.io import ImageStackImportParam, get_image_stack_info, read_images

    info = get_image_stack_info("stack.tif")
    selection = ImageStackImportParam.create(first_slice=2, last_slice=4)
    images = read_images("stack.tif", param=selection)
    assert len(images) == 3

.. autodataset:: sigima.io.ImageStackImportParam
.. autofunction:: get_image_stack_info
.. autoclass:: ImageStackInfo
    :members: axis_label, is_stack, slice_nbytes, default_selection
NIfTI image import
^^^^^^^^^^^^^^^^^^

Single-file NIfTI-1 and NIfTI-2 images (``*.nii`` and ``*.nii.gz``) holding real
scalar values are read when NiBabel is installed (``pip install sigima[neuroimaging]``).
A 2D image (or a volume of a single slice) is read directly. For a 3D volume, a
:py:class:`NiftiImageImportParam` instance selects the slices to read along the third
axis of the file: bounds are included and indexed from zero, and one image is
returned per slice, by increasing index. :py:func:`get_nifti_image_info` returns
the dimensions, data types and spatial unit of a file without reading its voxels,
e.g. to ask for the slice range. Files with four dimensions or more, complex, RGB or
RGBA images and separate ``.hdr``/``.img`` files are refused. Writing NIfTI files
is not supported.

.. code-block:: python

    from sigima.io import NiftiImageImportParam, read_images

    selection = NiftiImageImportParam.create(first_slice=12, last_slice=16)
    images = read_images("volume.nii.gz", param=selection)
    assert len(images) == 5

Slices follow the native axes of the file: they are not necessarily axial, and their
display is not an anatomical orientation. Pixel ``data[j, i]`` of the image of slice
``k`` is voxel ``(i, j, k)`` of the file. Values are those computed by NiBabel,
including the ``scl_slope`` and ``scl_inter`` scaling. They keep their data type
when images support it; otherwise they are converted to a supported type only if no
value changes (e.g. ``int8`` to ``int16``), and the file is refused otherwise.
Non-finite values are kept, and no windowing or clipping is applied.

Each image has local coordinates, with its origin at the center of pixel ``(0, 0)``.
Pixel sizes are the norms of the first two columns of the affine transform of the
file (sform, then qform, as chosen by NiBabel), in the unit declared by the file,
when these columns are orthogonal. Without sform nor qform, the voxel sizes of the
header are used. Otherwise (sheared slice plane, invalid sform, unknown unit), the
image is in pixels and the reason is given in the metadata. The import provenance is
stored in the ``nifti`` metadata of each image: version, shape of the file, slice
index ``slice_index``, stored data type, sform and qform codes, origin of the affine
transform (``affine_source``), affine transform ``affine`` when it is valid,
calibration mode and the reason of a calibration in pixels. The position of voxel
``(i, j, k)`` is ``affine @ [i, j, k, 1]``, in the RAS+ frame and in the declared unit
when the affine transform comes from the sform or qform. The fallback transform
(``affine_source`` is ``"fallback"``) is a convention: it does not give a known
anatomical orientation. These metadata describe the import: they are not updated by
later processing (e.g. cropping or rotation).

.. note::

    Importing a file is not a de-identification procedure: the file name, the source
    path stored in the metadata and the pixels themselves may hold personal data.

.. autodataset:: sigima.io.NiftiImageImportParam
.. autofunction:: get_nifti_image_info
.. autoclass:: NiftiImageInfo
    :members: width, height, slice_count, is_volume, slice_nbytes

Format-aware image export
^^^^^^^^^^^^^^^^^^^^^^^^^

Passing an :py:class:`ImageExportParam` instance to :py:func:`write_image` prepares
the image data for the destination format before writing it: normalization (min-max,
percentile or manual bounds), clipping or rescaling of out-of-range values, handling
of non-finite values, gamma correction, inversion and conversion to a data type
supported by the format. The source image is never modified.

Format-specific writer options (compression, quality, tiling, resolution, delimiter,
precision, etc.) are given in the ``format_options`` dictionary. They are validated
against the capabilities of the destination format, which are described by
:py:func:`get_image_export_capabilities`. :py:func:`prepare_image_export_preview`
returns the data as it will be read back from the exported file (encoded and decoded
in memory for BMP, PNG, JPEG, JPEG 2000 and TIFF files), which is useful to check
the effect of quantization or lossy compression before writing.

.. code-block:: python

    from sigima.io import ImageExportParam, write_image

    param = ImageExportParam()
    param.normalization = "percentile"
    param.target_dtype = "uint8"
    param.format_options = {"compress_level": 9}
    write_image("result.png", image, param)

.. autodataset:: sigima.io.ImageExportParam
.. autofunction:: get_image_export_capabilities
.. autofunction:: get_supported_export_dtypes
.. autofunction:: prepare_image_for_export
.. autofunction:: prepare_image_export_preview
.. autofunction:: validate_image_export_options
.. autofunction:: validate_image_export_configuration
.. autofunction:: get_image_export_writer_kwargs
.. autofunction:: encode_image_export_data
.. autofunction:: write_image_export_data
.. autoclass:: ImageExportCapabilities
.. autoclass:: ImageExportOptionSpec
.. py:data:: ImageExportOptionKind

    Kinds of the format-specific writer options.

.. py:data:: IMAGE_EXPORT_CAPABILITIES
    :type: types.MappingProxyType[str, ImageExportCapabilities]

    Export capabilities of the image formats, by format identifier (see
    :py:func:`get_image_export_capabilities`).

NPZ object archives
^^^^^^^^^^^^^^^^^^^

Signals and images can be serialized to in-memory archives of NumPy arrays and
JSON metadata (NPZ), to transfer them between applications: the Web API of
DataLab and its clients (such as DataLab-Kernel) use this format. Labels, units,
uncertainties, uniform or non-uniform image coordinates and object metadata are
kept; arrays are never pickled. The format (version 1) is described in the
docstring of the ``sigima.io.npz`` module.

.. code-block:: python

    from sigima.io import deserialize_object_from_npz, serialize_object_to_npz

    data = serialize_object_to_npz(image)
    copy = deserialize_object_from_npz(data)

.. autofunction:: serialize_object_to_npz
.. autofunction:: deserialize_object_from_npz

Metadata, ROI and annotation files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The metadata, regions of interest, ROI grid parameters and annotations of signals
and images may be saved to and loaded from JSON files, independently of the data
(see :doc:`annotations` for canonical graphical annotations).

.. autofunction:: write_metadata
.. autofunction:: read_metadata
.. autofunction:: write_roi
.. autofunction:: read_roi
.. autofunction:: write_roi_grid
.. autofunction:: read_roi_grid
.. autofunction:: write_annotations
.. autofunction:: read_annotations

Errors
^^^^^^

.. autoexception:: UnsupportedFormatOperationError

Supported formats
^^^^^^^^^^^^^^^^^

.. autodata:: SIGNAL_FORMAT_INFO

.. autodata:: IMAGE_FORMAT_INFO

Adding new formats
^^^^^^^^^^^^^^^^^^

To add new formats, you can create a new class that inherits from
:py:class:`sigima.io.image.base.ImageFormatBase` (or from
:py:class:`sigima.io.image.base.SingleImageFormatBase` for files holding a single
image) or :py:class:`sigima.io.signal.base.SignalFormatBase` and implement the
required methods.

.. note::

    Thanks to the plugin system, you can add new formats simply by defining a new class
    in a separate module, and it will be automatically discovered and registered, as
    long as it is imported in your application or library.

Example of a new image format plugin:

.. code-block:: python

    import numpy as np

    from sigima.io.base import FormatInfo
    from sigima.io.image.base import SingleImageFormatBase

    class MyImageFormat(SingleImageFormatBase):
        \"\"\"Object representing MyImageFormat image file type\"\"\"

        FORMAT_INFO = FormatInfo(
            name="MyImageFormat",
            extensions="*.myimg",
            readable=True,
            writeable=False,
        )

        @staticmethod
        def read_data(filename: str) -> np.ndarray:
            \"\"\"Read data and return it

            Args:
                filename (str): path to MyImageFormat file

            Returns:
                np.ndarray: image data
            \"\"\"
            # Implement reading logic here
            pass

Format classes are registered in the registries of image and signal formats when
they are defined. A format may be unregistered (e.g. when the plugin defining it is
unloaded) and registered again:

.. code-block:: python

    from sigima.io import ImageIORegistry

    ImageIORegistry.unregister_format(MyImageFormat)
    ImageIORegistry.register_format(MyImageFormat)

.. autoclass:: ImageIORegistry
    :members: get_formats, register_format, unregister_format
.. autoclass:: SignalIORegistry
    :members: get_formats, register_format, unregister_format
"""

from __future__ import annotations

from sigima.io.base import UnsupportedFormatOperationError
from sigima.io.common.objmeta import (
    read_annotations,
    read_graphical_annotations,
    read_metadata,
    read_roi,
    read_roi_grid,
    write_annotations,
    write_graphical_annotations,
    write_metadata,
    write_roi,
    write_roi_grid,
)
from sigima.io.convenience import (
    read_image,
    read_images,
    read_signal,
    read_signals,
    write_image,
    write_images,
    write_signal,
    write_signals,
)
from sigima.io.image import (
    IMAGE_EXPORT_CAPABILITIES,
    ImageExportCapabilities,
    ImageExportOptionKind,
    ImageExportOptionSpec,
    ImageExportParam,
    ImageIORegistry,
    ImageStackImportParam,
    ImageStackInfo,
    NiftiImageImportParam,
    NiftiImageInfo,
    RawImageImportParam,
    encode_image_export_data,
    get_image_export_capabilities,
    get_image_export_writer_kwargs,
    get_image_stack_info,
    get_nifti_image_info,
    get_supported_export_dtypes,
    prepare_image_export_preview,
    prepare_image_for_export,
    validate_image_export_configuration,
    validate_image_export_options,
    write_image_export_data,
)
from sigima.io.npz import deserialize_object_from_npz, serialize_object_to_npz
from sigima.io.signal.base import SignalIORegistry

__all__ = [
    "IMAGE_EXPORT_CAPABILITIES",
    "IMAGE_FORMAT_INFO",
    "SIGNAL_FORMAT_INFO",
    "ImageExportCapabilities",
    "ImageExportOptionKind",
    "ImageExportOptionSpec",
    "ImageExportParam",
    "ImageIORegistry",
    "ImageStackImportParam",
    "ImageStackInfo",
    "NiftiImageImportParam",
    "NiftiImageInfo",
    "RawImageImportParam",
    "SignalIORegistry",
    "UnsupportedFormatOperationError",
    "deserialize_object_from_npz",
    "encode_image_export_data",
    "get_image_export_capabilities",
    "get_image_export_writer_kwargs",
    "get_image_stack_info",
    "get_nifti_image_info",
    "get_supported_export_dtypes",
    "prepare_image_export_preview",
    "prepare_image_for_export",
    "read_annotations",
    "read_graphical_annotations",
    "read_image",
    "read_images",
    "read_metadata",
    "read_roi",
    "read_roi_grid",
    "read_signal",
    "read_signals",
    "serialize_object_to_npz",
    "validate_image_export_configuration",
    "validate_image_export_options",
    "write_annotations",
    "write_graphical_annotations",
    "write_image",
    "write_image_export_data",
    "write_images",
    "write_metadata",
    "write_roi",
    "write_roi_grid",
    "write_signal",
    "write_signals",
]

SIGNAL_FORMAT_INFO = SignalIORegistry.get_format_info(mode="rst")
IMAGE_FORMAT_INFO = ImageIORegistry.get_format_info(mode="rst")
