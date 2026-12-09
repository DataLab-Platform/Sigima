# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""NIfTI image import (single-file NIfTI-1 and NIfTI-2, ``*.nii`` and ``*.nii.gz``).

2D images are read directly. Slices of 3D volumes are read along the third axis of
the file, as stored: they are not necessarily axial and their display is not an
anatomical orientation. They are selected with
:class:`sigima.io.ImageStackImportParam`. Reading requires NiBabel
(``pip install sigima[neuroimaging]``): without it, the format is not registered.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os.path as osp
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

from sigima.config import _
from sigima.io.base import FormatInfo, UnsupportedFormatOperationError
from sigima.io.image.base import (
    ImageStackFormatBase,
    ImageStackInfo,
    iter_slice_indices,
)
from sigima.objects.image import ImageObj, create_image
from sigima.worker import CallbackWorkerProtocol

if TYPE_CHECKING:
    import nibabel as nib

__all__ = ["NiftiImageFormat"]

#: Tolerance on the normalized dot product of the two in-plane axes of the affine
#: transform under which they are considered orthogonal
ORTHOGONALITY_TOLERANCE = 1e-6

#: Metadata key of the NIfTI import provenance
NIFTI_METADATA_KEY = "nifti"

NIBABEL_REQUIRED = (
    "Reading NIfTI files requires NiBabel: install it with "
    "'pip install sigima[neuroimaging]' (or 'pip install nibabel')"
)

#: Spatial units of NiBabel and their DataLab notation
SPATIAL_UNITS = {"meter": "m", "mm": "mm", "micron": "µm"}

#: Conversion of the data types not supported by images, accepted only when the
#: values are preserved exactly
CONVERTED_DTYPES = {
    np.dtype(np.int8): np.dtype(np.int16),
    np.dtype(np.uint32): np.dtype(np.float64),
    np.dtype(np.int64): np.dtype(np.float64),
    np.dtype(np.uint64): np.dtype(np.float64),
    np.dtype(np.longdouble): np.dtype(np.float64),
}

#: Header sizes of NIfTI-1 and NIfTI-2 files, by version
HEADER_SIZES = {348: 1, 540: 2}
#: Number of bytes holding the header size and magic string of both versions
HEADER_PREFIX_SIZE = 348


@dataclasses.dataclass(frozen=True)
class NiftiCalibration:
    """Local calibration of the imported slices.

    Attributes:
        dx: Pixel size along X.
        dy: Pixel size along Y.
        unit: Unit of the coordinates.
        mode: ``"affine"`` (affine transform), ``"pixdim"`` (voxel sizes of the
         header, without any transform) or ``"pixel"`` (pixel units).
        reason: Reason why the slices are displayed in pixels, empty otherwise.
        affine: Affine transform of the file, None if it is invalid.
        affine_source: ``"sform"``, ``"qform"`` or ``"fallback"``.
    """

    dx: float
    dy: float
    unit: str
    mode: str
    reason: str
    affine: np.ndarray | None
    affine_source: str


def import_nibabel() -> Any:
    """Import NiBabel.

    Returns:
        NiBabel module.

    Raises:
        ImportError: If NiBabel is not installed.
    """
    try:
        import nibabel  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError(NIBABEL_REQUIRED) from exc
    return nibabel


def check_shape(filename: str, shape: tuple[int, ...]) -> None:
    """Check that the dimensions of a NIfTI file are supported.

    Args:
        filename: File name.
        shape: Dimensions of the file.

    Raises:
        ValueError: If the file is not a non-empty 2D image or 3D volume.
    """
    name = osp.basename(filename)
    if len(shape) not in (2, 3):
        raise ValueError(
            f"NIfTI file {name} has {len(shape)} dimensions {tuple(shape)}: only "
            "2D images (nx, ny) and 3D volumes (nx, ny, nz) are supported"
        )
    if min(shape) <= 0:
        raise ValueError(f"NIfTI file {name} is empty: dimensions {tuple(shape)}")


def check_dtype(filename: str, dtype: np.dtype) -> None:
    """Check that a NIfTI data type holds real scalar values.

    Args:
        filename: File name.
        dtype: Data type stored in the file.

    Raises:
        ValueError: If the data type is complex, RGB, RGBA or structured.
    """
    if dtype.fields is not None or dtype.kind not in "iuf":
        raise ValueError(
            f"NIfTI file {osp.basename(filename)} holds {dtype} values: only real "
            "scalar values are supported (complex, RGB and RGBA images are not)"
        )


def get_image_dtype(dtype: np.dtype) -> np.dtype:
    """Return the data type of the images holding values of a given type.

    Args:
        dtype: Data type of the values read by NiBabel.

    Returns:
        Supported image data type.

    Raises:
        ValueError: If the data type cannot be converted.
    """
    dtype = dtype.newbyteorder("=")
    if any(dtype == np.dtype(valid) for valid in ImageObj.VALID_DTYPES):
        return dtype
    if dtype in CONVERTED_DTYPES:
        return CONVERTED_DTYPES[dtype]
    raise ValueError(f"NIfTI values of type {dtype} are not supported")


def to_image_array(data: np.ndarray, filename: str, index: int) -> np.ndarray:
    """Return slice values in a supported image data type, without any loss.

    Args:
        data: Slice values read by NiBabel, with axes ``(i, j)``.
        filename: File name.
        index: Slice index.

    Returns:
        Array with axes ``(j, i)``, in native byte order.

    Raises:
        ValueError: If the values cannot be represented exactly.
    """
    dtype = get_image_dtype(data.dtype)
    converted = data.astype(dtype)
    if dtype != data.dtype.newbyteorder("="):
        # Non-finite values are kept: only finite values may be altered
        if not np.array_equal(
            converted.astype(data.dtype), data, equal_nan=dtype.kind == "f"
        ):
            raise ValueError(
                f"Values of slice {index} of NIfTI file {osp.basename(filename)} "
                f"({data.dtype}) cannot be converted to {dtype} without loss"
            )
    return np.ascontiguousarray(converted.T)


@contextlib.contextmanager
def open_nifti(filename: str) -> Iterator[tuple[int, nib.Nifti1Image]]:
    """Open a single-file NIfTI image, keeping one file object open.

    Voxels are read on demand through the data proxy of the image, from the file
    object closed when leaving the context (no memory mapping).

    Args:
        filename: File name.

    Yields:
        NIfTI version (1 or 2) and image.

    Raises:
        ImportError: If NiBabel is not installed.
        ValueError: If the file is not a valid single-file NIfTI image.
    """
    nibabel = import_nibabel()
    # pylint: disable=import-outside-toplevel
    from nibabel.fileholders import FileHolder
    from nibabel.openers import ImageOpener

    name = osp.basename(filename)
    with ImageOpener(filename) as opener:
        try:
            header_bytes = opener.read(HEADER_PREFIX_SIZE)
            version = None
            if len(header_bytes) == HEADER_PREFIX_SIZE:
                for byteorder in ("little", "big"):
                    size = int.from_bytes(header_bytes[:4], byteorder)
                    version = HEADER_SIZES.get(size, version)
            if version is None:
                raise ValueError("unknown header size")
            # NiBabel normalizes the magic string: check it in the file
            magic = header_bytes[344:347] if version == 1 else header_bytes[4:7]
            if magic == f"ni{version}".encode():
                raise ValueError(
                    "only single-file NIfTI images are supported (separate "
                    ".hdr/.img files are not)"
                )
            if magic != f"n+{version}".encode():
                raise ValueError(f"invalid magic string {magic!r}")
            opener.seek(0)
            klass = nibabel.Nifti1Image if version == 1 else nibabel.Nifti2Image
            img = klass.from_file_map(
                {"image": FileHolder(fileobj=opener.fobj)}, mmap=False
            )
        except (FileNotFoundError, PermissionError):
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise ValueError(f"Invalid NIfTI file {name}: {exc}") from exc
        yield version, img


def get_spatial_unit(header: nib.Nifti1Header) -> str:
    """Return the spatial unit declared by a NIfTI header.

    Args:
        header: NIfTI header.

    Returns:
        Unit, empty if unknown.
    """
    return SPATIAL_UNITS.get(header.get_xyzt_units()[0], "")


def get_scaled_dtype(img: nib.Nifti1Image) -> tuple[bool, np.dtype]:
    """Return whether the values are scaled, and the type of the values read.

    Args:
        img: NIfTI image.

    Returns:
        True if the values are scaled, and the data type of the scaled values.
    """
    # pylint: disable=import-outside-toplevel
    from nibabel.volumeutils import apply_read_scaling

    dtype = img.header.get_data_dtype()
    slope, inter = img.dataobj.slope, img.dataobj.inter
    if slope == 1 and inter == 0:
        return False, dtype
    sample = apply_read_scaling(
        np.zeros(1, dtype), np.asanyarray(slope), np.asanyarray(inter)
    )
    return True, sample.dtype


def is_valid_affine(affine: np.ndarray) -> bool:
    """Return True if an affine transform is finite and not degenerate.

    Args:
        affine: 4x4 affine transform.

    Returns:
        True if the affine transform is valid.
    """
    if not np.all(np.isfinite(affine)):
        return False
    matrix = affine[:3, :3]
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms == 0):
        return False
    return abs(np.linalg.det(matrix / norms)) > ORTHOGONALITY_TOLERANCE


def compute_calibration(img: nib.Nifti1Image) -> NiftiCalibration:
    """Compute the local calibration of the slices of a NIfTI image.

    The affine transform follows the NiBabel priority: sform, qform, then the
    fallback transform built from the voxel sizes.

    Args:
        img: NIfTI image.

    Returns:
        Calibration of the slices.
    """
    header = img.header
    sform_code = int(header["sform_code"])
    qform_code = int(header["qform_code"])
    if sform_code > 0:
        source, affine = "sform", header.get_sform()
    elif qform_code > 0:
        source, affine = "qform", header.get_qform()
    else:
        source, affine = "fallback", header.get_best_affine()
    unit = get_spatial_unit(header)

    def pixels(reason: str, valid_affine: np.ndarray | None) -> NiftiCalibration:
        return NiftiCalibration(
            1.0, 1.0, "pixel", "pixel", reason, valid_affine, source
        )

    if not is_valid_affine(affine):
        return pixels(f"invalid {source} transform", None)
    if not unit:
        return pixels("unknown spatial unit", affine)
    if source == "fallback":
        dx, dy = (float(size) for size in header["pixdim"][1:3])
        if not (np.isfinite(dx) and np.isfinite(dy) and dx > 0 and dy > 0):
            return pixels("invalid voxel sizes", affine)
        return NiftiCalibration(dx, dy, unit, "pixdim", "", affine, source)
    xaxis, yaxis = affine[:3, 0], affine[:3, 1]
    dx, dy = (float(np.linalg.norm(axis)) for axis in (xaxis, yaxis))
    if abs(np.dot(xaxis, yaxis)) / (dx * dy) > ORTHOGONALITY_TOLERANCE:
        return pixels("sheared slice plane", affine)
    return NiftiCalibration(dx, dy, unit, "affine", "", affine, source)


def create_metadata(
    img: nib.Nifti1Image,
    version: int,
    shape: tuple[int, ...],
    index: int,
    calibration: NiftiCalibration,
) -> dict[str, Any]:
    """Return the import provenance of a slice, with JSON-compatible values.

    Args:
        img: NIfTI image.
        version: NIfTI format version.
        shape: Dimensions of the file.
        index: Slice index along the third axis.
        calibration: Calibration of the slices.

    Returns:
        Import metadata.
    """
    header = img.header
    metadata: dict[str, Any] = {
        "version": version,
        "shape": list(shape),
        "slice_index": index,
        "data_dtype": str(header.get_data_dtype().newbyteorder("=")),
        "spatial_unit": get_spatial_unit(header),
        "sform_code": int(header["sform_code"]),
        "qform_code": int(header["qform_code"]),
        "affine_source": calibration.affine_source,
        "calibration": calibration.mode,
    }
    if calibration.affine is not None:
        metadata["affine"] = [
            [float(value) for value in row] for row in calibration.affine
        ]
    if calibration.reason:
        metadata["calibration_reason"] = calibration.reason
    return metadata


class NiftiImageFormat(ImageStackFormatBase):
    """Object representing a single-file NIfTI-1 or NIfTI-2 image file."""

    FORMAT_INFO = FormatInfo(
        name="NIfTI",
        extensions="*.nii *.nii.gz",
        readable=True,
        writeable=False,
        requires=["nibabel"],
    )
    PARTIAL_READ = True

    def get_stack_info(self, filename: str) -> ImageStackInfo:
        """Describe the slices of a NIfTI file, without reading its voxels.

        Opening a compressed file nevertheless decompresses its beginning.

        Args:
            filename: File name (``*.nii`` or ``*.nii.gz``).

        Returns:
            Description of the file: a 2D image is a single slice.

        Raises:
            ImportError: If NiBabel is not installed.
            ValueError: If the file is invalid or holds unsupported data.
        """
        with open_nifti(filename) as (version, img):
            shape = tuple(int(size) for size in img.shape)
            check_shape(filename, shape)
            data_dtype = img.header.get_data_dtype()
            check_dtype(filename, data_dtype)
            scaled, scaled_dtype = get_scaled_dtype(img)
            details = ""
            if scaled:
                details = _("Values are scaled by scl_slope and scl_inter.")
            return ImageStackInfo(
                filename=filename,
                format_name=f"NIfTI-{version}",
                width=shape[0],
                height=shape[1],
                slice_count=shape[2] if len(shape) == 3 else 1,
                data_dtype=str(data_dtype.newbyteorder("=")),
                image_dtype=str(get_image_dtype(scaled_dtype)),
                axis="slice",
                default_range="center",
                spatial_unit=get_spatial_unit(img.header),
                details=details,
            )

    def read_slices(
        self,
        filename: str,
        info: ImageStackInfo,
        first: int,
        last: int,
        worker: CallbackWorkerProtocol | None = None,
    ) -> list[ImageObj]:
        """Read a range of slices of a NIfTI file, without reading the others.

        Slice ``k`` of the file gives an image whose ``data[j, i]`` is the voxel
        ``(i, j, k)``.

        Args:
            filename: File name.
            info: Description of the file.
            first: First index.
            last: Last index (included).
            worker: Callback worker object.

        Returns:
            Slices ``first`` to ``last``.

        Raises:
            ValueError: If a slice cannot be read or converted.
        """
        name = osp.basename(filename)
        with open_nifti(filename) as (version, img):
            shape = tuple(int(size) for size in img.shape)
            calibration = compute_calibration(img)
            images: list[ImageObj] = []
            for index in iter_slice_indices(first, last, worker):
                try:
                    data = (
                        img.dataobj[:, :, index]
                        if len(shape) == 3
                        else img.dataobj[:, :]
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    raise ValueError(
                        f"Cannot read slice {index} of NIfTI file {name}: {exc}"
                    ) from exc
                title = f"{name} [k={index}]" if info.is_stack else name
                metadata = {
                    "source": filename,
                    NIFTI_METADATA_KEY: create_metadata(
                        img, version, shape, index, calibration
                    ),
                }
                unit = calibration.unit
                image = create_image(
                    title,
                    to_image_array(np.asarray(data), filename, index),
                    metadata=metadata,
                    units=(unit, unit, ""),
                )
                image.set_uniform_coords(calibration.dx, calibration.dy)
                images.append(image)
        return images

    def write(self, filename: str, obj: ImageObj) -> None:
        """Reject NIfTI writing."""
        raise UnsupportedFormatOperationError(f"Writing to {filename} is not supported")
