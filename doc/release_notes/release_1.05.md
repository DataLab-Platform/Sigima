# Version 1.5 #

## Sigima Version 1.5.0 ##

### Requirements ###

* **Third-party**:
  * NiBabel 5.3 or later is an optional dependency, installed with the new `neuroimaging` extra (`pip install sigima[neuroimaging]`): it is required to read NIfTI images.

### ✨ New features since version 1.4.2 ###

* **NIfTI image import**: Single-file NIfTI-1 and NIfTI-2 images (`*.nii` and `*.nii.gz`) can now be read when NiBabel is installed. A 2D image is read directly. A 3D volume is a stack of slices along the third axis of the file: only the selected slices are read, and the header gives the description of the file without reading its voxels. Values are those of the file, scaling factors included, without windowing; pixel sizes and units come from the spatial transform of the file when its slice plane is not sheared, and the import provenance (version, slice index, affine transform, calibration) is stored in the `nifti` metadata of each image. Volumes with four dimensions or more, complex and color images, separate `.hdr`/`.img` files and NIfTI writing are not supported (closes [Issue #152](https://github.com/DataLab-Platform/Sigima/issues/152)).
* **Image selection in multi-image files**: The images to read from a file holding several images (slices of a NIfTI volume, pages of a TIFF stack, frames of an Andor SIF file or of other multi-frame formats) can now be selected with `ImageStackImportParam`, and `get_image_stack_info` describes such a file (format, image size, number and kind of images, data types, suggested selection) before reading it. NIfTI volumes, TIFF stacks and SIF files decode only the selected images, which makes the import of a few images of a large file faster and lighter. Without selection, `read_images` still returns all the images and `read_image` returns the first one. Each image read from such a file has a `stack` metadata entry giving its index in the file, the number of images of the file and their kind.
* **Compound file extensions**: File formats may now declare compound extensions such as `*.nii.gz`. The longest matching extension selects the format, whatever the case of the file name, so that a `*.nii.gz` file is not taken for another format declaring `*.gz`.

### 💥 Breaking changes since version 1.4.2 ###

* **Canceled multi-image reading**: Canceling the reading of a TIFF stack or of an Andor SIF file now returns no image, as for the other multi-image files, instead of the images read before the cancellation.
