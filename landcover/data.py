"""Read image and mask tiles and cut them into fixed-size training patches.

Originally ``resize.py`` (``resize_image`` / ``resize_binary_image``).
Despite the old name, nothing is resized: each tile is cropped from its
top-left corner to the largest size divisible by the patch size and then split
into non-overlapping patches with ``patchify``. Resizing would change the
apparent size of the objects, which is undesirable in semantic segmentation.
"""

import glob
import os

import numpy as np
import rasterio
from patchify import patchify
from sklearn.preprocessing import MinMaxScaler


def list_tifs(folder):
    """Return the ``.tif``/``.tiff`` files of a folder, sorted by name.

    Sorting keeps every image paired with its mask (same position in both
    lists) on any operating system; ``glob`` order is only alphabetical on
    Windows.
    """
    return sorted(glob.glob(os.path.join(folder, "*f")))


def crop_to_patch_multiple(array, patch_size):
    """Crop an ``(H, W, C)`` array from the top-left corner to a multiple of ``patch_size``."""
    size_y = (array.shape[0] // patch_size) * patch_size  # nearest size divisible by the patch size
    size_x = (array.shape[1] // patch_size) * patch_size
    return array[:size_y, :size_x, :]


def extract_patches(array, patch_size):
    """Split an ``(H, W, C)`` array into ``(N, patch_size, patch_size, C)`` patches.

    The array is first cropped to a multiple of ``patch_size``. Patches are
    returned row by row (left to right, top to bottom). An array smaller than
    one patch gives an empty result.
    """
    channels = array.shape[2]
    array = crop_to_patch_multiple(array, patch_size)
    if array.shape[0] == 0 or array.shape[1] == 0:
        return np.empty((0, patch_size, patch_size, channels), dtype=array.dtype)
    # step = patch_size -> no overlap. patchify returns (rows, cols, 1, p, p, C).
    patches = patchify(array, (patch_size, patch_size, channels), step=patch_size)
    return patches.reshape(-1, patch_size, patch_size, channels)


def read_tile(path):
    """Read a raster as an ``(H, W, bands)`` uint8 array.

    NOTE: ``astype(np.uint8)`` does not rescale. 16-bit values above 255 wrap
    around, so the mosaics were exported to 8 bits in ArcGIS before tiling
    (files named ``*_8bits.tif``).
    """
    with rasterio.open(path) as src:
        array = src.read()  # (bands, H, W)
    return array.transpose((1, 2, 0)).astype(np.uint8)


def load_multiclass_patches(path_img, path_mask, patch_size):
    """Load image tiles and RGB mask tiles as patches (originally ``resize_image``).

    Masks are the photo-interpretation rasterised with its ArcGIS symbology,
    so each class is a colour; convert them to class ids afterwards with
    :func:`landcover.labels.masks_to_labels`.

    Returns:
        image_dataset: ``(N, patch_size, patch_size, 3)`` uint8
        mask_dataset:  ``(N, patch_size, patch_size, 3)`` uint8 RGB masks
    """
    image_dataset = []
    for f in list_tifs(path_img):
        image = read_tile(f)
        if image.shape[0] < patch_size or image.shape[1] < patch_size:
            print(f"Warning: Image {f} is smaller than the patch size. Skipping.")
            continue
        image_dataset.extend(extract_patches(image, patch_size))

    mask_dataset = []
    for f in list_tifs(path_mask):
        mask = read_tile(f)
        mask_dataset.extend(extract_patches(mask, patch_size))

    return np.array(image_dataset), np.array(mask_dataset)


def load_binary_patches(path_img, path_mask, patch_size):
    """Load image tiles and single-band 0/1 mask tiles as patches (originally ``resize_binary_image``).

    Used for presence/absence experiments (e.g. yellow hard maize).

    Returns:
        image_dataset: ``(N, patch_size, patch_size, 3)`` uint8
        mask_dataset:  ``(N, patch_size, patch_size, 1)`` uint8 with values 0/1
    """
    image_dataset = []
    for f in list_tifs(path_img):
        image = read_tile(f)
        if image.shape[0] < patch_size or image.shape[1] < patch_size:
            print(f"Warning: Image {f} is smaller than the patch size. Skipping.")
            continue
        image_dataset.extend(extract_patches(image, patch_size))

    scaler = MinMaxScaler((0, 1))
    mask_dataset = []
    for f in list_tifs(path_mask):
        mask = read_tile(f)  # (H, W, 1)
        for patch in extract_patches(mask, patch_size):
            # Rescale each patch to 0-1 (e.g. masks stored as 0/255 become 0/1).
            # NOTE: a patch where every pixel has the same value (e.g. all maize = 1)
            # is scaled to all 0 by MinMaxScaler.
            patch = scaler.fit_transform(patch.reshape(-1, patch.shape[-1])).reshape(patch.shape)
            mask_dataset.append(patch.astype(np.uint8))

    return np.array(image_dataset), np.array(mask_dataset)
