"""Step 4 - Classify a whole mosaic with a trained model, patch by patch.

Originally ``predict.py``. Run it cell by cell after editing the CONFIGURATION cell.

The mosaic is cropped from its top-left corner to a multiple of PATCH_SIZE
and cut into non-overlapping patches. Each patch is classified and the
patches are stitched back together. The result is saved as a GeoTIFF of
class ids and, optionally, as an RGB GeoTIFF with the legend colours.
Patch borders can show as straight seams in the result; 05_predict_smooth.py
blends overlapping patches to avoid that.
"""

# %%
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from patchify import patchify, unpatchify

from landcover.data import crop_to_patch_multiple, extract_patches
from landcover.labels import label_to_rgb, load_legend, rgb_to_2D_label
from landcover.metrics import iou_pytorch
from landcover.model import load_saved_model

# %%
############### CONFIGURATION ###############
MODEL_PATH = "saved_models/model.pt"           # a .pt file saved by 03_train.py
IMAGE_PATH = "data/raw/mosaic_8bits.tif"       # 8-bit mosaic to classify
IMAGE_BANDS = [1, 2, 3]
PATCH_SIZE = 256            # use the patch size of the training

LEGEND_CSV = "legends/maize_binary.csv"   # colours of the RGB output (e.g. legends/generalized_v2.csv)
MASK_PATH = None            # optional RGB reference mask covering the same mosaic, to compute the IoU

OUTPUT_CLASSES_PATH = "results/prediction_classes.tif"   # one band with the class id of each pixel
OUTPUT_RGB_PATH = "results/prediction_rgb.tif"           # same prediction coloured with the legend
# NOTE: EPSG:32317 is WGS 72 / UTM zone 17S. Ecuadorian data is usually in
# EPSG:32717 (WGS 84 / UTM zone 17S); check the CRS printed when the mosaic is loaded.
OUTPUT_CRS = "EPSG:32317"

# %%
############### LOAD THE TRAINED MODEL ###############
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = load_saved_model(MODEL_PATH, map_location=device)
n_classes = model.outconv.out_channels
print(f"Model with {n_classes} classes")


def pred_func(input_loader):
    """Run the model on the batches of a DataLoader and return the output of the last batch."""
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in input_loader:
            input_batch = batch[0].to(device)
            output_tensor = model(input_batch.float())
        return output_tensor.detach().cpu().numpy()


# %%
############### LOAD THE SATELLITE MOSAIC ###############
with rasterio.open(IMAGE_PATH) as src:
    image = src.read(IMAGE_BANDS)  # (bands, H, W)
    transform = src.transform      # georeferencing of the top-left corner, reused for the outputs
    print("Mosaic CRS:", src.crs)

# %%
############### CUT THE MOSAIC INTO PATCHES ###############
image = image.transpose((1, 2, 0)).astype(np.uint8)       # (H, W, bands)
large_img = crop_to_patch_multiple(image, PATCH_SIZE)    # crop from the top-left corner
patches_img = patchify(large_img, (PATCH_SIZE, PATCH_SIZE, 3), step=PATCH_SIZE)  # step = patch: no overlap
patches_img = patches_img[:, :, 0, :, :, :]              # (rows, cols, p, p, 3)

# %%
############### PREDICT EVERY PATCH ###############
# Class of each pixel = channel with the highest score (argmax). For binary
# models a sigmoid can be applied first; it does not change the argmax.
patched_prediction = []
all_predictions = []   # raw outputs, kept for the IoU evaluation
for i in range(patches_img.shape[0]):
    for j in range(patches_img.shape[1]):
        single_patch_img = patches_img[i, j, :, :, :]
        input_tensor = torch.from_numpy(single_patch_img).unsqueeze(0).permute(0, 3, 1, 2)  # (1, 3, p, p)
        input_dataset = torch.utils.data.TensorDataset(input_tensor)
        input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
        pred = pred_func(input_loader)                  # (1, n_classes, p, p)
        all_predictions.append(pred)
        patched_prediction.append(np.argmax(pred, axis=1)[0, :, :])

all_predictions_2 = np.concatenate(all_predictions, axis=0)
patched_prediction = np.reshape(np.array(patched_prediction),
                                [patches_img.shape[0], patches_img.shape[1],
                                 patches_img.shape[2], patches_img.shape[3]])
unpatched_prediction = unpatchify(patched_prediction, (large_img.shape[0], large_img.shape[1]))

# %%
plt.figure(figsize=(12, 8))
plt.title('Prediction Image')
plt.imshow(unpatched_prediction)
plt.show()

# %%
############### OPTIONAL: IoU AGAINST A REFERENCE MASK ###############
# The mask must cover the same extent and pixel grid as the mosaic, so its
# patches line up with the image patches.
if MASK_PATH:
    legend = load_legend(LEGEND_CSV)
    with rasterio.open(MASK_PATH) as src:
        mask = src.read([1, 2, 3]).transpose((1, 2, 0)).astype(np.uint8)
    mask_dataset = extract_patches(mask, PATCH_SIZE)                          # (N, p, p, 3)
    labels = np.array([rgb_to_2D_label(m, legend) for m in mask_dataset])    # (N, p, p)
    print("Unique labels in label dataset are: ", np.unique(labels))

    predictions_class_labels = torch.from_numpy(np.argmax(all_predictions_2, axis=1))
    y_test_argmax = torch.from_numpy(labels)
    iou = iou_pytorch(predictions_class_labels, y_test_argmax, n_classes)
    print("Mean IoU =", iou.mean().item())

    # Visual check of one patch
    image_number = random.randint(0, len(predictions_class_labels) - 1)
    plt.figure(figsize=(12, 6))
    plt.subplot(121)
    plt.title('Mask')
    plt.imshow(y_test_argmax[image_number])
    plt.subplot(122)
    plt.title('Prediction')
    plt.imshow(predictions_class_labels[image_number])
    plt.show()

# %%
############### COLOURISE THE PREDICTION WITH THE LEGEND ###############
legend = load_legend(LEGEND_CSV)
prediction_without_smooth_blending = label_to_rgb(unpatched_prediction, legend)

plt.figure(figsize=(12, 8))
plt.title('Prediction Image')
plt.imshow(prediction_without_smooth_blending)
plt.show()

# %%
############### SAVE THE CLASS RASTER WITH THE ORIGINAL GEOREFERENCING ###############
# The prediction starts at the mosaic's top-left corner and has the same pixel
# size, so the mosaic's transform is still valid.
os.makedirs(os.path.dirname(OUTPUT_CLASSES_PATH), exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_RGB_PATH), exist_ok=True)
with rasterio.open(OUTPUT_CLASSES_PATH, 'w', driver='GTiff',
                   height=unpatched_prediction.shape[0], width=unpatched_prediction.shape[1],
                   count=1, dtype=rasterio.uint8, crs=OUTPUT_CRS, transform=transform) as dst:
    dst.write(unpatched_prediction.astype(rasterio.uint8), 1)

# %%
############### SAVE THE RGB PREDICTION WITH THE ORIGINAL GEOREFERENCING ###############
with rasterio.open(OUTPUT_RGB_PATH, 'w', driver='GTiff',
                   height=prediction_without_smooth_blending.shape[0],
                   width=prediction_without_smooth_blending.shape[1],
                   count=3, dtype=rasterio.uint8, crs=OUTPUT_CRS, transform=transform) as dst:
    for band in range(3):
        dst.write(prediction_without_smooth_blending[:, :, band].astype(rasterio.uint8), band + 1)
