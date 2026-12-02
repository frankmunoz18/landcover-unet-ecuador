"""Step 5 - Classify a mosaic with smooth blending of overlapping patches.

Predicting patch by patch (04_predict.py) leaves straight seams along the
patch grid, because pixels near a patch border have little context. Smooth
blending (``landcover/smooth_tiled_predictions.py``, Vooban, MIT licence):

- predicts overlapping windows (50% overlap with ``subdivisions=2``),
- weights each window with a 2D spline that is highest at its centre,
- repeats this for the 8 rotations/mirrors of the image and averages them.

NOTE: the original ``predict_smooth.py`` (see archive/) was an unfinished
draft: its prediction function read a global variable and only returned the
last batch. This version completes it following DigitalSreeni's Keras example
(``archive/algoritmos_definitivos/229_prediction_aerial_imagery_using_smooth_blending.py``)
adapted to PyTorch. It was not run after the reorganisation.

Memory: the windows of the whole mosaic and their class scores are held in RAM
at once (x8 rotations), so very large mosaics may need to be processed in parts.
"""

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from landcover.labels import label_to_rgb, load_legend
from landcover.model import load_saved_model
from landcover.smooth_tiled_predictions import predict_img_with_smooth_windowing

# %%
############### CONFIGURATION ###############
MODEL_PATH = "saved_models/model.pt"           # a .pt file saved by 03_train.py
IMAGE_PATH = "data/raw/mosaic_8bits.tif"       # 8-bit mosaic to classify
IMAGE_BANDS = [1, 2, 3]
PATCH_SIZE = 256        # window size = training patch size
SUBDIVISIONS = 2        # 2 = windows overlap by half a window (must be even)
BATCH_SIZE = 8          # windows sent to the GPU at once
LEGEND_CSV = "legends/maize_binary.csv"   # colours of the RGB output (e.g. legends/generalized_v2.csv)

OUTPUT_CLASSES_PATH = "results/prediction_smooth_classes.tif"   # one band with the class id of each pixel
OUTPUT_RGB_PATH = "results/prediction_smooth_rgb.tif"           # same prediction coloured with the legend
OUTPUT_CRS = "EPSG:32317"   # see the CRS note in 04_predict.py

# %%
############### LOAD THE TRAINED MODEL ###############
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = load_saved_model(MODEL_PATH, map_location=device)
model.to(device)
model.eval()
n_classes = model.outconv.out_channels


def pred_func(img_batch_subdiv):
    """Predict a stack of windows ``(n, p, p, 3)`` -> class probabilities ``(n, p, p, n_classes)``.

    The input values are fed as 0-255 numbers, as during training (the
    draft applied a MinMaxScaler here that the training did not use).
    """
    predictions = []
    with torch.no_grad():
        for start in range(0, len(img_batch_subdiv), BATCH_SIZE):
            batch = np.ascontiguousarray(img_batch_subdiv[start:start + BATCH_SIZE])
            batch = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device)  # (n, 3, p, p)
            probabilities = torch.softmax(model(batch), dim=1)
            predictions.append(probabilities.permute(0, 2, 3, 1).cpu().numpy())    # (n, p, p, C)
    return np.concatenate(predictions, axis=0)


# %%
############### LOAD THE SATELLITE MOSAIC ###############
with rasterio.open(IMAGE_PATH) as src:
    image = src.read(IMAGE_BANDS).transpose((1, 2, 0)).astype(np.uint8)  # (H, W, bands)
    transform = src.transform
    print("Mosaic CRS:", src.crs, "| size:", image.shape)

# %%
############### PREDICT WITH SMOOTH BLENDING ###############
predictions_smooth = predict_img_with_smooth_windowing(
    image,
    window_size=PATCH_SIZE,
    subdivisions=SUBDIVISIONS,
    nb_classes=n_classes,
    pred_func=pred_func,
)
final_prediction = np.argmax(predictions_smooth, axis=2).astype(np.uint8)  # (H, W) class ids

# %%
############### COLOURISE AND PLOT ###############
legend = load_legend(LEGEND_CSV)
prediction_with_smooth_blending = label_to_rgb(final_prediction, legend)

plt.figure(figsize=(12, 12))
plt.subplot(121)
plt.title('Image')
plt.imshow(image)
plt.subplot(122)
plt.title('Prediction with smooth blending')
plt.imshow(prediction_with_smooth_blending)
plt.show()

# %%
############### SAVE THE RESULTS WITH THE ORIGINAL GEOREFERENCING ###############
os.makedirs(os.path.dirname(OUTPUT_CLASSES_PATH), exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_RGB_PATH), exist_ok=True)
with rasterio.open(OUTPUT_CLASSES_PATH, 'w', driver='GTiff',
                   height=final_prediction.shape[0], width=final_prediction.shape[1],
                   count=1, dtype=rasterio.uint8, crs=OUTPUT_CRS, transform=transform) as dst:
    dst.write(final_prediction, 1)

with rasterio.open(OUTPUT_RGB_PATH, 'w', driver='GTiff',
                   height=prediction_with_smooth_blending.shape[0],
                   width=prediction_with_smooth_blending.shape[1],
                   count=3, dtype=rasterio.uint8, crs=OUTPUT_CRS, transform=transform) as dst:
    for band in range(3):
        dst.write(prediction_with_smooth_blending[:, :, band], band + 1)
