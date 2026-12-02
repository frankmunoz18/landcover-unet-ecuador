# %%
#import cv2
import numpy as np
from matplotlib import pyplot as plt
from patchify import patchify, unpatchify
from PIL import Image
import rasterio
#import segmentation_models as sm
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
#from smooth_tiled_predictions import predict_img_with_smooth_windowing
from model1 import UNet
import torch
#from rasterio.warp import calculate_default_transform, reproject, Resampling
from PIL import Image
from tqdm import tqdm
from smooth_tiled_predictions import predict_img_with_smooth_windowing
from smooth_tiled_predictions import _pad_img
from smooth_tiled_predictions import _rotate_mirror_do
from smooth_tiled_predictions import _windowed_subdivs
from smooth_tiled_predictions import _recreate_from_subdivs
from smooth_tiled_predictions import _window_2D

import gc


# %%
############### LOAD PRE-SAVED MODEL  ###############
PATH_2 = "saved_models/frecuency_ep100_bt10-8_ps256_colta_rio_bamba.pt"
model = torch.load(PATH_2)

n_classes = 11
# Define the device (CPU for now, will move to GPU later)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# %%
# Define a PyTorch-compatible prediction function
def pred_func(input_img):
    # Move the batch to the GPU (if available)
    # Set the model to evaluation mode
    input_img = scaler.fit_transform(image.reshape(-1, image.shape[-1])).reshape(image.shape)
    input_tensor = torch.from_numpy(input_img).permute(0,3,1,2) ##.unsqueeze(0).permute(0,3,1,2)  # Add batch dimension
    input_dataset = torch.utils.data.TensorDataset(input_tensor)
    input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in input_loader:
            input_batch = batch[0].to(device)
            output_tensor = model(input_batch.float())
        return output_tensor.detach().cpu().numpy() 
# %%
# Define a PyTorch-compatible prediction function
def pred_func_2(input_img):
    # Move the batch to the GPU (if available)
    # Set the model to evaluation mode
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in input_loader:
            input_batch = batch[0].to(device)
            output_tensor = model(input_batch.float())
        return output_tensor.detach().cpu().numpy()  
# %%
############### PREDICT USING SMOOTH BLENDING ###############
# %%
imagen_path = "images/mosaicos_arcgis/rio_bamba_8bits.tif"

##imagen_path = "images/mosaicos_arcgis/colta_8bits.tif"
############### LOAD SATTELITE IMAGE ###############
image = rasterio.open(imagen_path)

with rasterio.open(imagen_path) as src:
    # Seleccionar solo las bandas 1, 2 y 3 (por ejemplo)
    bandas_seleccionadas = [1, 2, 3]
    image = src.read(bandas_seleccionadas)
    transform = src.transform
    metadata = src.meta.copy()
    metadata.update({
        "count": len(bandas_seleccionadas),
        "height": image.shape[1],
        "width": image.shape[2],
        "transform": transform
    })
# %%
Image.MAX_IMAGE_PIXELS = 600000000
# %%
input_img = scaler.fit_transform(image.reshape(-1, image.shape[-1])).reshape(image.shape)
#input_tensor = torch.tensor(input_img, dtype= torch.uint8).unsqueeze(0).transpose(1,3) ##permute(0,1,3,2)
# %%
input_tensor = torch.from_numpy(input_img).unsqueeze(0).permute(0,3,1,2)  # Add batch dimension
input_dataset = torch.utils.data.TensorDataset(input_tensor)
input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
# %%

# %%
# Use the smooth blending algorithm
patch_size = 256
predictions_smooth = predict_img_with_smooth_windowing(
    input_tensor,
    window_size=patch_size,
    subdivisions=0,  # Minimal amount of overlap for windowing. Must be an even number.
    nb_classes=n_classes,
    pred_func=pred_func(input_loader)
)
final_prediction = np.argmax(predictions_smooth, axis=2)
# %%
image = image.transpose(1,2,0)
pad = _pad_img(image,256,2)
pads = _rotate_mirror_do(pad)
# %%
subdivisions = 2
nb_classes = 11
window_size = 256
res = []

for pad in tqdm(pads):
    # For every rotation:
    sd = _windowed_subdivs(pad, window_size, subdivisions, nb_classes, pred_func)
    one_padded_result = _recreate_from_subdivs(
        sd, window_size, subdivisions,
        padded_out_shape=list(pad.shape[:-1])+[nb_classes])

    res.append(one_padded_result)
# %%
s_tqmd = tqdm(pads)
# %%
subdivisions = 2
nb_classes = 11
window_size = 256
for pad in tqdm(pads):
    WINDOW_SPLINE_2D = _window_2D(window_size=window_size, power=2)

    step = int(window_size/subdivisions)
    padx_len = pad.shape[0]
    pady_len = pad.shape[1]
    subdivs = []

    for i in range(0, padx_len-window_size+1, step):
        subdivs.append([])
        for j in range(0, pady_len-window_size+1, step):            #SREENI: Changed padx to pady (Bug in original code)
            patch = pad[i:i+window_size, j:j+window_size, :]
            subdivs[-1].append(patch)

        # Here, `gc.collect()` clears RAM between operations.
        # It should run faster if they are removed, if enough memory is available.
    gc.collect()
    subdivs = np.array(subdivs)
    gc.collect()
    a, b, c, d, e = subdivs.shape
    subdivs = subdivs.reshape(a * b, c, d, e)
    ##subdivs = subdivs.transpose(0,3,1,2)
    gc.collect()
    input_img = scaler.fit_transform(subdivs.reshape(-1, subdivs.shape[-1])).reshape(subdivs.shape)
    # %%

    input_tensor = torch.from_numpy(subdivs).permute(0,3,1,2)  # Add batch dimension
    input_dataset = torch.utils.data.TensorDataset(input_tensor)
    input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
    for batch in input_loader:
        ##print(f"Thype is:{batch[0].dtype}")
        input_batch = batch[0].to(device)
        output_tensor = model(input_batch.float())
        output_tensor.detach().cpu().numpy()  
    # %%
    subdivs = pred_func(subdivs)
    # %%
    gc.collect()
    subdivs = np.array([patch * WINDOW_SPLINE_2D for patch in subdivs])
    gc.collect()

    # Such 5D array:
    subdivs = subdivs.reshape(a, b, c, d, nb_classes)
    gc.collect()


# %%

