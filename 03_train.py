"""Step 3 - Train the U-Net on image/mask patches.

Originally ``main.py``. Run it cell by cell (``# %%`` cells in VS Code or
Jupyter) after editing the CONFIGURATION cell.

Two modes:
- MODE = "multiclass": RGB masks; colours become class ids through a legend CSV.
- MODE = "binary": single-band 0/1 masks (presence/absence of one cover, e.g. maize).

Follow the losses during training with:  tensorboard --logdir logs
"""

# %%
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from torchinfo import summary

from landcover.data import load_binary_patches, load_multiclass_patches
from landcover.labels import load_legend, masks_to_labels
from landcover.losses import calculate_weights
from landcover.metrics import iou_pytorch
from landcover.model import UNet, load_saved_model
from landcover.training import fit

# %%
############### CONFIGURATION ###############
MODE = "binary"                                 # "binary" or "multiclass"
IMAGES_DIR = "data/tiles/useful/images/"       # image tiles (output of 01_create_tiles.py)
MASKS_DIR = "data/tiles/useful/masks/"         # mask tiles with the same names/order
LEGEND_CSV = "legends/generalized_v2.csv"       # multiclass mode only: colour -> class id

PATCH_SIZE = 256        # patch side in pixels (must be divisible by 32)
TEST_SIZE = 0.25        # share of patches held out for validation
RANDOM_STATE = 45       # seed of the train/validation split
BATCH_SIZE = 20
LEARNING_RATE = 0.0001
EPOCHS = 100
LOSS = "focal"          # "ce" (weighted cross-entropy), "focal" or "bce" (binary cross-entropy)
GAMMA = 5               # focal loss focusing factor (the multiclass runs used 2)

RUN_NAME = "unet_focal_gamma5_lr0.0001_bs20"   # name of this run, used for logs and saved models
LOG_DIR = f"logs/{RUN_NAME}"
MODEL_PATH_TEMPLATE = "saved_models/" + RUN_NAME + "_{timestamp}_epoch{epoch}.pt"
N_EXAMPLES = 10         # number of validation patches to plot at the end

# %%
############### CUT THE TILES INTO PATCHES OF PATCH_SIZE ###############
if MODE == "binary":
    image_dataset, mask_dataset = load_binary_patches(IMAGES_DIR, MASKS_DIR, PATCH_SIZE)
else:
    image_dataset, mask_dataset = load_multiclass_patches(IMAGES_DIR, MASKS_DIR, PATCH_SIZE)

print(f"Images: {image_dataset.shape}, memory usage: {image_dataset.nbytes / (1024 * 1024):.2f} MB")
print(f"Masks:  {mask_dataset.shape}, memory usage: {mask_dataset.nbytes / (1024 * 1024):.2f} MB")

# %%
############### SANITY CHECK OF THE PATCHES ###############
image_number = random.randint(0, len(image_dataset) - 1)
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.imshow(image_dataset[image_number])
plt.subplot(122)
plt.imshow(mask_dataset[image_number].squeeze())
plt.show()

# %%
############### LABELS: MASK -> CLASS ID OF EVERY PIXEL ###############
if MODE == "multiclass":
    legend = load_legend(LEGEND_CSV)
    labels = masks_to_labels(mask_dataset, legend)  # (N, p, p, 1)
else:
    labels = np.array(mask_dataset)                 # already 0/1, (N, p, p, 1)
    print("Unique labels in label dataset are: ", np.unique(labels))

# Balanced class weights from the pixel frequency of each class
weights = calculate_weights(labels)
print(weights)

# %%
############### SANITY CHECK: IMAGE AND ITS LABELS ###############
image_number = random.randint(0, len(image_dataset) - 1)
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.imshow(image_dataset[image_number])
plt.subplot(122)
plt.imshow(labels[image_number][:, :, 0])
plt.show()

# %%
############### ONE-HOT LABELS, TRAIN/VALIDATION SPLIT AND DATALOADERS ###############
# Each pixel's class id becomes a vector with a 1 in its class channel.
# scikit-learn's OneHotEncoder is used instead of torch.nn.functional.one_hot
# because it can output uint8: for the Colta dataset (66 classes) memory went
# from 82 GB (int64) to 9.8 GB.
# NOTE: the encoder only creates channels for the classes present in `labels`,
# so the number of channels equals n_classes (= max id + 1, defined below) only
# if every id from 0 to the max appears in the data.
labels_2d = labels.reshape(-1, 1)  # (n_patches * height * width, 1)
encoder = OneHotEncoder(sparse_output=False, dtype=np.uint8)
onehot_labels = encoder.fit_transform(labels_2d)
n_patches, size_x, size_y, _ = labels.shape
onehot_labels = torch.tensor(onehot_labels.reshape(n_patches, size_x, size_y, -1))

X_train, X_test, y_train, y_test = train_test_split(image_dataset, onehot_labels,
                                                    test_size=TEST_SIZE, random_state=RANDOM_STATE)

# (N, H, W, C) -> channels first, as PyTorch expects.
# NOTE: transpose(1, 3) gives (N, C, W, H), i.e. height and width are swapped.
# Images and labels are swapped the same way, so training is consistent; keep
# it in mind when comparing outputs with the original orientation.
X_train_pt = torch.tensor(X_train).transpose(1, 3)
X_test_pt = torch.tensor(X_test).transpose(1, 3)
y_train_pt = torch.tensor(y_train, dtype=torch.uint8).transpose(1, 3)
y_test_pt = torch.tensor(y_test, dtype=torch.uint8).transpose(1, 3)

train_dataset = torch.utils.data.TensorDataset(X_train_pt, y_train_pt)
test_dataset = torch.utils.data.TensorDataset(X_test_pt, y_test_pt)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# %%
############### MEMORY USAGE OF THE TENSORS ###############
for name, tensor in [("One-hot labels", onehot_labels), ("X_train", X_train_pt), ("X_test", X_test_pt),
                     ("y_train", y_train_pt), ("y_test", y_test_pt)]:
    print(f"{name} memory usage: {tensor.element_size() * tensor.nelement() / (1024 * 1024):.2f} MB")

# %%
############### MODEL, LOSS FUNCTION AND OPTIMIZER ###############
n_classes = int(np.max(labels) + 1)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = UNet(n_classes)
model.to(device)
weights_tensor = torch.from_numpy(weights).to(device)

if LOSS == "ce":
    criterion = nn.CrossEntropyLoss(weight=weights_tensor, reduction='mean')
elif LOSS == "bce":
    criterion = nn.BCELoss()   # applied to sigmoid outputs in binary_train_one_epoch
else:
    criterion = None           # the focal loss is built inside fit() from weights_tensor and GAMMA

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# %%
############### TRAINING (validation after every epoch, best model saved) ###############
best_vloss, best_model_path = fit(model, train_loader, test_loader, optimizer, device,
                                  loss_type=LOSS, epochs=EPOCHS, log_dir=LOG_DIR,
                                  model_path_template=MODEL_PATH_TEMPLATE,
                                  criterion=criterion, weights=weights_tensor, gamma=GAMMA)
print(f"Best validation loss: {best_vloss} -> {best_model_path}")

# %%
############### LOAD THE BEST MODEL AND SHOW ITS SUMMARY ###############
# To evaluate an earlier run, set the path of its .pt file here instead.
model_loaded = load_saved_model(best_model_path, map_location=device)
model_loaded.eval()
summary(model_loaded, input_size=(1, 3, PATCH_SIZE, PATCH_SIZE))

# %%
############### PREDICTION ON THE VALIDATION PATCHES ###############
input_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_test_pt), shuffle=False)
model_loaded.to(device)
model_loaded.eval()

all_predictions = []
with torch.no_grad():
    for batch in input_loader:
        output_tensor = model_loaded(batch[0].to(device).float())
        all_predictions.append(output_tensor.cpu().numpy())
all_predictions = np.concatenate(all_predictions, axis=0)  # (N, n_classes, W, H)

# Reference labels back in (N, H, W) orientation
y_test_argmax = np.argmax(y_test_pt.transpose(3, 1), axis=3)

# %%
############### VISUAL COMPARISON: IMAGE / REFERENCE / PREDICTION ###############
for i in range(min(N_EXAMPLES, len(all_predictions))):
    output_prediction = torch.sigmoid(torch.from_numpy(all_predictions[i])).numpy()
    output_prediction = np.transpose(output_prediction, (2, 1, 0))  # (C, W, H) -> (H, W, C)
    predicted_img = np.argmax(output_prediction, axis=2)

    print(f"Image predicted: {i}")
    plt.figure(figsize=(12, 8))
    plt.subplot(231)
    plt.title('Testing Image')
    plt.imshow(X_test[i])
    plt.subplot(232)
    plt.title('Testing Label')
    plt.imshow(y_test_argmax[i])
    plt.subplot(233)
    plt.title('Prediction on test image')
    plt.imshow(predicted_img)
    plt.show()

# %%
############### MEAN IoU ON THE VALIDATION PATCHES ###############
all_predictions_class_labels = torch.from_numpy(np.argmax(all_predictions, axis=1))
# NOTE: these predictions are in (N, W, H) orientation while y_test_argmax is
# (N, H, W), so the IoU below compares each prediction with its transposed
# reference. The plots above transpose the prediction back before comparing.
iou = iou_pytorch(all_predictions_class_labels, y_test_argmax, n_classes)
print("IoU per class:", iou)
print("Mean IoU =", iou.mean().item())
