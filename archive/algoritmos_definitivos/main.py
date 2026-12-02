# %%
#import cv2
import os
import glob
import skbuild
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import pyplot as plt
from patchify import patchify
from PIL import Image
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
import torch
import torch.nn as nn
import torch.optim as optim
from torchinfo import summary
import torch.nn.functional as F
#from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import random
from sklearn.metrics import precision_score, recall_score,f1_score
import time
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
#from keras.metrics import MeanIoU

### MADEN MODULES
from resize import resize_image, resize_binary_image
from model1 import UNet
from weights import calculate_weights
from train_loop import train_loop
from train_loop_1 import train_loop_1
from train_one_epoch import train_one_epoch, binary_train_one_epoch
from test_loop_1 import test_loop_1
from fl_train_one_epoch import fl_train_one_epoch
from test_loop import test_loop
from accuracy import iou_pytorch
from focalloss import FocalLoss   
from binary_model import binary_UNet
# %%
############### RESIZING THE IMAGE INTO TILES OF SIZE (patch_size) ####################
patch_size = 256
#image_dataset, mask_dataset= resize_image("data/useful_info/colta_876_5/images/","data/useful_info/colta_876_5/masks/",patch_size)
image_dataset, mask_dataset= resize_binary_image("binary_data/useful_info/images/","binary_data/useful_info/masks/",patch_size)
# %%
print(f"Images Memory usage: {image_dataset.nbytes / (1024 * 1024):.2f} MB")
print(f"Mask Memory usage: {mask_dataset.nbytes / (1024 * 1024):.2f} MB")
# %%
############### SANITY CHECK OF RESIZING ################

image_number = random.randint(0, len(image_dataset))
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.imshow(np.reshape(image_dataset[image_number], (patch_size, patch_size, 3)))
#plt.imshow(np.reshape(image_dataset[image_number], (patch_size, patch_size, 3)) / 65535.0)  # Scale to [0, 1] range
plt.subplot(122)
plt.imshow(np.reshape(mask_dataset[image_number], (patch_size, patch_size,1)))
plt.show()

# %%
############### LABELING DEFINITION WITH RGB VALUES #############
############### CATEGORIAS REDUCIDAS #############

unlabeled = np.array([0,0,0])
cultivo = np.array([189,190,190])
vegetacion_herbacea = np.array([38,155,0])
infraestructura = np.array([250,183,33])
bosque = np.array([242,254,42])
pasto = np.array([0,252,34])
plantacion_forestal = np.array([8,252,253])
matorral = np.array([51,179,253])
paramo = np.array([255,39,252])
#cuerpo_agua = np.array([88,19,252])
suelo_aereal = np.array([255,43,24])


def rgb_to_2D_label(label):
    """
    ##Se reemplazan los valores RGB a valores enteros para ser usados como etiquetas
##Se evalua dentro de cada tesela pixeles que tengan esos pixeles con valores RGB y el valor del pixel
## se reemplazan por un entero
    Replaces RGB values to integer values to be used as labels 
    """
    
    label_seg = np.zeros(label.shape,dtype=np.uint8)
    label_seg[label_seg == unlabeled] = 0
    label_seg[np.all(label == cultivo,axis=-1)] = 1
    label_seg[np.all(label == vegetacion_herbacea,axis=-1)] = 2
    label_seg[np.all(label == infraestructura,axis=-1)] = 3
    label_seg[np.all(label == bosque,axis=-1)] = 4
    label_seg[np.all(label == pasto,axis=-1)] = 5
    label_seg[np.all(label == plantacion_forestal,axis=-1)] = 6
    label_seg[np.all(label == matorral,axis=-1)] = 7
    label_seg[np.all(label == paramo,axis=-1)] = 8
    label_seg[np.all(label == suelo_aereal,axis=-1)] = 9
    #label_seg[np.all(label == invernadero,axis=-1)] = 10
    
    
    
    label_seg = label_seg[:,:,0]  #Just take the first channel, no need for all 3 channels
    
    return label_seg
    


labels = []
for i in range(mask_dataset.shape[0]):
    #mask_dataset[i] = mask_dataset[i].astype(np.uint8) 
    label = rgb_to_2D_label(mask_dataset[i]) ##Evaluate within each tile pixel with specific value
    labels.append(label)   ##It replaces the value of a pixel to a given integer 

labels = np.array(labels)   
labels = np.expand_dims(labels, axis=3) 

print("Unique labels in label dataset are: ", np.unique(labels))
# %%
############### LABELING DEFINITION FOR A BINARY MASK #############
labels = []
for i in range(mask_dataset.shape[0]):
    labels.append(mask_dataset[i])  # No need for conversion here

labels = np.array(labels)

#labels = np.expand_dims(labels, axis=3)

print("Unique labels in label dataset are: ", np.unique(labels))

############# WEIGHTS CALCULATION USING APPEARENCE FRECUENCY ##############
weights = calculate_weights(labels)
print(weights)
# %%
############## SANITY CHECK, VIEW LINK TO LABEL ##############

image_number = random.randint(0, len(image_dataset))
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.imshow(image_dataset[image_number])
plt.subplot(122)
plt.imshow(labels[image_number][:,:,0])
plt.show()
# %%
############### DEFINE TEST AND TRAINING DATASETS AND DATALOADERS ###########
# Reshape labels to 2D array
labels_2d = labels.reshape(-1, 1)  # shape: (batch_size * size_x * size_y, 1)
labels_2d = torch.tensor(labels_2d)

# Create a OneHotEncoder instance
encoder = OneHotEncoder(sparse_output=False, dtype=np.uint8)  # adjust dtype as needed

# Fit and transform the labels
fit = encoder.fit(labels_2d)
onehot_labels_2 = encoder.transform(labels_2d)
batch_size_2,size_x,size_y, _ =  labels.shape
onehot_labels_2d = onehot_labels_2.reshape(batch_size_2,size_x,size_y,-1)
onehot_labels_2d = torch.tensor(onehot_labels_2d)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(image_dataset, onehot_labels_2d, test_size=0.25, random_state=45)

X_train_pt = torch.tensor(X_train).transpose(1, 3)
X_test_pt = torch.tensor(X_test).transpose(1, 3)
y_train_pt = torch.tensor(y_train, dtype= torch.uint8).transpose(1, 3)
y_test_pt = torch.tensor(y_test, dtype= torch.uint8).transpose(1, 3)

train_dataset = torch.utils.data.TensorDataset(X_train_pt, y_train_pt)
test_dataset = torch.utils.data.TensorDataset(X_test_pt, y_test_pt)

batch_size = 20
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size = 20, shuffle=False)
# %%
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
train_batch_weigts = []
batch_labels = []

for i in range(y_train_pt.shape[0]):
        y_train_np = np.argmax(y_train_pt[i], axis=0)
        batch_labels.append(y_train_np)
        batch_labels_array = np.array(batch_labels)
        batch_weight = calculate_weights(batch_labels)
        train_batch_weigts.append(batch_weight)
train_batch_weigts = np.array(train_batch_weigts)
train_weights_tensor = torch.from_numpy(train_batch_weigts).to(device)
        
# %%
############### MEMORY USAGE OF TENSORS ###############
labels_tensor_usage = labels_2d.element_size() * labels_2d.nelement() 
print(f"Labels Tensor  Memory usage: {labels_tensor_usage / (1024 * 1024):.2f} MB")

onehot_memory_usage = onehot_labels_2d.element_size() * onehot_labels_2d.nelement()
print(f"One Hot Memory usage: {onehot_memory_usage / (1024 * 1024):.2f} MB")
#print(f"Sk One hot Memory usage: {onehot_labels_2d.nbytes / (1024 * 1024):.2f} MB")

# Calculate the total tensors memory usage (in bytes)
X_train_memory_usage = X_train_pt.element_size() * X_train_pt.nelement()
X_test_memory_usage = X_test_pt.element_size() * X_test_pt.nelement()
y_train_memory_usage = y_train_pt.element_size() * y_train_pt.nelement()
y_test_memory_usage = y_test_pt.element_size() * y_test_pt.nelement()

print(f"X_train Memory usage: {X_train_memory_usage / (1024 * 1024):.2f} MB")
print(f"X_test Memory usage: {X_test_memory_usage / (1024 * 1024):.2f} MB")
print(f"y_train Memory usage: {y_train_memory_usage / (1024 * 1024):.2f} MB")
print(f"y_test Memory usage: {y_test_memory_usage / (1024 * 1024):.2f} MB")

# %%
############### TRAINING AND TESTING THE MODEL #################
# Define the device (CPU for now, will move to GPU later)
n_classes = np.max(labels) + 1
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Define the model and loss function (CrossEntropyLoss with weights)
model = UNet(n_classes)
#model = binary_UNet(n_classes)
model.to(device) 
weights_tensor = torch.from_numpy(weights).to(device)
criterion = nn.CrossEntropyLoss(weight=weights_tensor,reduction='mean')
#criterion = nn.BCEWithLogitsLoss(weight=weights_tensor,reduction='mean')
#criterion = nn.BCELoss()


# Define the optimizer (e.g. Adam)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

#optimizer = optim.SGD(model.parameters(), lr=0.001)
##optimizer.step()
# %%
running_loss = 0.
last_loss = 0.
for i, data in enumerate(train_loader):
    # Every data instance is an input + label pair
    batch_x, batch_y = data     
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)    
    # Zero your gradients for every batch!
    optimizer.zero_grad()
        
    # Make predictions for this batch
    outputs = model(batch_x.float())
    # Calculate probabiities from the outputs
    m = nn.Sigmoid()
    sigmo = m(outputs)
       
    # Compute the loss and its gradients
    loss = criterion(sigmo, batch_y.float())
    loss.backward()
        
    # Adjust learning weights
    optimizer.step()
        
    # Gather data and report
    
    running_loss += loss.item()
    if i+1 == len(train_loader):
        last_loss = running_loss / len(train_loader) # loss per batch
        print('  batch {} loss: {}'.format(i + 1, last_loss))
        tb_x = epoch_index * len(train_loader) + i + 1
        tb_writer.add_scalar('Loss/train', last_loss, tb_x)
        running_loss = 0. # check if this is the last batch of the epoch

# %%

############### SOME CHECKS ON GPU MEMORY USAGE ###############

#torch.cuda.memory_usage(device)
#torch.cuda.get_device_capability(device)
#torch.cuda.memory_stats(device)
#torch.cuda.list_gpu_processes(device)
#torch.cuda.mem_get_info(device)
#torch.cuda.memory_allocated(device)
#torch.cuda.max_memory_allocated(device)
#torch.cuda.memory_reserved(device)
#torch.cuda.empty_cache()
torch.cuda.memory_cached(device)

##summary(model, input_size = (3, 256, 256), batch_size = 16)
# %%
############### DEFINING TRAINING LOOP########
model,train_losses = train_loop(model,40,train_loader,device,optimizer,criterion)
# %%
############### DEFINING TRAINING LOOP WITH FOCAL LOSS########
model,train_losses = train_loop_1(model,40,train_loader,device,optimizer,weights_tensor,2)
# %%
############### NEW TRAINNING LOOP WITH FOCAL LOSS ########

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter(log_dir='logs/binary/fl_gm5_ep100_balanced_lr0.0001') #SummaryWriter(log_dir='logs'.format(timestamp))
epoch_number = 0
gamma = 5
epoch_number = 0
EPOCHS = 100

best_vloss = 1_000_000.

for epoch in range(EPOCHS):
    print('EPOCH {}:'.format(epoch_number + 1))
    
    # Make sure gradient tracking is on, and do a pass over the data
    model.train(True)
    avg_loss = fl_train_one_epoch(train_loader,device,optimizer,model,epoch_number,writer,weights_tensor,gamma)
    
    running_vloss = 0.0
    # Set the model to evaluation mode, disabling dropout and using population 
    # statistics for batch normalization.
    model.eval()

    # Disable gradient computation and reduce memory consumption.
    with torch.no_grad():
        for i, vdata in enumerate(test_loader):
            x, y = vdata
            x, y = x.to(device), y.to(device)
            voutputs = model(x.float())
            focal_loss = FocalLoss(gamma,alpha=weights_tensor)
            vloss = focal_loss(voutputs, y.float())
            running_vloss += vloss
    
    avg_vloss = running_vloss / (i + 1)
    print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))
    
    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avg_loss, 'Validation' : avg_vloss },
                    epoch_number + 1)
    writer.flush()
    
    # Track best performance, and save the model's state
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss

        #print(f"Best Validation Loss is: {best_vloss}")
        model_path = 'saved_models/binary/fl_balanced_gm5_lr0.0001_bt20-20_dataset_maiz_{}_epoch{}.pt'.format(timestamp, epoch_number+1)
        #torch.save(model.state_dict(), model_path)
        torch.save(model, model_path)
    epoch_number += 1
# %%
############### NEW TRAINNING LOOP WITH CROSS ENTROPY  ########
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter(log_dir='logs/binary/bce_balanced_ep100') #SummaryWriter(log_dir='logs'.format(timestamp))
epoch_number = 0
EPOCHS = 100

best_vloss = 1_000_000.

for epoch in range(EPOCHS):
    print('EPOCH {}:'.format(epoch_number + 1))
    
    # Make sure gradient tracking is on, and do a pass over the data
    model.train(True)
    avg_loss = train_one_epoch(train_loader,device,optimizer,model,criterion,epoch_number,writer)
    
    running_vloss = 0.0
    # Set the model to evaluation mode, disabling dropout and using population 
    # statistics for batch normalization.
    model.eval()

    # Disable gradient computation and reduce memory consumption.
    with torch.no_grad():
        for i, vdata in enumerate(test_loader):
            x, y = vdata
            x, y = x.to(device), y.to(device)
            voutputs = model(x.float())
            vloss = criterion(voutputs, y.float())
            running_vloss += vloss
    
    avg_vloss = running_vloss / (i + 1)
    print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))
    
    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avg_loss, 'Validation' : avg_vloss },
                    epoch_number + 1)
    writer.flush()
    
    # Track best performance, and save the model's state
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss

        #print(f"Best Validation Loss is: {best_vloss}")
        model_path = 'saved_models/binary/bce_balanced_ep100_lr0.0001_dataset_maiz{}_epoch{}.pt'.format(timestamp, epoch_number+1)
        #torch.save(model.state_dict(), model_path)
        torch.save(model, model_path)
    epoch_number += 1
# %%
############### NEW TRAINNING LOOP WITH BCE LOSS  ########
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter(log_dir='logs/binary/bce_ep100_lr0.0001') #SummaryWriter(log_dir='logs'.format(timestamp))
epoch_number = 0
EPOCHS = 100

best_vloss = 1_000_000.

for epoch in range(EPOCHS):
    print('EPOCH {}:'.format(epoch_number + 1))
    
    # Make sure gradient tracking is on, and do a pass over the data
    model.train(True)
    avg_loss = binary_train_one_epoch(train_loader,device,optimizer,model,criterion,epoch_number,writer)
    
    running_vloss = 0.0
    # Set the model to evaluation mode, disabling dropout and using population 
    # statistics for batch normalization.
    model.eval()

    # Disable gradient computation and reduce memory consumption.
    with torch.no_grad():
        for i, vdata in enumerate(test_loader):
            x, y = vdata
            x, y = x.to(device), y.to(device)
            voutputs = model(x.float())
            m = nn.Sigmoid()
            sigmo = m(voutputs)
            vloss = criterion(sigmo, y.float())
            running_vloss += vloss
    
    avg_vloss = running_vloss / (i + 1)
    print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))
    
    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avg_loss, 'Validation' : avg_vloss },
                    epoch_number + 1)
    writer.flush()
    
    # Track best performance, and save the model's state
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss

        #print(f"Best Validation Loss is: {best_vloss}")
        model_path = 'saved_models/binary/bce_8bits_ep100_lr0.0001_dataset_maiz_{}_epoch{}.pt'.format(timestamp, epoch_number+1)
        #torch.save(model.state_dict(), model_path)
        torch.save(model, model_path)
    epoch_number += 1
# %%
'''
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter(log_dir='logs/binary/bce_balanced_ep100') #SummaryWriter(log_dir='logs'.format(timestamp))
epoch_index = 0
running_loss = 0.
last_loss = 0.
for i, data in enumerate(train_loader):
    # Every data instance is an input + label pair
    batch_x, batch_y = data     
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)    
    # Zero your gradients for every batch!
    optimizer.zero_grad()
        
    # Make predictions for this batch
    outputs = model(batch_x.float())
    m = nn.Sigmoid()
    sigmo = m(outputs)

    loss = criterion(sigmo, batch_y.float())
    
    # Compute the loss and its gradients
    loss = criterion(outputs, batch_y.float())

    loss.backward()

        
    # Adjust learning weights
    optimizer.step()
        
    # Gather data and report
    
    running_loss += loss.item()
    if i+1 == len(train_loader):
        last_loss = running_loss / len(train_loader) # loss per batch
        print('  batch {} loss: {}'.format(i + 1, last_loss))
        tb_x = epoch_index * len(train_loader) + i + 1
        writer.add_scalar('Loss/train', last_loss, tb_x)
        running_loss = 0. # check if this is the last batch of the epoch
# %%
m = nn.Sigmoid()
loss = nn.BCELoss()
input = torch.randn(3, 2, requires_grad=True)
target = torch.rand(3, 2, requires_grad=False)
sigmo = m(input)
# %%
output = loss(sigmo, target)
# %%
output.backward()
# %%
loss = nn.BCEWithLogitsLoss()
input = torch.randn(3, requires_grad=True)
target = torch.empty(3).random_(2)
# %%
output = loss(input, target)
# %%
output.backward()
'''
# %%
################ DEFINING TESTING LOOP ##########
# Evaluate the model on the test dataset

val_losses = test_loop(model,40,test_loader,device,criterion)
# %%

val_losses = test_loop(model,40,test_loader,device,weights_tensor,2)
# %%
############### SAVING THE MODEL ###############
# Specify a path
PATH = "saved_models/state_dict_model_ep20_bt30_img309.pt"
PATH_2 = "saved_models/binary/fl_balanced_gm5_lr0.0001_bt20-20_dataset_maiz_20241025_144238_epoch65.pt"
# %%
torch.save(model, PATH_2)
# %%
# Load
model_loaded = torch.load(PATH_2)
model_loaded.eval()
# %%
############### SEEING SUMMARY ###############
#summary(model_loaded, input_size = (3, 256, 256), batch_size = 60)
batch_size = 1
summary(model_loaded, input_size = (batch_size, 3, 768, 768))
# %%
############### GRAPHIC OS TRAIN AND VALIDATION LOSS ###############

plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train and Validation Loss')
plt.legend()
plt.show()
# %%

############### MAKING A PREDICTION ON A TEST IMAGES ###############

input_tensor = X_test_pt
input_dataset = torch.utils.data.TensorDataset(input_tensor)
input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
model_loaded.to(device)
# Set the model to evaluation mode
model_loaded.eval()
# %%

# Initialize an empty list to store all predictions

all_predictions = []
for batch in input_loader:
    input_batch = batch[0].to(device)
    output_tensor = model(input_batch.float())
    # Append the predictions for this batch to the list
    all_predictions.append(output_tensor.cpu().detach().numpy())

# Concatenate all predictions into a single tensor
all_predictions = np.concatenate(all_predictions, axis=0)

# %%
# Iterate over each prediction and visualize
for i in range(len(all_predictions)):
    output_prediction = all_predictions[i]
    output_prediction = torch.sigmoid(torch.from_numpy(output_prediction))  # apply sigmoid activation
    output_prediction = output_prediction.detach().cpu().numpy()  ##Convert to ndarray
    output_prediction_trasposed = np.transpose(output_prediction, (2, 1, 0))  ##Transpose Dimension (height, width, channels)
    predicted_img = np.argmax(output_prediction_trasposed, axis=2)  ##PREDICTION
    y_test_argmax = np.argmax(y_test_pt.transpose(3, 1), axis=3)

    # Get the corresponding test image and ground truth label
    test_img = X_test[i]
    ground_truth = y_test_argmax[i]

    print(f"Image predicted: {i}")

    # Visualize the prediction
    plt.figure(figsize=(12, 8))
    plt.subplot(231)
    plt.title('Testing Image')
    plt.imshow(test_img)
    plt.imshow(np.reshape(test_img, (patch_size, patch_size, 3)) / 65535.0)  # Scale to [0, 1] range
    plt.subplot(232)
    plt.title('Testing Label')
    plt.imshow(ground_truth)
    plt.subplot(233)
    plt.title('Prediction on test image')
    plt.imshow(predicted_img)
    plt.show()
# %%
'''

image_number = random.randint(0, len(input_dataset))
output_prediction = torch.sigmoid(output_tensor)  # apply sigmoid activation
output_prediction = output_prediction.detach().cpu().numpy() ##Convert to ndarray
output_prediction_trasposed = np.transpose(output_prediction, (0,3,2,1)) ##Transpose Dimension (batch,height,widht,channels)
y_pred_argmax=np.argmax(output_prediction_trasposed, axis=3)
predicted_img=np.argmax(output_prediction_trasposed, axis=3)[image_number,:,:] ##PREDICTION
y_test_argmax=np.argmax(y_test, axis=3)
ground_truth=y_test_argmax[image_number]##REFERENCE LABEL
test_img = X_test[image_number]
test_img_input=np.expand_dims(test_img, 0) ##TEST IMG
'''

# %%
############### GRAPHIC COMPARISON OF THE PREDICTION ############
plt.figure(figsize=(12, 8))
plt.subplot(231)
plt.title('Testing Image')
plt.imshow(test_img)
plt.subplot(232)
plt.title('Testing Label')
plt.imshow(ground_truth)
plt.subplot(233)
plt.title('Prediction on test image')
plt.imshow(predicted_img)
plt.show()

# %%

'''

def f1_score(y_pred, y_true):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def iou(y_pred, y_true):
    intersection = (y_pred * y_true).sum()
    union = (y_pred + y_true).sum() - intersection
    iou = intersection / union
    return iou
IoU = iou(predicted_img,ground_truth)
f1 = f1_score_multiclass(ground_truth,predicted_img)
'''
# %%
############### ACCURACY OF THE PREDICTION ###############
# Convert predictions to class labels (60, 256, 256)

# %%

# Calculate Mean IoU
IOU_keras = MeanIoU(num_classes=n_classes)  
IOU_keras.update_state(y_test_argmax, all_predictions_class_labels)
print("Mean IoU =", IOU_keras.result().numpy())
# %%

# Calculate Mean IoU
all_predictions_class_labels = np.argmax(all_predictions, axis=1)
all_predictions_class_labels = torch.from_numpy(all_predictions_class_labels)

iou = iou_pytorch(all_predictions_class_labels, y_test_argmax, n_classes)
mean_iou = iou.mean()
print("Mean IoU =", mean_iou.item())

# %%
'''

# Create a dummy input
input_tensor = torch.randn(1, 3, 256, 256)

# Measure time on CPU
model.cpu()
start_time = time.time()
output = model(input_tensor)
end_time = time.time()
cpu_time = (end_time - start_time)
print(f"CPU time: {cpu_time:.4f} seconds")
# %%

# Measure time on GPU (if available)
if torch.cuda.is_available():
    model.cuda()
    start_time = time.time()
    output = model(input_tensor)
    end_time = time.time()
    gpu_time = end_time - start_time
    print(f"GPU time: {gpu_time:.4f} seconds")
output = model(input_tensor)

##summary(model, input_size = (3, 256, 256), batch_size = 16)
# %%
'''