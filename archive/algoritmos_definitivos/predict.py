# %%
#import cv2
import numpy as np
from matplotlib import pyplot as plt
from patchify import patchify, unpatchify
from PIL import Image
import rasterio
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
from model1 import UNet
import torch
from PIL import Image
from accuracy import iou_pytorch  
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
import random

# %%
############### LOAD PRE-SAVED MODEL  ###############
PATH_2 = "saved_models/binary/bce_8bits_ep100_lr0.0001_dataset_maiz_20241024_185420_epoch52.pt"
model = torch.load(PATH_2)
n_classes = 2
# Define the device (CPU for now, will move to GPU later)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# %%
############### DEFINE PYTORCH PREDICTIO FUNCTION  ###############
def pred_func(input_loader):
    # Move the batch to the GPU (if available)
    # Set the model to evaluation model
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in input_loader:
            input_batch = batch[0].to(device)
            output_tensor = model(input_batch.float())
        return output_tensor.detach().cpu().numpy()  
# %%
###############################################
#Predict patch by patch with no smooth blending
###############################################
imagen_path = "images/binary_masks/mosaicos_arcgis/marcabeli_423_8bits.tif"
#imagen_path = "images/binary_masks/mosaicos_arcgis/quininde_423_8bits.tif"
#imagen_path = "images/binary_masks/mosaicos_arcgis/santa_lucia_423_8bits.tif"
#imagen_path = "images/binary_masks/mosaicos_arcgis/loma_sargentillo_423_8bits.tif"
#imagen_path = "images/binary_masks/mosaicos_arcgis/isidro_ayora_423_8bits.tif"
#imagen_path = "images/binary_masks/mosaicos_arcgis/bellavista_423_8bits.tif"
#imagen_path = "images/mosaicos_arcgis/rio_bamba_8bits.tif"
#imagen_path = "images/mosaicos_arcgis/guano_t1_8bits.tif"
#imagen_path = "images/mosaicos_arcgis/guamote_t1_8bits.tif"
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

Image.MAX_IMAGE_PIXELS = 600000000
# %%
############### MAKE TESELATION FOR INFERENCE  ###############
#image = rasterio.open("images/mosaicos_preli/imagen_recortada.tif").read()
patch_size = 256
SIZE_X = (image.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
SIZE_Y = (image.shape[1]//patch_size)*patch_size #Nearest size divisible by our patch size
# Transpose the array to (height, width, channels)
image = image.transpose((1, 2, 0))
image = image.astype(np.uint8)
large_img = Image.fromarray(image)
large_img = large_img.crop((0 ,0, SIZE_X,SIZE_Y))
#Crop from top left corner
#image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
large_img = np.array(large_img)
##large_img = large_img.reshape((SIZE_X, SIZE_Y, 3))  
patches_img = patchify(large_img, (patch_size, patch_size, 3), step=patch_size)

#Step=256 for 256 patches means no overlap
patches_img = patches_img[:,:,0,:,:,:]
# %%
############### MAKE INFERENCE FOR EVERY TESEL  ###############
patched_prediction = []
all_predictions = []
for i in range(patches_img.shape[0]):
    for j in range(patches_img.shape[1]):
        
        single_patch_img = patches_img[i,j,:,:,:]
        
        #Use minmaxscaler instead of just dividing by 255. 
        #single_patch_img = scaler.fit_transform(single_patch_img.reshape(-1, single_patch_img.shape[-1])).reshape(single_patch_img.shape)
        # Convert input image to PyTorch tensor
        input_tensor = torch.from_numpy(single_patch_img).unsqueeze(0).permute(0,3,1,2)  # Add batch dimension
        input_dataset = torch.utils.data.TensorDataset(input_tensor)
        input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
        #single_patch_img = np.expand_dims(single_patch_img, axis=0)
        pred = pred_func(input_loader) #return detach
        all_predictions.append(pred)
        pred = np.argmax(pred, axis=1)
        pred = pred[0, :,:]                                 
        patched_prediction.append(pred)
all_predictions_2 = np.concatenate(all_predictions,axis=0)
patched_prediction = np.array(patched_prediction)
patched_prediction = np.reshape(patched_prediction, [patches_img.shape[0], patches_img.shape[1], 
                                            patches_img.shape[2], patches_img.shape[3]])

unpatched_prediction = unpatchify(patched_prediction, (large_img.shape[0], large_img.shape[1]))
# %%
############### MAKE BINARY INFERENCE FOR EVERY TESEL  ###############
patched_prediction = []
all_predictions = []
for i in range(patches_img.shape[0]):
    for j in range(patches_img.shape[1]):
        
        single_patch_img = patches_img[i,j,:,:,:]
        
        #Use minmaxscaler instead of just dividing by 255. 
        #single_patch_img = scaler.fit_transform(single_patch_img.reshape(-1, single_patch_img.shape[-1])).reshape(single_patch_img.shape)
        # Convert input image to PyTorch tensor
        input_tensor = torch.from_numpy(single_patch_img).unsqueeze(0).permute(0,3,1,2)  # Add batch dimension
        input_dataset = torch.utils.data.TensorDataset(input_tensor)
        input_loader = torch.utils.data.DataLoader(input_dataset, shuffle=False)
        #single_patch_img = np.expand_dims(single_patch_img, axis=0)
        pred = pred_func(input_loader) #return detach
        all_predictions.append(pred)
        pred = np.argmax(pred, axis=1)
        pred = pred[0, :,:]
                                 
        #patched_prediction.append(pred)
all_predictions_2 = np.concatenate(all_predictions,axis=0)

for i in range(len(all_predictions_2)):
    output_prediction = all_predictions_2[i]
    output_prediction = torch.sigmoid(torch.from_numpy(output_prediction))

    output_prediction = output_prediction.detach().cpu().numpy()
    predicted_img = np.argmax(output_prediction, axis=0)

    #output_prediction = np.transpose(output_prediction,(2,1,0))
    #output_prediction = output_prediction[0, :,:]
    patched_prediction.append(predicted_img)
patched_prediction = np.array(patched_prediction)

patched_prediction = np.reshape(patched_prediction, [patches_img.shape[0], patches_img.shape[1], 
                                            patches_img.shape[2], patches_img.shape[3]])

unpatched_prediction = unpatchify(patched_prediction, (large_img.shape[0], large_img.shape[1]))
# %%
plt.figure(figsize=(12, 8))
plt.subplot(231)
plt.title('Prediction Image')
plt.imshow(unpatched_prediction)
# %%
############### LOADING MASK ############### 
#mask_path = "images/mascaras/rio_bamba_4.tif"
mask_path = "images/mascaras/colta_237_7.tif"
mask = rasterio.open(mask_path)

with rasterio.open(mask_path) as src:
    # Seleccionar solo las bandas 1, 2 y 3 (por ejemplo)
    bandas_seleccionadas = [1, 2, 3]
    mask = src.read(bandas_seleccionadas)
    transform = src.transform
    metadata = src.meta.copy()
    metadata.update({
        "count": len(bandas_seleccionadas),
        "height": image.shape[1],
        "width": image.shape[2],
        "transform": transform
    })

############### MAKE TESELATION FOR MASK  ###############
mask_dataset = []
patch_size = 256
SIZE_X = (mask.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
SIZE_Y = (mask.shape[1]//patch_size)*patch_size #Nearest size divisible by our patch size
##SIZE_X = image.shape[2]
##SIZE_Y = image.shape[1]
mask = mask.astype(np.uint8)
# Transpose the array to (height, width, channels)
mask = mask.transpose((1, 2, 0))
large_mask = Image.fromarray(mask)
large_mask = large_mask.crop((0 ,0, SIZE_X,SIZE_Y))
#Crop from top left corner
#image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
large_mask = np.array(large_mask)
##large_img = large_img.reshape((SIZE_X, SIZE_Y, 3))  
patches_mask = patchify(large_mask, (patch_size, patch_size, 3), step=patch_size)
for i in range(patches_mask.shape[0]):

    for j in range(patches_mask.shape[1]):
                            
        single_patch_mask = patches_mask[i,j,:,:] ##Acceder al parche individual
                            
        #Use minmaxscaler instead of just dividing by 255. 
        #single_patch_mask = scaler.fit_transform(single_patch_mask.reshape(-1, single_patch_mask.shape[-1])).reshape(single_patch_mask.shape)                        
        #single_patch_img = (single_patch_img.astype('float32')) / 255. 
        single_patch_mask = single_patch_mask[0] #Drop the extra unecessary dimension that patchify adds.                               
        mask_dataset.append(single_patch_mask)
mask_dataset =  np.array(mask_dataset)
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
############### DEFINE ONE HOT LABELS FOR MASKS ###########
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
# %%
############### ACCURACY OF THE PREDICTION ############### 
predictions_class_labels = np.argmax(all_predictions_2, axis=1)
predictions_class_labels = torch.from_numpy(predictions_class_labels)
onehot_labels_2d = onehot_labels_2d.permute(0,3,1,2)
y_test_argmax=torch.argmax(onehot_labels_2d, axis=1)
#y_test_argmax = torch.from_numpy(y_test_argmax)
#y_test_argmax = torch.nn.functional.pad(predictions_class_labels, (0, 0, 0, 0), mode='constant', value=0)
# Calculate Mean IoU
#all_predictions_class_labels = torch.from_numpy(predictions_class_labels)
iou = iou_pytorch(predictions_class_labels, y_test_argmax, n_classes)
mean_iou = iou.mean()
print("Mean IoU =", mean_iou.item())
# %%
############### CHECK OF THE MASK AND PREDICTION ############### 
image_number = random.randint(0, len(predictions_class_labels))
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.title('Mask')
plt.imshow(y_test_argmax[image_number]) 
plt.subplot(122)
plt.title('Prediction')
plt.imshow(predictions_class_labels[image_number])
plt.show()
# %%
############### LABEL TO RGB ###############

def label_to_rgb(predicted_image):

    unlabeled = np.array([0,0,0])
    cultivo = np.array([189,190,190])
    vegetacion_herbacea = np.array([38,155,0])
    infraestructura = np.array([250,183,33])
    bosque = np.array([242,254,42])
    pasto = np.array([0,252,34])
    plantacion_forestal = np.array([8,252,253])
    matorral = np.array([51,179,253])
    paramo = np.array([255,39,252])
    suelo_aereal = np.array([255,43,24])
    #cuerpo_agua = np.array([88,19,252])
    #invernadero = np.array([255,43,24])
    
    
    segmented_img = np.empty((predicted_image.shape[0], predicted_image.shape[1], 3))
    
    segmented_img[(predicted_image == 0)] = unlabeled
    segmented_img[(predicted_image == 1)] = cultivo
    segmented_img[(predicted_image == 2)] = vegetacion_herbacea
    segmented_img[(predicted_image == 3)] = infraestructura
    segmented_img[(predicted_image == 4)] = bosque
    segmented_img[(predicted_image == 5)] = pasto
    segmented_img[(predicted_image == 6)] = plantacion_forestal
    segmented_img[(predicted_image == 7)] = matorral
    segmented_img[(predicted_image == 8)] = paramo
    #segmented_img[(predicted_image == 9)] = cuerpo_agua
    segmented_img[(predicted_image == 9)] = suelo_aereal
    

    segmented_img = segmented_img.astype(np.uint8)

    return(segmented_img)
# %%
########################
#Plot and save results
prediction_without_smooth_blending=label_to_rgb(unpatched_prediction)
# %%
plt.figure(figsize=(12, 8))
plt.subplot(231)
plt.title('Prediction Image')
plt.imshow(prediction_without_smooth_blending)
# %%
############### SAVING THE IMAGE AS CLASSES  WITH ORIGINAL PROJECTION ###############
# Define the output file path and CRS
output_path = "results/binary/bce_ep52_bt20-20_lr0.0001_ps256_marcabeli.tif"
output_crs = rasterio.crs.CRS.from_epsg(32317)  # Replace with the correct CRS for your image
# %%
# Create a new raster file with the correct CRS and dimensions
with rasterio.open(output_path, 'w', driver='GTiff', height=unpatched_prediction.shape[0],
                   width=unpatched_prediction.shape[1], count=1, dtype=rasterio.uint8,
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(4.7716370405862945, 0, 720019.233825, 0, -4.739650209560866,9817619.771041)) as dst:
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.3702361856640572, 0, 720020.564886, 0, -2.3702361856640572,9817619.337981)) as dst: ##COLTA
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.37023618566397, 0, 733786.017689, 0, -2.37023618566397,9838057.884610)) as dst: ##RIO BAMBA
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.3861072635550595, 0, 739066.473064, 0, -2.37023618566402,9841836.041090)) as dst: ##GUANO
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.3702361856640013, 0, 734310.961287, 0, -2.3702361856640013,9795583.252163)) as dst: ##GUAMOTE
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(4.77163704058632, 0, 570695.624277, 0, -4.7396502095611615,9856034.635990)) as dst: ##BELLAVISTA
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(4.756630658852203, 0, 581774.608920, 0, -4.7566306588522025,9808199.300000)) as dst: ##ISIDRO AYORA
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(4.7576071837427, 0, 597491.162395, 0, -4.757607183742802,9805506.514200)) as dst: ##LOMA SARGENTILLO
                   crs='EPSG:32317', transform= rasterio.transform.Affine(4.749737636081013, 0, 610903.239200, 0, -4.749737636081028,9590457.496900)) as dst: ##MARCABELI
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(4.757447178330144, 0, 592101.435094, 0, -4.757604270729125,9820176.110000)) as dst: ##SANTA LUCIA
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(4.7784910124219255, 0, 629952.191827, 0, -4.7794749042284215,10074676.134620)) as dst: ##QUININDE
    
    # Write the unpatched prediction to the new raster file
    dst.write(unpatched_prediction.astype(rasterio.uint8), 1)

# %%
############### SAVING THE IMAGE WITH ORIGINAL PROJECTION ###############
# Define the output file path and CRS
output_path_2 = "results/TANDA_8/colta/bce_ep52_bt20-20_lr0.0001_ps256_colta_RGB.tif"
output_crs = rasterio.crs.CRS.from_epsg(32317)  # Replace with the correct CRS for your image
# %%
# Create a new raster file with the correct CRS and dimensions
with rasterio.open(output_path_2, 'w', driver='GTiff', height=prediction_without_smooth_blending.shape[0],
                   width=prediction_without_smooth_blending.shape[1], count=3, dtype=rasterio.uint8,
                   crs='EPSG:32317', transform= rasterio.transform.Affine(2.3702361856640572, 0, 720020.564886, 0, -2.3702361856640572,9817619.337981)) as dst:
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.37023618566397, 0, 733786.017689, 0, -2.37023618566397,9838057.884610)) as dst:
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.3861072635550595, 0, 739066.473064, 0, -2.37023618566402,9841836.041090)) as dst: ##GUANO
                   #crs='EPSG:32317', transform= rasterio.transform.Affine(2.3702361856640013, 0, 734310.961287, 0, -2.3702361856640013,9795583.252163)) as dst: ##GUAMOTE
    # Write the unpatched prediction to the new raster file
    dst.write(prediction_without_smooth_blending[:,:,0].astype(rasterio.uint8), 1)
    dst.write(prediction_without_smooth_blending[:,:,1].astype(rasterio.uint8), 2)
    dst.write(prediction_without_smooth_blending[:,:,2].astype(rasterio.uint8), 3)

# %%

