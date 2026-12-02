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
from sklearn.preprocessing import MinMaxScaler, StandardScaler
scaler = MinMaxScaler()
scaler_2 = MinMaxScaler((0,1))
import rasterio
import random
# %%
###RESIZING IMAGE

# %%
'''
path_img= "binary_data/useful_info/quininde/images/"
path_mask= "binary_data/useful_info/quininde/masks/"
#path_mask= "images/binary_masks/mascaras/"
new_size = 256
'''
# %%
def resize_binary_image(path_img,path_mask,new_size):
    image_dataset = [] 
    ##img_dir = "data/img_subset"  # Enter Directory of all images
    img_dir = path_img
    data_img_path = os.path.join(img_dir,'*f')
    files_img = glob.glob(data_img_path)

    mask_dir = path_mask
    data_path = os.path.join(mask_dir,'*f')
    files = glob.glob(data_path)
    patch_size = new_size

    for f1 in files_img:  
                image = rasterio.open(f1).read()
                ##print(image)
                #Only read tif images...

                SIZE_X = (image.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
                SIZE_Y = (image.shape[1]//patch_size)*patch_size #Nearest size divisible by our patch size
                image = image.transpose((1, 2, 0))
                image = image.astype(np.uint8)
                #image = (image/256).astype(np.uint8)
                
                
                large_image = Image.fromarray(image)
                # Transpose the array to (height, width, channels)
                    
                large_image = large_image.crop((0 ,0, SIZE_X, SIZE_Y))  #Crop from top left corner
                #large_image = image[:SIZE_Y, :SIZE_X, :]
                
                #image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
                large_image = np.array(large_image)
                #large_image = large_image.astype(np.float32)
                if SIZE_X < patch_size or SIZE_Y < patch_size:
                    print(f"Warning: Image {f1} is smaller than the patch size. Skipping.")
                    continue             
            
                    #Extract patches from each image
                patches_img = patchify(large_image, (patch_size, patch_size, 3), step=patch_size)
                for i in range(patches_img.shape[0]):
                        for j in range(patches_img.shape[1]):
                                
                            single_patch_img = patches_img[i,j,:,:] ##Acceder al parche individual
                                
                            #Use minmaxscaler instead of just dividing by 255. 
                            #single_patch_img = scaler.fit_transform(single_patch_img.reshape(-1, single_patch_img.shape[-1])).reshape(single_patch_img.shape)
                                
                            #single_patch_img = (single_patch_img.astype('float32')) / 255. 
                            single_patch_img = single_patch_img[0] #Drop the extra unecessary dimension that patchify adds.                               
                            image_dataset.append(single_patch_img)
    image_dataset = np.array(image_dataset)

    mask_dataset = [] 


    for f1 in files:  
                mask = rasterio.open(f1).read()
                #mask = mask[:, :, np.newaxis]

                ##print(image)
                SIZE_X = (mask.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
                SIZE_Y = (mask.shape[1]//patch_size)*patch_size
                # Transpose the array to (height, width, channels)
                mask = mask.transpose((1,2,0))
                
                mask = mask.astype(np.uint8)
                #Nearest size divisible by our patch size
                #large_mask = Image.fromarray(mask)
                large_mask = mask[:SIZE_Y, :SIZE_X, :]  #Crop from top left corner
                #image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
                large_mask = np.array(large_mask)
                large_mask = large_mask.astype(np.float32)

                #Extract patches from each image
                patches_mask = patchify(large_mask, (patch_size, patch_size, 1), step=patch_size)  #Step=256 for 256 patches means no overlap

                
                for i in range(patches_mask.shape[0]):
                    for j in range(patches_mask.shape[1]):
                        patches_mask = patches_mask.astype(np.uint8)
                                
                        single_patch_mask = patches_mask[i,j,:,:] ##Acceder al parche individual
                                
                        #Use minmaxscaler instead of just dividing by 255. 
                        single_patch_mask = scaler_2.fit_transform(single_patch_mask.reshape(-1, single_patch_mask.shape[-1])).reshape(single_patch_mask.shape)
                                
                        #single_patch_img = (single_patch_img.astype('float32')) / 255. 
                        single_patch_mask = single_patch_mask[0]
                        single_patch_mask = single_patch_mask.astype(np.uint8) #Drop the extra unecessary dimension that patchify adds.                               
                        mask_dataset.append(single_patch_mask)


    mask_dataset =  np.array(mask_dataset)
    return image_dataset, mask_dataset
# %%     
'''
image_dataset = [] 
    ##img_dir = "data/img_subset"  # Enter Directory of all images
img_dir = path_img
data_img_path = os.path.join(img_dir,'*f')
files_img = glob.glob(data_img_path)

mask_dir = path_mask
data_path = os.path.join(mask_dir,'*f')
files = glob.glob(data_path)
patch_size = new_size

for f1 in files_img:  
            image = rasterio.open(f1).read()
            ##print(image)
            #Only read tif images...

            SIZE_X = (image.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
            SIZE_Y = (image.shape[1]//patch_size)*patch_size #Nearest size divisible by our patch size
            image = image.transpose((1, 2, 0))
            image = image.astype(np.uint8)
            large_image = Image.fromarray(image)
            # Transpose the array to (height, width, channels)
                    
            large_image = large_image.crop((0 ,0, SIZE_X, SIZE_Y))  #Crop from top left corner
                
            #image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
            large_image = np.array(large_image)
            #large_image = large_image.astype(np.float32)
            if SIZE_X < patch_size or SIZE_Y < patch_size:
                print(f"Warning: Image {f1} is smaller than the patch size. Skipping.")
                continue             
            
                #Extract patches from each image
            patches_img = patchify(large_image, (patch_size, patch_size, 3), step=patch_size)
            for i in range(patches_img.shape[0]):
                    for j in range(patches_img.shape[1]):
                                
                        single_patch_img = patches_img[i,j,:,:] ##Acceder al parche individual
                                
                        #Use minmaxscaler instead of just dividing by 255. 
                        #single_patch_img = scaler.fit_transform(single_patch_img.reshape(-1, single_patch_img.shape[-1])).reshape(single_patch_img.shape)
                                
                        #single_patch_img = (single_patch_img.astype('float32')) / 255. 
                        single_patch_img = single_patch_img[0] #Drop the extra unecessary dimension that patchify adds.                               
                        image_dataset.append(single_patch_img)
image_dataset = np.array(image_dataset)

mask_dataset = [] 


for f1 in files:  
            mask = rasterio.open(f1).read()
            #mask = mask[:, :, np.newaxis]

            ##print(image)
            SIZE_X = (mask.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
            SIZE_Y = (mask.shape[1]//patch_size)*patch_size
            # Transpose the array to (height, width, channels)
            mask = mask.transpose((1,2,0))
                
            mask = mask.astype(np.uint8)
            #Nearest size divisible by our patch size
            #large_mask = Image.fromarray(mask)
            large_mask = mask[:SIZE_Y, :SIZE_X, :]  #Crop from top left corner
            #image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
            large_mask = np.array(large_mask)
            large_mask = large_mask.astype(np.float32)

            #Extract patches from each image
            patches_mask = patchify(large_mask, (patch_size, patch_size, 1), step=patch_size)  #Step=256 for 256 patches means no overlap

                
            for i in range(patches_mask.shape[0]):
                for j in range(patches_mask.shape[1]):
                    patches_mask = patches_mask.astype(np.uint8)
                                
                    single_patch_mask = patches_mask[i,j,:,:] ##Acceder al parche individual
                                
                    #Use minmaxscaler instead of just dividing by 255. 
                    single_patch_mask = scaler.fit_transform(single_patch_mask.reshape(-1, single_patch_mask.shape[-1])).reshape(single_patch_mask.shape)
                                
                    #single_patch_img = (single_patch_img.astype('float32')) / 255. 
                    single_patch_mask = single_patch_mask[0]
                    single_patch_mask = single_patch_mask.astype(np.uint8) #Drop the extra unecessary dimension that patchify adds.                               
                    mask_dataset.append(single_patch_mask)


mask_dataset =  np.array(mask_dataset)
# %%
        

image_number = random.randint(0, len(image_dataset))
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.imshow(np.reshape(image_dataset[image_number], (patch_size, patch_size, 3)))
plt.subplot(122)
plt.imshow(np.reshape(mask_dataset[image_number], (patch_size, patch_size)))
plt.show()
'''
# %%

def resize_image(path_img,path_mask,new_size):
    '''
    This function resize an images and masks to a specified size
    ''' 
    image_dataset = [] 
    ##img_dir = "data/img_subset"  # Enter Directory of all images
    img_dir = path_img
    data_img_path = os.path.join(img_dir,'*f')
    files_img = glob.glob(data_img_path)

    patch_size = new_size
    for f1 in files_img:  
            image = rasterio.open(f1).read()
            ##print(image)
            #Only read tif images...
            SIZE_X = (image.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
            SIZE_Y = (image.shape[1]//patch_size)*patch_size #Nearest size divisible by our patch size
            image = image.transpose((1, 2, 0))
            image = image.astype(np.uint8)
            large_image = Image.fromarray(image)
            # Transpose the array to (height, width, channels)
                
            large_image = large_image.crop((0 ,0, SIZE_X, SIZE_Y))  #Crop from top left corner
            #image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
            large_image = np.array(large_image)
            #large_image = large_image.astype(np.float32)
            if SIZE_X < patch_size or SIZE_Y < patch_size:
                print(f"Warning: Image {f1} is smaller than the patch size. Skipping.")
                continue             
        
                #Extract patches from each image
            patches_img = patchify(large_image, (patch_size, patch_size, 3), step=patch_size)
            for i in range(patches_img.shape[0]):
                    for j in range(patches_img.shape[1]):
                            
                        single_patch_img = patches_img[i,j,:,:] ##Acceder al parche individual
                            
                        #Use minmaxscaler instead of just dividing by 255. 
                        #single_patch_img = scaler.fit_transform(single_patch_img.reshape(-1, single_patch_img.shape[-1])).reshape(single_patch_img.shape)
                            
                        #single_patch_img = (single_patch_img.astype('float32')) / 255. 
                        single_patch_img = single_patch_img[0] #Drop the extra unecessary dimension that patchify adds.                               
                        image_dataset.append(single_patch_img)  
    
    ###RESIZING MASK

    mask_dataset = [] 

    ##mask_dir = "data/masks_subset"  # Enter Directory of all masks
    mask_dir = path_mask
    data_path = os.path.join(mask_dir,'*f')
    files = glob.glob(data_path)

    for f1 in files:  
            mask = rasterio.open(f1).read() #1
            ##print(image)
            
            SIZE_X = (mask.shape[2]//patch_size)*patch_size #Nearest size divisible by our patch size
            SIZE_Y = (mask.shape[1]//patch_size)*patch_size

            # Transpose the array to (height, width, channels)
            mask = mask.transpose((1, 2, 0))
            mask = mask.astype(np.uint8)
            #Nearest size divisible by our patch size
            large_mask = Image.fromarray(mask)
            large_mask = large_mask.crop((0 ,0, SIZE_X, SIZE_Y))  #Crop from top left corner

            #image = image.resize((SIZE_X, SIZE_Y))  #Try not to resize for semantic segmentation
            large_mask = np.array(large_mask)
            #large_mask = large_mask.astype(np.float32)

            #Extract patches from each image
            patches_mask = patchify(large_mask, (patch_size, patch_size, 3), step=patch_size)  #Step=256 for 256 patches means no overlap
            

            
            for i in range(patches_mask.shape[0]):
                for j in range(patches_mask.shape[1]):
                            
                    single_patch_mask = patches_mask[i,j,:,:] ##Acceder al parche individual
                            
                    #Use minmaxscaler instead of just dividing by 255. 
                    #single_patch_mask = scaler.fit_transform(single_patch_mask.reshape(-1, single_patch_mask.shape[-1])).reshape(single_patch_mask.shape)
                            
                    #single_patch_img = (single_patch_img.astype('float32')) / 255. 
                    single_patch_mask = single_patch_mask[0] #Drop the extra unecessary dimension that patchify adds.                               
                    mask_dataset.append(single_patch_mask)
            
        

    image_dataset = np.array(image_dataset)
    mask_dataset =  np.array(mask_dataset)
    return image_dataset, mask_dataset

# %%
