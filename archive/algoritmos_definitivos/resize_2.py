# %%
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import box, Polygon
import numpy as np
import matplotlib.pyplot as plt
import os
#import cv2
# %%
############### DEFINE INPUT AND OUTPUT PATHS ###############
poligono_path = "data/shp/santo_domngo.shp" 
imagen_path = "images/mosaicos/santo_domingo_free.tif"
mask_path = "images/binary_masks/mascaras/maiz_isidro_ayora.tif"
output_folder = "binary_data/img_subset/"
output_folder_mask= "binary_data/masks_subset/"
output_folder_sattelite = "images/binary_masks/mosaicos_preli/"
imagen_recor_path = "images/binary_masks/mosaicos_preli/santo_domingo_recortado_423.jp2"
# %%
############### LOAD IRREGULAR POLIGON ###############
poligono = gpd.read_file(poligono_path)
# %%
############### LOAD SATTELITE IMAGE ###############
imagen = rasterio.open(imagen_path)

with rasterio.open(imagen_path) as src:
    # Seleccionar solo las bandas 1, 2 y 3 (por ejemplo)
    bandas_seleccionadas = [4, 2, 3]
    imagen = src.read(bandas_seleccionadas)
    transform = src.transform
    metadata = src.meta.copy()
    metadata.update({
        "count": len(bandas_seleccionadas),
        "height": imagen.shape[1],
        "width": imagen.shape[2],
        "transform": transform
    })
# %%
# Convert the polygon to the same projection as the image
poligono = poligono.to_crs(src.crs)
# %%
# Crop the image with the polygon
geometries = poligono.geometry.values
with rasterio.open(imagen_path) as src:
    imagen_recortada, transform = mask(src, geometries, crop=True, indexes=bandas_seleccionadas)
metadata.update({
    "height": imagen_recortada.shape[1],
    "width": imagen_recortada.shape[2],
    "transform": transform
})
# Save the cropped image
recortada_path = os.path.join(output_folder_sattelite, "santo_domingo_recortado_423.tif")
with rasterio.open(recortada_path, "w", **metadata) as dest:
    dest.write(imagen_recortada)
# %%
############### GRID CREATION ###############
minx, miny, maxx, maxy = poligono.total_bounds
cell_size = 2450.76221905308  # Define the cell size in the coordinate system units of the image

# Create the grid
teselas = []
x_start = minx
while x_start < maxx:
    y_start = miny
    while y_start < maxy:
        teselas.append(box(x_start, y_start, x_start + cell_size, y_start + cell_size))
        y_start += cell_size
    x_start += cell_size
# %%
############### MAKING SATELLITE IMAGE TILES ###############
# Crop and save the tiles
for i, tesela in enumerate(teselas):
    try:
        # Crop the image with the tile
        tesela_gdf = gpd.GeoDataFrame({'geometry': [tesela]}, crs=src.crs)
        with rasterio.open(imagen_recor_path) as src:
            bandas_seleccionadas = [1, 2, 3]
            tesela_recortada, transform_tesela = mask(src, tesela_gdf.geometry, crop=True,indexes=bandas_seleccionadas)
        metadata.update({
            "height": tesela_recortada.shape[1],
            "width": tesela_recortada.shape[2],
            "transform": transform_tesela
        })
        # Save the cropped tile
        output_path = os.path.join(output_folder, f"tesela_{i+992}.tif")
        with rasterio.open(output_path, "w", **metadata) as dest:
            dest.write(tesela_recortada)
        #with rasterio.open(output_path , 'w', driver='GTiff', height=tesela_recortada.shape[1], width=tesela_recortada.shape[2], count=tesela_recortada.shape[0], dtype=tesela_recortada.dtype,compress="LZW") as dst:
        #    dst.write(tesela_recortada)
    except Exception as e:
        print(f"Error cropping tile {i}: {e}")

print("Process completed successfully.")
# %%
############### LOAD MASK IMAGE ###############
mascara = rasterio.open(mask_path)

with rasterio.open(mask_path) as src:
    # Seleccionar solo las bandas 1, 2 y 3 (por ejemplo)
    bandas_seleccionadas = [1]
    mascara = src.read(bandas_seleccionadas)
    transform = src.transform
    metadata = src.meta.copy()
    metadata.update({
        "count": len(bandas_seleccionadas),
        "height": mascara.shape[1],
        "width": mascara.shape[2],
        "transform": transform
    })
# %%
############### MAKING MASK TILES ###############
for i, tesela in enumerate(teselas):
    try:
        # Crop the image with the tile
        tesela_gdf = gpd.GeoDataFrame({'geometry': [tesela]}, crs=src.crs)
        with rasterio.open(mask_path) as src:
            tesela_recortada, transform_tesela = mask(src, tesela_gdf.geometry, crop=True, indexes=[1]) #indexes=[1,2,3]
        metadata.update({
            "height": tesela_recortada.shape[1],
            "width": tesela_recortada.shape[2],
            "transform": transform_tesela
        })
        # Save the cropped tile
        output_path = os.path.join(output_folder_mask, f"tile_mask__{i+992}.tif")
        with rasterio.open(output_path, "w", **metadata) as dest:
            dest.write(tesela_recortada)
    except Exception as e:
        print(f"Error cropping tile {i}: {e}")

print("Process completed successfully.")
# %%
############### DELETING IMAGES THAT DON'T GIVE USEFUL INFORMATION ###############

train_img_dir = "binary_data/img_subset/"
train_mask_dir = "binary_data/masks_subset/"

img_list = os.listdir(train_img_dir)
msk_list = os.listdir(train_mask_dir)
# %%
#Now, let us copy images and masks with real information to a new folder.
# real information = if mask has decent amount of labels other than 0. 
useless=0  #Useless image counter
for img in range(len(msk_list)):   #Using t1_list as all lists are of same size
    img_name=img_list[img]
    mask_name = msk_list[img]
    print("Now preparing image and masks number: ", img)
      
    with rasterio.open(train_img_dir + img_list[img]) as src:
        temp_image = src.read()
    
    with rasterio.open(train_mask_dir + msk_list[img]) as src:
        temp_mask = src.read()
    
    ##temp_mask=temp_mask.astype(np.uint8)
    
    val, counts = np.unique(temp_mask, return_counts=True)
    
    if (1 - (counts[0]/counts.sum())) > 0.03:  #At least 5% useful area with labels that are not 0
        print("Save Me")
        with rasterio.open('binary_data/useful_info/16_bits/isidro_ayora/images/' + img_name, 'w', driver='GTiff', height=temp_image.shape[1], width=temp_image.shape[2], count=temp_image.shape[0], dtype=temp_image.dtype) as dst:
            dst.write(temp_image)

        with rasterio.open('binary_data/useful_info/16_bits/isidro_ayora/masks/' + mask_name, 'w', driver='GTiff', height=temp_mask.shape[1], width=temp_mask.shape[2], count=temp_mask.shape[0], dtype=temp_mask.dtype) as dst:
            dst.write(temp_mask)
        
    else:
        print("I am useless")   
        useless +=1 

print("Total useful images are: ", len(msk_list)-useless)  
print("Total useless images are: ", useless) 
# %%





'''

# Visualize the composite image
def show_image(image, bands=[0, 1, 2]):
    """
    Display a composite image using matplotlib.
    :param image: NumPy array of the image data.
    :param bands: List of bands to display (default: [0, 1, 2] for RGB).
    """
    if image.shape[0] < max(bands) + 1:
        raise ValueError("Selected bands are not available in the image.")
    # Normalize the image to 0-1 range for visualization
    image_normalized = np.clip(image[bands].transpose(1, 2, 0), 0, 255) / 255
    plt.figure(figsize=(10, 10))
    plt.imshow(image_normalized)
    plt.title("Composite Image")
    plt.axis("off")
    plt.show()
# %%
# Show the original composite image
show_image(imagen)
# %%
show_image(imagen_recortada)
# %%
'''
# %%
with rasterio.open(imagen_recor_path) as src:
    print(src.indexes)
    print(src.dtypes)  # prints a list of available band indexes
# %%

