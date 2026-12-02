"""Step 1 - Cut a satellite mosaic and its training mask into tiles.

Originally ``resize_2.py``. Run it cell by cell (``# %%`` cells in VS Code or
Jupyter) after editing the CONFIGURATION cell.

1. Clip the mosaic to the area of interest (canton or parish polygon),
   keeping the selected bands.
2. Build a regular grid of square cells over the polygon's bounding box.
3. Cut the image with every cell.
4. Cut the rasterised photo-interpretation mask with the same cells.
5. Keep only tiles with enough labelled pixels. Tiles that are mostly
   "unlabeled" (e.g. outside the canton boundary) distort the training.

The mask must share the image's CRS and pixel grid. It was rasterised from
the photo-interpreted polygons with the same pixel size as the imagery.
"""

# %%
import os

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask
from shapely.geometry import box

# %%
############### CONFIGURATION ###############
# Inputs: put your files in data/raw/
AOI_PATH = "data/raw/aoi.shp"            # area of interest: canton / parish polygon
MOSAIC_PATH = "data/raw/mosaic.tif"      # full satellite mosaic
MOSAIC_BANDS = [4, 2, 3]                 # band combination to keep (here NIR-green-blue)
MASK_PATH = "data/raw/mask.tif"          # training mask rasterised from the photo-interpretation
MASK_BANDS = [1]                         # [1] for binary 0/1 masks, [1, 2, 3] for RGB multiclass masks

# Output of step 1: the mosaic clipped to the area of interest
CLIPPED_PATH = "data/clipped/mosaic_clipped_b423.tif"

# Image that is cut into tiles. The training expects 8-bit values, so in the project
# the clipped mosaic was exported to 8 bits in ArcGIS and that copy was tiled.
# If your mosaic is already 8-bit, use TILING_IMAGE_PATH = CLIPPED_PATH.
TILING_IMAGE_PATH = "data/clipped/mosaic_clipped_b423_8bits.tif"
TILING_IMAGE_BANDS = [1, 2, 3]

# Grid cell size in map units (metres): 2450.76 m = 512 px at the ~4.79 m pixel of the free
# Planet imagery. The multiclass experiments used 768 px and 512 px tiles.
CELL_SIZE = 2450.76221905308
TILE_ID_OFFSET = 0        # number of the first tile; change it to add tiles of another area to the same folders

# Outputs of steps 3-5
TILES_IMG_DIR = "data/tiles/all/images/"       # all image tiles
TILES_MASK_DIR = "data/tiles/all/masks/"       # all mask tiles
USEFUL_IMG_DIR = "data/tiles/useful/images/"   # kept image tiles (input of 03_train.py)
USEFUL_MASK_DIR = "data/tiles/useful/masks/"   # kept mask tiles (input of 03_train.py)
MIN_LABELED_FRACTION = 0.03   # keep tiles with more than 3% labelled (non-zero) pixels

# %%
############### CHECK THE BANDS OF THE IMAGE TO TILE ###############
with rasterio.open(TILING_IMAGE_PATH) as src:
    print("Band indexes:", src.indexes)
    print("Data types:  ", src.dtypes)

# %%
############### 1. CLIP THE MOSAIC TO THE AREA OF INTEREST ###############
poligono = gpd.read_file(AOI_PATH)

with rasterio.open(MOSAIC_PATH) as src:
    image_crs = src.crs
    metadata = src.meta.copy()
    poligono = poligono.to_crs(src.crs)  # polygon in the same projection as the image
    imagen_recortada, transform = mask(src, poligono.geometry.values, crop=True, indexes=MOSAIC_BANDS)

metadata.update({
    "count": len(MOSAIC_BANDS),
    "height": imagen_recortada.shape[1],
    "width": imagen_recortada.shape[2],
    "transform": transform,
})
os.makedirs(os.path.dirname(CLIPPED_PATH), exist_ok=True)
with rasterio.open(CLIPPED_PATH, "w", **metadata) as dest:
    dest.write(imagen_recortada)

# %%
############### 2. GRID CREATION ###############
minx, miny, maxx, maxy = poligono.total_bounds

teselas = []
x_start = minx
while x_start < maxx:
    y_start = miny
    while y_start < maxy:
        teselas.append(box(x_start, y_start, x_start + CELL_SIZE, y_start + CELL_SIZE))
        y_start += CELL_SIZE
    x_start += CELL_SIZE
print(f"{len(teselas)} grid cells")

# %%
############### 3. SATELLITE IMAGE TILES ###############
os.makedirs(TILES_IMG_DIR, exist_ok=True)
for i, tesela in enumerate(teselas):
    try:
        tesela_gdf = gpd.GeoDataFrame({'geometry': [tesela]}, crs=image_crs)
        with rasterio.open(TILING_IMAGE_PATH) as src:
            tesela_recortada, transform_tesela = mask(src, tesela_gdf.geometry, crop=True,
                                                      indexes=TILING_IMAGE_BANDS)
        metadata.update({
            "height": tesela_recortada.shape[1],
            "width": tesela_recortada.shape[2],
            "transform": transform_tesela,
        })
        output_path = os.path.join(TILES_IMG_DIR, f"tesela_{i + TILE_ID_OFFSET}.tif")
        with rasterio.open(output_path, "w", **metadata) as dest:
            dest.write(tesela_recortada)
    except Exception as e:  # e.g. a cell that does not overlap the image
        print(f"Error cropping tile {i}: {e}")

print("Process completed successfully.")

# %%
############### 4. MASK TILES ###############
with rasterio.open(MASK_PATH) as src:
    mask_metadata = src.meta.copy()
mask_metadata.update({"count": len(MASK_BANDS)})

os.makedirs(TILES_MASK_DIR, exist_ok=True)
for i, tesela in enumerate(teselas):
    try:
        tesela_gdf = gpd.GeoDataFrame({'geometry': [tesela]}, crs=image_crs)
        with rasterio.open(MASK_PATH) as src:
            tesela_recortada, transform_tesela = mask(src, tesela_gdf.geometry, crop=True, indexes=MASK_BANDS)
        mask_metadata.update({
            "height": tesela_recortada.shape[1],
            "width": tesela_recortada.shape[2],
            "transform": transform_tesela,
        })
        output_path = os.path.join(TILES_MASK_DIR, f"tile_mask__{i + TILE_ID_OFFSET}.tif")
        with rasterio.open(output_path, "w", **mask_metadata) as dest:
            dest.write(tesela_recortada)
    except Exception as e:
        print(f"Error cropping tile {i}: {e}")

print("Process completed successfully.")

# %%
############### 5. KEEP ONLY TILES WITH USEFUL INFORMATION ###############
# Images and masks are paired by their position in the sorted file lists, so
# both folders must contain the same tile numbers.
img_list = sorted(os.listdir(TILES_IMG_DIR))
msk_list = sorted(os.listdir(TILES_MASK_DIR))
os.makedirs(USEFUL_IMG_DIR, exist_ok=True)
os.makedirs(USEFUL_MASK_DIR, exist_ok=True)

useless = 0  # counter of discarded tiles
for img in range(len(msk_list)):
    img_name = img_list[img]
    mask_name = msk_list[img]
    print("Now preparing image and masks number: ", img)

    with rasterio.open(os.path.join(TILES_IMG_DIR, img_name)) as src:
        temp_image = src.read()
    with rasterio.open(os.path.join(TILES_MASK_DIR, mask_name)) as src:
        temp_mask = src.read()

    # Fraction of labelled values = 1 - share of the first (smallest) value, which is 0 = unlabeled.
    # NOTE: if a mask tile has no 0 values, counts[0] is the count of another class.
    val, counts = np.unique(temp_mask, return_counts=True)

    if (1 - (counts[0] / counts.sum())) > MIN_LABELED_FRACTION:
        print("Save Me")
        with rasterio.open(os.path.join(USEFUL_IMG_DIR, img_name), 'w', driver='GTiff',
                           height=temp_image.shape[1], width=temp_image.shape[2],
                           count=temp_image.shape[0], dtype=temp_image.dtype) as dst:
            dst.write(temp_image)
        with rasterio.open(os.path.join(USEFUL_MASK_DIR, mask_name), 'w', driver='GTiff',
                           height=temp_mask.shape[1], width=temp_mask.shape[2],
                           count=temp_mask.shape[0], dtype=temp_mask.dtype) as dst:
            dst.write(temp_mask)
    else:
        print("I am useless")
        useless += 1

print("Total useful images are: ", len(msk_list) - useless)
print("Total useless images are: ", useless)
