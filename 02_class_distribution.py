"""Step 2 - Count the pixels of each class in the training masks.

Originally ``distribution.py`` (plus ``distribution.txt``, the zone 1
version). The classes are very unbalanced, which is why the loss functions use
class weights (see ``landcover/losses.py``).

- RGB multiclass masks: set LEGEND_CSV and each legend colour is counted.
- Binary 0/1 masks: set LEGEND_CSV = None and the pixels equal to 1 are counted.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from landcover.data import list_tifs
from landcover.labels import load_legend

# %%
############### CONFIGURATION ###############
MASK_DIR = "data/tiles/useful/masks/"   # mask rasters to count (here: the training tiles from 01_create_tiles.py)
LEGEND_CSV = None                       # e.g. "legends/generalized_v2.csv" for RGB masks
BINARY_CLASS_NAME = "Class 1"           # name shown for value 1 in binary masks (e.g. "Maiz Amarillo")

# %%
############### PIXEL COUNT PER CLASS ###############
files = list_tifs(MASK_DIR)

if LEGEND_CSV:
    legend = load_legend(LEGEND_CSV)
    counts = {name: 0 for _id, name, _rgb in legend}
    for f1 in files:
        with rasterio.open(f1) as src:
            img = src.read()[:3, :, :]
        img = img.transpose((1, 2, 0)).astype(np.uint8)
        for _id, name, rgb in legend:
            counts[name] += np.count_nonzero((img == rgb).all(axis=2))
else:
    counts = {BINARY_CLASS_NAME: 0}
    for f1 in files:
        with rasterio.open(f1) as src:
            img = src.read(1)
        counts[BINARY_CLASS_NAME] += np.count_nonzero(img == 1)

df1 = pd.DataFrame({'Cobertura': list(counts), 'Num Pixeles': list(counts.values())})
print(df1.to_string(index=False))

# %%
############### PIXEL FREQUENCY CHART ###############
ax1 = df1.plot.bar(x='Cobertura', y='Num Pixeles', width=1)
plt.show()
