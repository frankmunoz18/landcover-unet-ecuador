# %%
#import cv2
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
# %%

mask_dir = "images/binary_masks/mascaras"
##mask_dir = "data/masks_subset"  # Enter Directory of all masks
data_path = os.path.join(mask_dir,'*f')

files = glob.glob(data_path)
data = []
# %%
'''
zeros_count = 0
cultivo_count = 0
vegetacion_herbacea_count = 0
infraestructura_count = 0
bosque_count = 0
pasto_count = 0
plantacion_forestal_count = 0
matorral_count = 0
cuerpo_agua_count = 0
paramo_count = 0
suelo_aereal_count = 0
'''
zeros_count = 0
maiz_amarillo_count =0

# %%
for f1 in files:
    ##print(f1)
    #img = rasterio.open(f1).read()
    img = rasterio.open(f1).read(1)
    maiz_amarillo_count += np.count_nonzero(img == 1)
    '''
    img = img[:3,:,:]
    img = img.transpose((1, 2, 0))
    img = img.astype(np.uint8)
    zeros_count += np.count_nonzero((img == [0, 0, 0]).all(axis=2))
    cultivo_count += np.count_nonzero((img == [189,190,190]).all(axis=2))
    vegetacion_herbacea_count += np.count_nonzero((img == [38,155,0]).all(axis=2))
    infraestructura_count += np.count_nonzero((img == [250,183,33]).all(axis=2))
    bosque_count += np.count_nonzero((img == [242,254,42]).all(axis=2))
    pasto_count += np.count_nonzero((img == [0,252,34]).all(axis=2))
    plantacion_forestal_count += np.count_nonzero((img == [8,252,253]).all(axis=2))
    matorral_count += np.count_nonzero((img == [51,179,253]).all(axis=2))
    cuerpo_agua_count += np.count_nonzero((img == [88,19,252]).all(axis=2))
    paramo_count += np.count_nonzero((img == [255,39,252]).all(axis=2))
    suelo_aereal_count += np.count_nonzero((img == [255,43,24]).all(axis=2))    
    '''   

# %%

##GRAFICO FRECUENCIA DE PIXELES
df1 = pd.DataFrame({'Cobertura':['Maiz Amarillo'], 'Num Pixeles':[maiz_amarillo_count]})
'''
df1 = pd.DataFrame({'Cobertura':['Ceros','Bosque','Cultivo','Infraestructura','Matorral','Paramo','Pasto','P. Forestal','Veg. Herbacea','Suelo Aereal'],
                   'Num Pixeles':[zeros_count,bosque_count,cultivo_count,infraestructura_count,matorral_count,paramo_count,pasto_count,plantacion_forestal_count,vegetacion_herbacea_count,suelo_aereal_count]})
'''
# %%
ax1 = df1.plot.bar(x='Cobertura', y='Num Pixeles',  width=1)
plt.show()
