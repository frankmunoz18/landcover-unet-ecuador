# %%
import numpy as np
# %%
# ##CREACIÓN DE ETIQUETAS

pimiento_color= np.array([205, 135, 116])
cacao_platano_color = np.array([61, 218, 208])
arroz_color = np.array([176, 229, 108])
maiz_amarillo_duro_color = np.array([31, 178, 219])
melina_color = np.array([232, 30, 168])
cacao_color = np.array([213, 191, 79])
cafe_color = np.array([196, 207, 123])
limon_color = np.array([235, 127, 233])
platano_color = np.array([65, 47, 200])
pasto_cultivado_color = np.array([122, 216, 125])
cacao_cafe_color = np.array([216, 131, 34])
miscelaneo_de_frutales_color = np.array([223, 99, 109])
miscelaneo_indiferenciado_color = np.array([136, 77, 220])
bosque_humedo_muy_alterado_color = np.array([62, 89, 208])
bosque_seco_muy_alterado_color = np.array([66, 131, 201])
bosque_seco_poco_alterado_color = np.array([94, 227, 45])
teca_color = np.array([85, 205, 125])
guadua_color = np.array([103, 214, 173])
pasto_cultivado_con_presencia_de_arboles_color = np.array([180, 57, 229])
centro_poblado_color = np.array([232, 141, 176])



##Se reemplazan los valores RGB a valores enteros para ser usados como etiquetas
##Se evalua dentro de cada tesela pixeles que tengan esos pixeles con valores RGB y el valor del pixel
## se reemplazan por un entero

def rgb_to_2D_label(label):
    """
    Suply our label masks as input in RGB format. 
    Replace pixels with specific RGB values ...
    """
    label_seg = np.zeros(label.shape,dtype=np.uint8)
    label_seg [np.all(label == pimiento_color,axis=-1)] = 0
    label_seg [np.all(label == cacao_platano_color,axis=-1)] = 1
    label_seg[np.all(label == arroz_color, axis=-1)] = 2
    label_seg[np.all(label == maiz_amarillo_duro_color, axis=-1)] = 3
    label_seg[np.all(label == melina_color, axis=-1)] = 4
    label_seg[np.all(label == cacao_color, axis=-1)] = 5
    label_seg[np.all(label == cafe_color, axis=-1)] = 6
    label_seg[np.all(label == limon_color, axis=-1)] = 7
    label_seg[np.all(label == platano_color, axis=-1)] = 8
    label_seg[np.all(label == pasto_cultivado_color, axis=-1)] = 9
    label_seg[np.all(label == cacao_cafe_color, axis=-1)] = 10
    label_seg[np.all(label == miscelaneo_de_frutales_color, axis=-1)] = 11
    label_seg[np.all(label == miscelaneo_indiferenciado_color, axis=-1)] = 12
    label_seg[np.all(label == bosque_humedo_muy_alterado_color, axis=-1)] = 13
    label_seg[np.all(label == bosque_seco_muy_alterado_color, axis=-1)] = 14
    label_seg[np.all(label == bosque_seco_poco_alterado_color, axis=-1)] = 15
    label_seg[np.all(label == teca_color, axis=-1)] = 16
    label_seg[np.all(label == guadua_color, axis=-1)] = 17
    label_seg[np.all(label == pasto_cultivado_con_presencia_de_arboles_color, axis=-1)] = 18
    label_seg[np.all(label == centro_poblado_color, axis=-1)] = 19
    
    
    label_seg = label_seg[:,:,0]  #Just take the first channel, no need for all 3 channels
    
    return label_seg

# %%

def unique_labels(mask_dataset):
    '''
    This function creates unique labels for the classes
    '''
    labels = []
    for i in range(mask_dataset.shape[0]):
        label = rgb_to_2D_label(mask_dataset[i])
        labels.append(label)

    labels = np.array(labels)   
    labels = np.expand_dims(labels, axis=3)
    print("Unique labels in label dataset are: ", np.unique(labels))
    

    return labels
