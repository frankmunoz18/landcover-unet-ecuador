# %%
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
 # %%

def calculate_weights(labels):
    '''
    This function calculate balanced weights in order to pixel appearence frecuancy for
    every class
    '''


    
    labels_flat = np.ravel(labels, order='C')
    classes = np.unique(labels_flat)
    # Compute balanced class weights


    balanced_weights = compute_class_weight(class_weight='balanced', classes=classes, y=labels_flat)
    # Compute class weights directly proportional to frequency
    #frequency_weights = 1 / balanced_weights


    return balanced_weights
# %%

# from sklearn.utils.class_weight import compute_class_weight

# weights = compute_class_weight('balanced', np.unique(np.ravel(labels,order='C')), 
#                               np.ravel(labels,order='C'))
# print(weights)

'''
# %%
def calculate_weights(labels):
    class_freq = np.bincount(labels.flatten())
    weights = class_freq / class_freq.sum()
    return torch.tensor(weights)
# %%
'''