"""Helper modules for the U-Net land-cover segmentation experiments.

- data.py                      read image/mask tiles and cut them into patches
- labels.py                    legends: RGB mask colours <-> integer class ids
- model.py                     U-Net architecture (multiclass and binary)
- losses.py                    class weights and focal loss
- metrics.py                   Intersection over Union (IoU)
- training.py                  one-epoch training functions and the full training loop
- smooth_tiled_predictions.py  smooth blending of overlapping patch predictions (third party, MIT)
"""
