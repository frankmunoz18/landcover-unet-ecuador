# Archive: original 2024 scripts

`algoritmos_definitivos/` is the working folder exactly as it was at the end of the project (October 2024). Nothing in it was modified. It is kept for reference; the organised code is in the repository root and in `landcover/`.

## Where each file went

| Original file | Now | Notes |
|---|---|---|
| `resize_2.py` | `01_create_tiles.py` | Paths and parameters moved to a configuration cell |
| `distribution.py`, `distribution.txt` | `02_class_distribution.py` | Classes now come from a legend CSV |
| `main.py` | `03_train.py` | The three near-identical training loops (CE, focal, BCE) are now `landcover.training.fit` |
| `predict.py` | `04_predict.py` | The hard-coded per-canton affine transforms are replaced by the input mosaic's own transform; the multiclass and binary inference cells (same result) were merged |
| `predict_smooth.py` | `05_predict_smooth.py` | Unfinished draft, completed following `229_…smooth_blending.py` |
| `resize.py` | `landcover/data.py` | `resize_image` → `load_multiclass_patches`, `resize_binary_image` → `load_binary_patches` |
| `model1.py`, `binary_model.py` | `landcover/model.py` | Same layers and layer names, so old checkpoints still load (`load_saved_model`) |
| `focalloss.py`, `weights.py` | `landcover/losses.py` | |
| `accuracy.py` | `landcover/metrics.py` | |
| `train_one_epoch.py`, `fl_train_one_epoch.py` | `landcover/training.py` | |
| `smooth_tiled_predictions.py` | `landcover/smooth_tiled_predictions.py` | Unchanged (third party, MIT) |
| `labeling.py`, `prueba_etiquetas.txt`, `prueba_etiquetas_colta.txt`, `label_to_RGB.txt` | `legends/*.csv` + `landcover/labels.py` | One CSV per experiment instead of copied `rgb_to_2D_label` / `label_to_rgb` functions |
| `codigo_preclasificacion.txt` | `tools/arcgis/generalize_classes.py` | Same rules, same order |
| `Código Clasificación.txt` | `tools/arcgis/gridcode_to_class.py` | |
| `iniciar_tensorboard.txt`, `vaciar_cache.txt` | README ("How to run") | |
| `train_loop.py`, `train_loop_1.py`, `test_loop.py`, `test_loop_1.py` | not carried over | Early loops, replaced by the per-epoch training/validation loop with TensorBoard |
| `modelo.py` | not carried over | Early U-Net draft without skip connections; not used |

## Third-party reference material (not part of the pipeline)

| File | Source |
|---|---|
| `228_training_aerial_imagery.py`, `229_prediction_aerial_imagery_using_smooth_blending.py` | DigitalSreeni (Sreenivas Bhattiprolu) tutorials on aerial-image segmentation with Keras. Used as a starting point. They need TensorFlow, Keras, `segmentation_models` and OpenCV, which are not in `requirements.txt`. |
| `README.md`, `colab_wrapper.ipynb` | From the TU Delft project *land_cover_classification_unet* (S. Baratam and G. Apostolides, DeepGlobe dataset). They describe that project's code, not this one. |

Consider leaving these third-party files out of the public repository, or keep them with their attribution. `228_training_aerial_imagery.py` also contains a local OneDrive path.
