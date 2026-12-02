# Semi-automatic land-cover segmentation with U-Net (Ecuador, 1:25,000)

Exploratory deep-learning work from 2024 to test whether land cover could be classified semi-automatically from satellite imagery. The work was done for the update of the *Agricultural and Forest Land Cover and Land Use Map of continental Ecuador at 1:25,000*. A U-Net written in PyTorch is trained on Planet imagery and professional photo-interpretation, and it predicts georeferenced land-cover rasters for whole cantons.              

> **Resumen (ES):** Ejercicios de clasificación semiautomática de coberturas con una red U-Net en PyTorch, realizados en 2024 para la Actualización del Mapa de Cobertura y Uso de la Tierra Agropecuaria y Forestal del Ecuador Continental a escala 1:25.000. Incluye el teselado de mosaicos y máscaras de fotointerpretación, el entrenamiento con entropía cruzada ponderada, *focal loss* y entropía cruzada binaria, la inferencia con y sin suavizado, y la exportación a GeoTIFF.

## Context

The national map is produced by photo-interpreters digitising covers on high-resolution imagery, which is slow work. I was in charge of running exercises to evaluate whether a neural network could pre-classify the imagery and speed up that work. Earlier attempts with ArcGIS Pro's built-in detectors (SSD, RetinaNet, YOLOv3) had given poor results. Writing the model in Python made it possible to adapt every step: tiling, labels, loss function and inference.

Over five months the exercises went from a single 29 km² test area to whole cantons in two regions of the country. They covered multiclass legends of 20 to 90 classes, a generalised legend of about 10 classes, and a binary presence/absence model for yellow hard maize. The full chronology is in [docs/experiment_log.md](docs/experiment_log.md).

## Pipeline

```mermaid
flowchart LR
    A["Planet mosaic<br/>(8-bit, 3 bands)"] --> C
    B["Photo-interpreted polygons<br/>rasterised with RGB symbology"] --> C
    C["01_create_tiles.py<br/>clip to canton, grid tiles,<br/>drop mostly unlabeled tiles"] --> D["02_class_distribution.py<br/>pixels per class"]
    C --> E["03_train.py<br/>256x256 patches -> U-Net<br/>CE / focal / BCE loss"]
    E --> F["04_predict.py<br/>patch by patch"]
    E --> G["05_predict_smooth.py<br/>smooth blending"]
    F --> H["GeoTIFF of classes<br/>+ RGB GeoTIFF"]
    G --> H
    H --> I["ArcGIS post-processing<br/>median filter, polygons,<br/>0.5 ha minimum unit"]
```

1. **Tiling**: the mosaic and the rasterised photo-interpretation are clipped to the canton and cut into tiles of 512–768 px. Tiles that are mostly unlabeled, such as those on the canton boundary, are discarded.
2. **Labels**: each mask colour is mapped to a class id through a legend CSV ([legends/](legends/)). Classes are very unbalanced, so pixel-frequency class weights are computed.
3. **Training**: a 6-level U-Net (32 to 1,024 filters, about 31 M parameters) is trained on 256×256 patches with Adam and one of three losses: weighted cross-entropy, focal loss, or binary cross-entropy for presence/absence. Progress is followed in TensorBoard and the best model is saved by validation loss.
4. **Inference**: the trained model classifies a full mosaic, either patch by patch or with smooth blending of overlapping, rotated windows, which removes the seams of the patch grid. The result is written as a GeoTIFF with the mosaic's georeferencing.
5. **Post-processing** (in ArcGIS): median aggregation, conversion to polygons, removal of polygons below the 0.5 ha minimum mapping unit, and class names from the grid code ([tools/arcgis/](tools/arcgis/)).

## Results

| Exercise | Data | Classes | Mean IoU (as reported) |
|---|---|---|---|
| First test | Bellavista, single tile, 2.38 m | 20 | 0.93 (one tile) |
| Whole parish | Bellavista parish, 2.38 m | 33 | 0.06 |
| Whole canton | Colta, 2.37 m and 4.7 m | 66 | 0.014 – 0.027 |
| Generalised legend | Colta + Riobamba | ~10 | 0.15 – 0.21 on validation tiles, 0.30 – 0.35 over the canton |
| Binary: yellow hard maize | 5 coastal cantons, 4.77 m | 2 | 0.41 |

Values are as reported in the 2024 progress reports. While organising the code I found two issues in the training script's validation-tile IoU. The predictions are compared with a transposed copy of the reference, and classes absent from the evaluated area count as 0 in the mean (see the `NOTE` comments in [03_train.py](03_train.py) and [landcover/metrics.py](landcover/metrics.py)). The tile-level figures are therefore probably underestimates.

## Lessons learned

- **Legend granularity mattered most.** The 66 detailed MAG classes, many of them spectrally alike, were not separable at this resolution. Grouping them into about 10 general covers raised the IoU from about 2% to 35%. Extensive covers (páramo, forest, pasture) were learned well; small crop plots were not.
- **Training data must match the imagery in time.** Crops change within months, and masks and field samples were sometimes six months apart from the image dates.
- **Boundary tiles hurt training.** Tiles on the canton limit are mostly unlabeled. Filtering them out was necessary.
- **Memory was the main engineering constraint.** Images and masks were kept as uint8, and one-hot labels were built with scikit-learn's `OneHotEncoder` (uint8) instead of PyTorch's int64 `one_hot`, which cut memory by 88% (82 GB to 9.8 GB for Colta). A 4 GB GPU still limited inference tiles to 1,024 px.
- **Inference needs more than stitching patches.** Patch-by-patch prediction leaves a visible grid. Smooth blending and post-processing generalisation fixed it.
- **Hard classes and small datasets.** Focal loss helped with spectrally similar classes (forest, plantation, shrubland). The binary maize model, with only 438 useful tiles, overfitted and did not generalise to a new canton.

## Repository structure

```
├── 01_create_tiles.py          # clip mosaic + mask to the AOI and cut them into tiles
├── 02_class_distribution.py    # pixel count per class (class imbalance)
├── 03_train.py                 # patches, labels, weights, training, validation
├── 04_predict.py               # classify a mosaic patch by patch -> GeoTIFF
├── 05_predict_smooth.py        # classify a mosaic with smooth blending -> GeoTIFF
├── landcover/                  # helper modules used by the scripts
│   ├── data.py                 #   read tiles, crop, cut into patches
│   ├── labels.py               #   legend CSV, RGB mask <-> class ids
│   ├── model.py                #   U-Net
│   ├── losses.py               #   class weights, focal loss
│   ├── metrics.py              #   IoU
│   ├── training.py             #   training / validation loops, TensorBoard, checkpoints
│   └── smooth_tiled_predictions.py   # smooth blending (third party, MIT)
├── legends/                    # class colours of every experiment (CSV)
├── tools/arcgis/               # ArcGIS Pro Field Calculator snippets
├── docs/experiment_log.md      # chronology of the experiments and results
├── archive/                    # the original 2024 scripts, unchanged
├── data/                       # your data goes here (empty in the repository, see "Data")
├── saved_models/               # trained models (.pt), written by 03_train.py
├── logs/                       # TensorBoard logs, written by 03_train.py
├── results/                    # prediction GeoTIFFs, written by 04 and 05
└── requirements.txt
```

## Requirements

- **Python** 3.9 or newer.
- **GPU**: an NVIDIA GPU with CUDA is strongly recommended. The experiments ran on an NVIDIA Quadro P1000 (4 GB). CPU-only training works but is slow (from minutes to many hours per run, see the experiment log).
- **Packages**: see [requirements.txt](requirements.txt). The main ones are PyTorch, rasterio, geopandas, scikit-learn, patchify and TensorBoard.

Installation:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)

# 1. PyTorch with CUDA: copy the command for your OS and CUDA version from
#    https://pytorch.org/get-started/locally/
#    Older GPUs (e.g. the Pascal-generation Quadro P1000) need a PyTorch build
#    that still supports their compute capability.
pip install torch --index-url https://download.pytorch.org/whl/<your-cuda-version>

# 2. The rest
pip install -r requirements.txt
```

rasterio and geopandas depend on GDAL. Recent pip wheels bundle it; if installation fails, install them from conda-forge instead (`conda install -c conda-forge rasterio geopandas`).

## How to run

The scripts are written as `# %%` cells, to be run step by step in VS Code (Python and Jupyter extensions) or a similar editor, so that every intermediate result can be inspected and plotted.

1. Open the repository folder (or `cd` into it in a terminal). All paths in the scripts are relative to the repository root, and `landcover` is imported from there.
2. Put your input files in `data/raw/` (see "Data" below).
3. Check the **CONFIGURATION** cell at the top of each script: file names, bands, patch size, legend, hyperparameters. By default every script reads from and writes to the folders of this repository.
4. Run the cells in order: `01` → (`02`) → `03` → `04` or `05`.
5. Follow training with `tensorboard --logdir logs`.

The input mosaics must be 8-bit (they were exported from ArcGIS as `*_8bits.tif`). Masks are either RGB rasters coloured with a legend in `legends/` (multiclass) or single-band 0/1 rasters (binary).

When the 4 GB GPU ran out of memory, PyTorch's CUDA caching allocator was disabled for the session with `set PYTORCH_NO_CUDA_MEMORY_CACHING=1` (Windows). This uses memory more tightly but runs slower.

## Data

Not included. The Planet imagery is licensed, and the photo-interpretation masks belong to the national mapping project. The repository contains the folders, empty, where the scripts look for data and write results. Files you put in them are ignored by git and never uploaded.

```
data/
├── raw/                  <- you add: mosaic.tif, aoi.shp (+ .shx/.dbf/.prj), mask.tif, mosaic_8bits.tif
├── clipped/              <- 01: mosaic clipped to the area of interest (+ its 8-bit copy)
└── tiles/
    ├── all/images/       <- 01: every image tile
    ├── all/masks/        <- 01: every mask tile
    ├── useful/images/    <- 01: tiles with enough labelled pixels -> read by 02 and 03
    └── useful/masks/
saved_models/             <- 03: best model of each run (.pt) -> read by 04 and 05
logs/                     <- 03: TensorBoard logs
results/                  <- 04 / 05: prediction GeoTIFFs (class ids and RGB)
```

The file names in the configuration cells (`mosaic.tif`, `aoi.shp`, `mask.tif`, `model.pt`…) are placeholders. Rename your files to match, or change the names in the configuration cell. To keep the data somewhere else, use a full path there instead (e.g. `D:/my_data/mosaic.tif`).

## Credits

- U-Net: Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Focal loss: Lin, T.-Y. et al. (2017). *Focal Loss for Dense Object Detection*. ICCV. The implementation is based on [clcarwin/focal_loss_pytorch](https://github.com/clcarwin/focal_loss_pytorch).
- Smooth blending: [Vooban/Smoothly-Blend-Image-Patches](https://github.com/Vooban/Smoothly-Blend-Image-Patches) (MIT licence), with fixes by Sreenivas Bhattiprolu (DigitalSreeni). The tiling and prediction workflow follows DigitalSreeni's tutorials 228/229, kept in `archive/` for reference.
- Chollet, F. (2017). *Deep Learning with Python*. Manning.

## Author

Frank Muñoz. Machine-learning exercises for semi-automatic land-cover identification, 2024.
