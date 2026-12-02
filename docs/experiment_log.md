# Experiment log (May – October 2024)

A summary of the progress reports written during the project (*bitácoras de avance*, in Spanish). "Accuracy" is the **mean IoU** as it was reported at the time; the reports call it *precisión*. The report for August 2024 (V4) is not part of this repository.

**Hardware used**

| Name in reports | Machine |
|---|---|
| Machine 1 | Laptop, AMD Ryzen 5 3500U, 8 GB RAM, CPU only |
| Machine 2 | Desktop, AMD Ryzen 5 5600G, 16 GB RAM, CPU only |
| Machine 3 | Workstation with an NVIDIA Quadro P1000 GPU (4 GB) |

---

## 0. Starting point (28/05/2024)

- Earlier tests by another engineer used ArcGIS Pro deep-learning tools (SSD, RetinaNet, YOLOv3) and reached learning rates below 10%. Their conclusion was that more field samples were needed.
- A known difficulty: short-cycle crops change within months. The imagery came from two periods (May–June and October–November), while field control points could be up to six months apart from the image dates.
- Decision: build a custom **U-Net in PyTorch**. The first target was permanent and semi-permanent crops, whose large and stable polygons are easier to learn. The test area was an 8.09 km² strip in Bellavista parish (canton 24 de Mayo, Manabí, zone 1).
- Inputs: Planet imagery for both periods, a drone mosaic, professional photo-interpretation and field control points.

## 1. Data preparation and first training (07/06 – 17/06/2024)

- Area: 29.69 km² crop in Bellavista, 20 classes (`legends/bellavista_initial.csv`), Planet imagery with bands 8-7-6 at 2.38 m.
- The photo-interpretation was rasterised keeping its RGB symbology, at the imagery's pixel size.
- Scene and mask were cut into 80 tiles of 256×256 px, with 20% (16 tiles) for validation.
- Classes are strongly unbalanced (cultivated pasture dominates), so class weights based on pixel frequency were used with weighted categorical cross-entropy and the Adam optimizer.
- Timings: 1 epoch, batch 16, Machine 1: 4 min. 5 epochs, Machine 1: 22.4 min. 20 epochs, Machine 2: 7.9 min. The extra RAM cut processing time by more than 90%.
- Result: **IoU = 0.93 on a single test tile** (yellow maize, cultivated pasture and coffee).

## 2. Whole parish (26/06/2024)

- The technical team asked for training at the digitisation scale of the contract (1:5,000–1:8,000). That led to tiles of 768×768 px (about 3.33 km²) cut automatically from the mosaic, each split into 256×256 patches.
- **Boundary problem:** tiles on the parish limit are mostly unlabeled (RGB 0,0,0). Tiles above a threshold of unlabeled pixels were discarded.
- 33 classes, 309 training and 60 validation patches. 20 epochs, batch 30, learning rate 0.001, Machine 2: 37.7 min.
- Result: **IoU = 0.06**. The model learned the parish boundary well but not the covers inside it.

## 3. Zone 2, Colta canton, 66 classes (10/09/2024)

- Data: MAG 2016 photo-interpretation of Colta (128,249 ha), updated by the team. Two mosaics: free Planet imagery (4 bands, 4.7 m, true colour) and period 1 imagery (bands 8-7-6, 2.37 m).
- Tiles of 512 px; tiles with more than 95% unlabeled pixels were discarded. Free imagery: 162 useful tiles of 224. Period 1: 299 of 896.
- **Memory optimisation:** images and masks kept as uint8. One-hot labels built with scikit-learn's `OneHotEncoder` (uint8) instead of `torch.nn.functional.one_hot` (int64): **82.07 GB → 9.8 GB (−88%)**.
- Five runs on Machine 3 (GPU), 50–100 epochs, patch 256 or 512, between 39 min and 7 h each: **IoU 1.4% – 2.7%**.
- Inference: the 4 GB GPU limits inference tiles to 1,024 px. Larger inference tiles did not improve results, and the patch grid was clearly visible in the output.
- Post-processing in ArcGIS: median aggregation (4–5 px), conversion to integer, raster to polygons, and removal of polygons below the minimum mapping unit (0.5 ha).
- Conclusions: true colour imagery mostly let the model find shadows. Small inference tiles miss large covers. The workstation had reached its memory limits, and a larger GPU was recommended.

## 4. Generalised legend and focal loss (07/10/2024)

- The 66 detailed classes were grouped into about 9 general covers: pasture, shrubland, forest, páramo, forest plantations, crops, infrastructure, water bodies and herbaceous vegetation (`legends/generalized_v1.csv` / `generalized_v2.csv`, `tools/arcgis/generalize_classes.py`). Dataset: Colta + Riobamba, 5,348 useful tiles.
- TensorBoard was added to follow training and validation losses.
- Weighted cross-entropy: 30 epochs, 3.1 h → **IoU 21%**. 100 epochs, 10 h → **16%**. 30–40 epochs gave the best results.
- **Focal loss** (Lin et al., 2017), γ = 2, was added because the model confused forest, forest plantation and shrubland, and infrastructure with bare soil (similar spectral response).
  - Frequency weights, 40 epochs (best epoch 23), 4.0 h: **15%** on validation tiles, **30% over the whole canton**.
  - Balanced weights, 50 epochs (best epoch 42), 5.2 h: training and validation losses converged better (below 0.5).
- **Smooth blending** of overlapping patches at inference removed the visible patch grid.
- The final presentation reports **IoU = 35%** for the generalised legend.

## 5. Binary classification, yellow hard maize (28/10/2024)

- MAG asked for *maíz amarillo duro* (yellow hard maize) in Quinindé and Santo Domingo. That is a presence/absence task.
- Training masks from Quinindé, Santa Lucía, Lomas de Sargentillo, Isidro Ayora and Marcabelí. Free Planet imagery from March–April 2024: 16-bit, 4.77 m, bands 4-2-3, exported to 8 bits. Only **438 useful tiles**, against 5,348 in the zone 2 experiment.
- Binary cross-entropy (`nn.BCELoss` on sigmoid outputs), lr 1e-4, batch 20, best epoch 52, 57 min: **IoU 41%**. Focal loss: 1.2 h.
- The loss curves oscillated and did not converge, showing overfitting. Predictions for Santo Domingo, a canton not seen in training, were poor.

## Overall conclusions (final presentation)

- **Data dependence:** results depend on the spectral and temporal match between masks and imagery. Spectral responses vary with region and crop phenology.
- **Hardware dependence:** the model needs a lot of memory, and the optimisations required on the available hardware may limit accuracy. Cloud computing or a processing cluster was recommended.
- **Extensive vs small covers:** good results for extensive covers (páramo, forest, pasture), low accuracy for small crop plots.
- **Legend heterogeneity:** the many spectrally similar classes of the MAG legend make learning harder. Grouping them improved results substantially (IoU from about 2% to 35%).
