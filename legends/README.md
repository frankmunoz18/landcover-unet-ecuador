# Legends

The training masks are the photo-interpreted land-cover polygons rasterised with their ArcGIS symbology, so in every mask each class is one RGB colour. Each CSV lists the classes of one experiment and the colour used for each:

```
class_id,name,r,g,b[,name_en]
```

`landcover/labels.py` reads these files to turn RGB masks into class ids (`rgb_to_2D_label`) and predictions back into colours (`label_to_rgb`). Pixels with a colour that is not in the legend get class 0. If two classes share a colour, the later row wins. Both rules match the original scripts.

The CSVs were extracted automatically from the label definitions that used to be copied into every experiment (`labeling.py`, `prueba_etiquetas.txt`, `prueba_etiquetas_colta.txt`, `main.py`; see `archive/`). Only active, uncommented lines were used.

| File | Classes (incl. 0) | Used for |
|---|---|---|
| `bellavista_initial.csv` | 20 | First tests (June 2024): 29.69 km² crop in Bellavista parish (24 de Mayo, Manabí), zone 1 |
| `zone1_bellavista.csv` | 33 | Training at parish level, Bellavista (33 covers, June 2024) |
| `zone1_bellavista_lomas.csv` | 51 | Zone 1 test: Bellavista + Lomas de Sargentillo |
| `zone1_bellavista_marcabeli_lomas.csv` | 57 | Zone 1 test: Bellavista + Marcabelí + Lomas de Sargentillo |
| `zone1_lomas_isidro.csv` | 60 | Zone 1 test: Lomas de Sargentillo + Isidro Ayora |
| `zone1_lomas_marcabeli.csv` | 60 | Zone 1 test: Lomas de Sargentillo + Marcabelí |
| `zone1_lomas_marcabeli_duran.csv` | 73 | Zone 1 test: Lomas de Sargentillo + Marcabelí + Durán |
| `zone1_all_cantons.csv` | 91 | Zone 1, all cantons |
| `colta_free.csv` | 65 | Zone 2, Colta canton, free Planet imagery in true colour, 4.7 m |
| `colta_t1.csv` | 66 | Zone 2, Colta canton, period 1 imagery (bands 8-7-6), 2.37 m |
| `generalized_v1.csv` | 11 | Reduced legend, Colta + Riobamba (includes water bodies and greenhouses) |
| `generalized_v2.csv` | 10 | Reduced legend in the final `main.py` / `predict.py` (bare soil instead of water). It matches `tools/arcgis/generalize_classes.py` |
| `maize_binary.csv` | 2 | Yellow hard maize presence/absence. The binary masks are 0/1, so these colours are only for display: yellow = maize, purple = background, as in the report figures |

The ids in a CSV are the values the model was trained to predict in that experiment, so a model must be used with the legend it was trained with.

## Name abbreviations

Class names follow the MAG land-cover legend, in Spanish. Suffixes on forest, shrubland and herbaceous classes give the humidity regime and the degree of disturbance:

| Suffix | Meaning |
|---|---|
| `h…` / `s…` | *húmedo* (humid) / *seco* (dry) |
| `…mea` | *medianamente alterado* (moderately disturbed) |
| `…mua` | *muy alterado* (heavily disturbed) |
| `…poa` | *poco alterado* (slightly disturbed) |

Example: `bosque_hmua` = humid forest, heavily disturbed.

## Quirks kept from the original definitions

- `bellavista_initial.csv`: class 0 is *pimiento* (pepper). There is no separate "unlabeled" class, so unlabeled pixels were also counted as class 0.
- `zone1_bellavista_lomas.csv`: `bambu` (4), `banco_arena` (6) and `lago_laguna` (23) share the colour (93, 89, 167). All those pixels end up as `lago_laguna`.
- Some ids are skipped: 82 in `zone1_all_cantons.csv` and 66 in `zone1_lomas_marcabeli_duran.csv`.
