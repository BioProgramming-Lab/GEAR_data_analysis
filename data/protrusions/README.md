# Liposome protrusion measurements

Each of the 40 image fields has an OME-TIFF under `OriData/` and a matching object-level CSV under `annotations/`. The [field manifest](calibration/field_manifest.csv) records the paths, original acquisition names and pixel size of each image.

| Figure | Measurements |
|---|---|
| [Fig. 2f](../../Fig2f/01_Fig2f_plot.ipynb) | Protrusion frequency by Ficoll 70 concentration and liposome diameter |
| [Supplementary Fig. 2](../../FigS2/01_FigS2_plot.ipynb) | Protrusion frequency by DNA concentration, Ficoll 70 concentration and liposome diameter |
| [Supplementary Fig. 3i](../../FigS3i/01_FigS3i_plot.ipynb) | Protrusion frequency by measured external osmolality and liposome diameter |

The notebooks read the reviewed annotations supplied by Xiaoyu and use the pixel size stored in each TIFF to convert the annotated radius to diameter. The four diameter groups are <15, 15–20, 20–25 and ≥25 µm. At each threshold, an object belongs to the higher group. Protrusion frequency is the number of objects labeled `attached` divided by the sum of `attached` and `none`. Objects labeled `unsure` are excluded from the denominator.

| Condition | Contributing image files | Classified liposomes |
|---|---:|---:|
| DNA, 1 nM | 5 | 1,634 |
| DNA, 5 nM / Ficoll 70, 10 g/L | 11 | 3,092 |
| Ficoll 70, 30 g/L | 4 | 971 |
| Ficoll 70, 60 g/L | 5 | 1,254 |
| Osmolality, 865 mOsm/kg | 4 | 515 |
| Osmolality, 990 mOsm/kg | 3 | 488 |
| Osmolality, 1,236 mOsm/kg | 4 | 992 |
| Osmolality, 1,368 mOsm/kg | 4 | 557 |

The 5 nM DNA and 10 g/L Ficoll rows use the same pool of five DNA-series and six Ficoll-series fields. Two pairs of fields in this pool have overlapping areas. The reported counts sum observations by image. For the 990 mOsm/kg condition, one additional image (`-100-2`) was excluded because its 0.128 µm/pixel calibration differed from the scale used for annotation.

The supplementary legends report 10 fields for the pooled condition and five for each other condition. The table gives the number of image files that contributed to the published fractions. These files reproduce every displayed heatmap denominator and rounded percentage.
