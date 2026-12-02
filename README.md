# GEAR data analysis

This repository contains the microscopy analysis for *Genetically encoded synthetic rods with addressable geometry*. The Jupyter notebooks reproduce figure panels from liposome annotations, fluorescence images and source measurements. They share the Python package [`gear_data_analysis`](src/gear_data_analysis/).

## Run a notebook

From the repository root, create the analysis environment and start JupyterLab.

```bash
conda env create -f environment.yml
conda activate GEAR_data_analysis
jupyter lab
```

Open a notebook from the tables below, select the Python kernel in the activated environment and choose **Run All Cells**. Regenerated figure panels and their source tables appear in the figure’s `02_*_plot_output/` directory. For example, the [Figure 4c output](Fig4c/02_Fig4c_plot_output/) contains the DNA puncta plot and the measurements used to draw it.

Figure-specific inputs are in `00_*_raw/`, with calibration files in `calibration/` where applicable. Shared protrusion and FRAP datasets are in [`data/`](data/). Figure 5g uses [recording 10 from Extended Data 7](EDFig7/00_EDFig7_raw/sample_10/). Figure 5i and Extended Data 8d–e use the [same FtsZ images and annotations](Fig5i/00_Fig5i_raw/).

## Main figures

| Figure | Analysis |
|---|---|
| [2f](Fig2f/01_Fig2f_plot.ipynb) | Fraction of liposomes with protrusions, grouped by diameter and Ficoll concentration |
| [3e](Fig3e/01_Fig3e_plot.ipynb) | Length distribution of detached GEARs |
| [4c](Fig4c/01_Fig4c_plot.ipynb) | GEAR length grouped by DNA puncta count |
| [4g](Fig4g/01_Fig4g_plot.ipynb) · [4h](Fig4h/01_Fig4h_plot.ipynb) | Fluorescence recovery after photobleaching (FRAP). Panel g shows representative images. Panel h plots recovery in untreated and puromycin-treated GEARs alongside the membrane control |
| [5g](Fig5g/01_Fig5g_plot.ipynb) | MinC and membrane kymograph |
| [5i](Fig5i/01_Fig5i_plot.ipynb) | FtsZ intensity as a function of distance from the equator, with and without MinCDE |
| [5j](Fig5j/01_Fig5j_plot.ipynb) | Axial membrane and FtsZ intensity profiles at three time points during constriction |

## Extended Data figures

| Figure | Analysis |
|---|---|
| [2c](EDFig2c/01_EDFig2c_plot.ipynb) | STED filament-width histogram. The source table supplies five bin counts for 30 filaments. Individual widths are unavailable |
| [3](EDFig3/01_EDFig3_plot.ipynb) | Aspect ratios of membrane structures. The 202 MreB-positive records are available. Recomputing the full comparison requires the individual measurements for 3,451 MreB-negative structures |
| [4c](EDFig4c/01_EDFig4c_plot.ipynb) · [4e](EDFig4e/01_EDFig4e_plot.ipynb) | Axial mBaojin and membrane profiles in two GEARs before and after local photobleaching |
| [5c–h](EDFig5/01_EDFig5_plot.ipynb) | FRAP recovery curves for puromycin-treated GEARs and GEARs containing purified mBaojin |
| [7a–j](EDFig7/01_EDFig7_plot.ipynb) | MinC kymographs, oscillation periods and their relationships with GEAR length and integrated MinC intensity |
| [8d–e](EDFig8de/01_EDFig8de_plot.ipynb) | Individual axial FtsZ profiles with and without MinCDE |

The Extended Data 7 figure notebook uses the supplied image exports and calibration tables. Two auxiliary notebooks use external CZI recordings. Place the ten recordings specified in the [calibration manifest](EDFig7/calibration/EDFig7_czi_calibration.csv) in `EDFig7/00_EDFig7_raw/czi/` to [rebuild the calibration and source measurements](EDFig7/calibration/00_EDFig7_calibration.ipynb). To [render Supplementary Movies 3–6](EDFig7/movies/SupplementaryMovies3-6.ipynb), supply recordings 01, 02, 04 and 06 in the same directory and make `ffmpeg` available on the command line.

## Supplementary figures

| Figure | Analysis |
|---|---|
| [2](FigS2/01_FigS2_plot.ipynb) | Protrusion frequency by DNA template concentration, Ficoll concentration and liposome diameter |
| [3i](FigS3i/01_FigS3i_plot.ipynb) | Protrusion frequency by external osmolality and liposome diameter |
| [6a–f](FigS6/01_FigS6_plot.ipynb) | Local FRAP images and axial mBaojin and membrane profiles in three additional GEARs |
| [7c](FigS7c/01_FigS7c_plot.ipynb) | Distribution of mRNA fluorescence intensities normalized to the sample median |
| [8a–e](FigS8/01_FigS8_plot.ipynb) | Individual and mean fluorescence recovery curves for untreated GEARs |
| [9b](FigS9b/01_FigS9b_plot.ipynb) | DivIVA–mCherry intensity ratio between unbleached and bleached halves of a spherical liposome |
| [10](FigS10/01_FigS10_plot.ipynb) | Localized FRAP images across an FtsZ-associated region in three GEARs |

The analysis code is available under the [MIT license](LICENSE).
