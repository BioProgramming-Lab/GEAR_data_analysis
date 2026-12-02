# Extended Data Fig. 3 · Aspect ratios

[The manuscript panel](reference/EDFig3.png) shows the aspect ratios of 3,451 MreB-negative membrane structures and 202 MreB-positive GEARs. The dashed line at 5.7 marks the lowest aspect ratio among the GEARs used in subsequent experiments with unlabeled MreB. The reference image comes from page 54 of the GEAR revision 1 manuscript. It is a lossless crop of the embedded 1448 × 2048 pixel JPEG, from (120, 105) to (1448, 1060) relative to the upper-left corner.

[The positive-group table](00_EDFig3_raw/EDFig3_positive.csv) contains the same 202 individually annotated filaments as [Fig. 3e](../Fig3e/02_Fig3e_plot_output/Fig3e.csv). Join the tables by `image_id` and `polygon_index`. Each aspect ratio equals the calibrated skeleton length divided by an assumed width of 0.28 µm.

The individual negative-group measurements are unavailable. The notebook verifies the positive group and displays the manuscript panel. To regenerate both groups, place the original negative measurements in `00_EDFig3_raw/EDFig3_negative.csv` with one numeric `aspect_ratio` per structure. The notebook then exports the figure-level CSV and SVG to `02_EDFig3_plot_output/`.
