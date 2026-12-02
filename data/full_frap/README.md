# Full-FRAP source data

Fig. 4g–h, Extended Data Fig. 5c–e and Supplementary Fig. 8 share these two-channel TIFF exports. The figure notebooks read the frames used for the published time courses and measure intensities inside the saved regions of interest (ROIs).

| Input | Use |
| --- | --- |
| `revision-fullfrap/`, `tracked_frames.csv`, `roi_masks/` | Four recordings. The table identifies the membrane and green TIFFs, frame times and translations of each prebleach ROI. The original acquisition names are preserved. |
| `2GEAR-Full-FRAP/`, `long_filament_tracks.csv` | The long filament in Supplementary Fig. 8d. The table contains the 12 selected frames and their ROI translations. |

[The cohort table](../../Fig4h/00_Fig4h_raw/cohort.csv) identifies the five untreated and three puromycin-treated GEARs and locates the three additional polygon-annotated acquisitions. Each trace is normalized to 1 before bleaching and 0 at the first sampled postbleach time point (5 min).

The long-filament recording uses 1 min per frame. Its TIFF exports share the same timestamp, so the acquisition interval is unverified. For the four recordings in `revision-fullfrap/`, the manuscript identifies the green signal as MreB–msfGFP. The source measurement sheet used the channel name `mbaojin`. The TIFFs do not identify the reporter. The purified mBaojin controls in Extended Data Fig. 5f–h have [separate acquisition records](../../EDFig5/00_EDFig5_raw/series.csv).
