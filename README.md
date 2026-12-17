# Urban Heat 2030

**Summer heat island and heat risk at 100 m for all 78 large German cities, today and around 2030**

[**Interactive map**](https://ayouboihi.github.io/urban-heat-2030/) · [Paper draft](paper/manuscript.md)

Heat is the deadliest weather hazard in Germany, and it is strongest in cities. Heat maps at street-block scale exist for single cities, each made differently. This project maps the summer daytime **surface urban heat island (SUHI)** at 100 m in one consistent way for **all 78 cities with at least 100,000 inhabitants** (26.2 million people, 32 % of Germany). It tests whether machine learning can reproduce the heat island of a city it has never seen, and asks how heat risk will change by 2030 and how much more tree canopy could offset.

![Heat island of six cities](outputs/fig1_suhi_cities.png)

## Key results

- **10.1 million people live in cells more than 5 K warmer** than the green land around their city. Population-weighted SUHI ranges from 2.6 K (Heidelberg) to 6.0 K (Hamm); mean 4.5 K.
- **The reference decides the ranking.** A conventional "vegetated ring" reference ranked cities mostly by the forest around them (Spearman 0.26 with the final ranking). The final reference is green cropland/grassland outside the city (NDVI ≥ 0.5 in each scene), elevation-corrected per scene.
- **Cooler, wetter cities have stronger daytime heat islands** (Spearman −0.45 with hot days), as predicted by Manoli et al. (2019, *Nature*).
- **The model transfers to unseen cities.** Leave-city-out (6 folds, 1.34 M cells):

  | Model | R² | RMSE (K) | Median city R² | Best in |
  |---|---|---|---|---|
  | Ridge regression | 0.874 | 1.35 | 0.867 | – |
  | XGBoost | 0.893 | 1.25 | 0.888 | 13 cities |
  | U-Net | 0.888 | 1.28 | 0.891 | 12 cities |
  | **Mean of both** | **0.899** | **1.21** | **0.897** | **53 cities** |

- **Drivers:** built-up share within 300 m (mean |SHAP| 1.31 K), tree cover (0.66 K), built surface (0.35 K) and the city's hot days.
- **Agrees with DWD:** Spearman 0.64 with the DWD UHI-MAP air-temperature heat island at 1 km (13,417 cells).
- **2030: climate, not urban growth.** Ten CMIP6 models add +1.8 hot days per year in the median city (SSP2-4.5; up to +3.9 in the Upper Rhine valley), raising heat risk by 8.6 %. The land-cover trend changes SUHI by only +0.015 K. Adding 10 % tree canopy to the hottest fifth of each city (8,369 ha) cuts SUHI there by 0.4 K and the residents above 5 K from 10.2 to 9.1 million.

| | |
|---|---|
| ![Skill](outputs/fig2_cv_cities.png) | ![DWD check](outputs/fig3_validation_uhimap.png) |
| ![Mannheim 2030](outputs/fig4_change_mannheim.png) | ![Cities 2030](outputs/fig5_cities_2030.png) |

## Data

| Source | Use | Licence |
|---|---|---|
| Landsat 8/9 C2 L2 (USGS, via [Planetary Computer](https://planetarycomputer.microsoft.com/)) | summer surface temperature, NDVI 2013–2025 | public domain |
| [Zensus 2022](https://www.zensus2022.de/DE/Ergebnisse-des-Zensus/gitterzellen.html) (Destatis) | residents and share aged 65+ on the 100 m grid | dl-de/by-2-0 |
| [VG250](https://gdz.bkg.bund.de/) (BKG) | municipal boundaries | dl-de/by-2-0 |
| ESA WorldCover 2021, Esri/IO LULC 2017–2023, Copernicus DEM GLO-30 | land cover, land-cover trend, terrain | CC BY 4.0 / open |
| [GHSL R2023A](https://human-settlement.emergency.copernicus.eu/) (JRC) | built surface and volume 2020/2030, building height | CC BY 4.0 |
| [DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/grids_germany/annual/) | hot days, summer days 1991–2025; UHI-MAP v7 (validation) | CC BY 4.0 |
| NEX-GDDP-CMIP6 (NASA, via Planetary Computer) | daily Tmax, 10 models, SSP2-4.5 / SSP5-8.5 | CC BY 4.0 |

## Method in short

- **Grid:** the 100 m Zensus grid (EPSG:3035), city boundary + 3 km ring.
- **Target:** per scene, SUHI = LST − reference LST at the cell's elevation; median per summer; mean 2013–2025. 3,813 scenes, median 48 per city.
- **Predictors (29):** WorldCover shares and 300 m / 1 km means, Esri LULC built/tree, GHSL built surface/volume/height, relative elevation, slope, distance to water and green; city context (DWD hot/summer days, city elevation, log population).
- **Models:** XGBoost (+ SHAP), ridge baseline, U-Net on 6.4 km patches; same leave-city-out folds; final model = mean of XGBoost and U-Net.
- **2030:** CMIP6 change in hot days (2026–2035 vs 2013–2022, 10 models) added to the DWD climatology; GHSL 2030 + per-cell LULC trend 2019–2023; canopy what-if (+10 pp on the hottest fifth of populated cells). SUHI 2030 = observed + model change.
- **Heat-risk index:** hazard (SUHI + hot days) × exposure (residents) × sensitivity (share 65+), per populated cell.

## Reproduce

```bash
conda env create -f environment.yml      # on Windows two envs were used: geoenv + torchenv (U-Net steps)
bash run_all.sh                          # about 1.5 days on a laptop CPU (Landsat ~1 day, CMIP6 ~3 h), ≈ 3 GB of data
```

The steps are in `run_all.sh` (`scripts/00`–`14`). Landsat, land cover, DEM and CMIP6 are streamed from Planetary Computer without login. Tests: `pytest tests`.

## Limitations

- **Surface, not air, temperature, and daytime only** (Landsat ≈ 10:30 local time). Night-time heat is not observed.
- **Between-city effects are cross-sectional.** The hot-days effect on SUHI is learned across cities and is used for 2030 only as a sensitivity test.
- **Simple scenarios.** Land cover is a trend extrapolation, the canopy scenario is a what-if, and population and age are held at 2022.
- **Uncertain size of the 2030 change.** The ten CMIP6 models range from −5 % to +31 % change in heat risk for the median city; the highest-risk group (Mannheim, Ludwigshafen, Karlsruhe, Jena, Halle, Nürnberg) is the same under all ten. The ranking holds for SUHI weights 0–0.7 but changes if hot days or the age term are dropped (`scripts/11b_robustness.py`, `outputs/fig6_robustness.png`).
- **Zensus perturbation.** Small 100 m counts are noisy; city totals are not affected.

## Author

Ayoub Oihi, geomatics engineer. Related projects: [Forest-loss forecast 2026](https://github.com/ayouboihi/forest-risk-germany) · [Waldsterben 2.0](https://github.com/ayouboihi/forest-dieback-germany) · [Groundwater drought](https://github.com/ayouboihi/groundwater-drought-germany)

Code under the MIT licence; data under the licences of their providers.
