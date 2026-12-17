# Urban Heat 2030 – design notes

**Question.** Where in Germany's 78 large cities (≥ 100,000 inhabitants, 26.2 M people, 32 % of the
population) will people be most exposed to summer heat around 2030, and which urban features drive it?

## Gap (literature check, Dec 2026)
- City-scale heat-risk indices at 100 m exist for single cities or small sets: Augsburg/Hamm/Zwickau
  (Rupp et al. 2026, static, calls for multi-city work), Tübingen (Destatis WISTA 2026), Ruhr
  (OSF preregistration), Krefeld 2030 (one city, no ML).
- Huber et al. 2025 (Nat. Commun.): heat mortality trends for the 15 largest cities, city-level only.
- DWD UHI-MAP v7: 1 km air-temperature UHI for Germany from CORINE, 1995–2024, no population, no future.
- Not found: one consistent 100 m heat-risk map for **all** large German cities with a learned
  LST model validated on unseen cities and a 2030 scenario. That is the contribution.

## Grid
- 100 m cells in EPSG:3035, identical to the Zensus 2022 grid (no resampling of population).
- Window per city: municipal boundary (VG250) + 3 km rural ring (reference for SUHI).

## Target (hazard)
- Landsat 8/9 Collection 2 Level-2 surface temperature (`lwir11`), June–August 2013–2025, scenes
  < 40 % cloud, QA cloud/shadow/snow/water bits masked, read at 20 m and averaged to 100 m (Planetary Computer).
  A scene is kept if ≥ 50 % of the city is clear: 3,813 scenes, median 48 per city.
- Reference ("rural") cells, per scene: outside the city in the 3 km ring, WorldCover cropland + grassland
  ≥ 0.8, built < 0.05, water < 0.05 and scene NDVI ≥ 0.5 (green, not harvested). A first version that used any
  vegetated ring cell was driven by the forest share of the ring (Spearman of the city ranking with the final
  version only 0.26), and harvested dry fields made the reference too warm.
- Per scene, reference LST is regressed on elevation (lapse rate clipped to [−10, 0] K/km, median −4.5 K/km);
  SUHI = LST − reference(elevation). Per summer: median per cell; target: mean over summers.
- City metric: population-weighted SUHI (Zensus 2022), so forest inside city limits does not dilute it.

## Predictors (29)
- ESA WorldCover 2021 shares (tree, grass, crop, built, water, bare) and 300 m / 1 km means.
- Esri/IO LULC 2023 built and tree share; GHSL R2023A built surface, volume (2020 or 2030) and height.
- Copernicus DEM: elevation relative to the city median, slope; distance to water and to green ≥ 10 ha.
- City context (same value for all cells of a city): DWD hot days and summer days 2013–2025, city
  elevation, log population.

## Models
- XGBoost (SHAP for drivers), ridge baseline, U-Net (4 levels, 64 × 64 patches, masked MSE).
- Validation: leave-city-out, 6 folds grouped by city, identical for all models; the mean of XGBoost and
  U-Net is the final model.
- External check: DWD UHI-MAP v7 (1 km air-temperature UHI, CORINE based), 2013–2024 at 1 km.

## 2030 scenario
- Background climate: NEX-GDDP-CMIP6, 10 models, SSP2-4.5 and SSP5-8.5, hot and summer days 2026–2035 vs
  2013–2022 (3 × 3 cells of 0.25° around each city); delta added to the DWD observed climatology.
- Urban form: GHSL 2030 projection (almost flat: +0.2 % built surface) plus the per-cell Esri LULC trend
  2019–2023 extended to 2030. 2017 and 2018 are not used: those layers are identical and step-shifted vs 2019.
- Canopy what-if: +10 percentage points tree canopy on the hottest fifth of populated cells of each city
  (over grass/crop first, then over sealed surface).
- SUHI 2030 = observed SUHI + model(2030 state) − model(today), so model error in the baseline cancels.
- Using the 2030 hot days as a predictor of SUHI is reported only as a sensitivity: that effect is learned
  across cities (space-for-time) and its sign differs between cities.
- Population and age structure are held at Zensus 2022: a national ageing factor would scale all cities alike
  and does not change the ranking; district projections were not used.

## Heat-risk index
H × E × S per populated 100 m cell: hazard H = mean of scaled SUHI and scaled city hot days; exposure E =
scaled log(1 + residents); sensitivity S = share aged 65+. Scales fixed on the 2020 distribution (p1–p99), so
2030 values can exceed today's range. Aggregated per city as population-weighted means.

## Honest limits
- LST ≠ air temperature; Landsat overpass ~10:30 local time (no night).
- 2030 is close: interannual variability dominates, so results are scenario ranges, not predictions.
- Zensus cells are perturbed for confidentiality (small counts noisy).

## Outputs
Web map (all 78 cities, today vs 2030, 100 m layers per city), README, paper draft
(target: Urban Climate / Sustainable Cities and Society).
