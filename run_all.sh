#!/usr/bin/env bash
# Full pipeline, in order. Geo steps run in "geoenv", torch steps in "torchenv" (see README, Reproduce).
set -e
cd "$(dirname "$0")"
bash scripts/00_download.sh                          # VG250, Zensus 2022, DWD grids, UHI-MAP, GHSL
./run.sh scripts/01_cities.py                        # 78 cities >= 100,000 inhabitants, 100 m windows
bash scripts/02_landsat_all.sh                       # Landsat 8/9 summer LST, NDVI (Planetary Computer), ~1 day
./run.sh scripts/04_static.py                        # WorldCover, Esri LULC 2017-2023, Copernicus DEM
./run.sh scripts/05_ghsl.py                          # GHSL built surface/volume/height 2020 and 2030
./run.sh scripts/06_suhi.py                          # surface heat island vs cropland/grass reference
./run.sh scripts/07_zensus.py                        # population and age on the 100 m grid
./run.sh scripts/07b_context.py                      # city context: DWD hot/summer days, elevation, size
./run.sh scripts/08_xgb.py                           # leave-city-out XGBoost + ridge, SHAP, final model
ENV=torchenv ./run.sh scripts/09_unet.py             # leave-city-out U-Net
FINAL=1 ENV=torchenv ./run.sh scripts/09_unet.py     # U-Net on all cities (for the scenario)
./run.sh scripts/09b_compare.py                      # XGBoost vs U-Net vs mean
./run.sh scripts/10_cmip6.py                         # NEX-GDDP-CMIP6 hot/summer days, 10 models, ~3 h
./run.sh scripts/10b_cmip6_deltas.py                 # per-city 2030 change in hot days
ENV=torchenv ./run.sh scripts/11a_unet_scenario.py   # U-Net predictions for the 2030 states
./run.sh scripts/11_scenario.py                      # SUHI 2030, canopy scenario, heat-risk index
./run.sh scripts/11b_robustness.py                    # climate-model uncertainty, index sensitivity
./run.sh scripts/12_validate_uhimap.py               # check against DWD UHI-MAP
./run.sh scripts/13_figures.py                       # paper figures
./run.sh scripts/14_web_map.py                       # docs/ layers for the web map
