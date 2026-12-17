#!/usr/bin/env bash
# Raw files that are not streamed from Planetary Computer: boundaries, census grid, DWD grids. ~1.5 GB.
set -e
cd "$(dirname "$0")/.."; R=data/raw; mkdir -p $R/vg250 $R/zensus $R/dwd/hot_days $R/dwd/summer_days $R/dwd/uhimap

# BKG VG250 municipalities (01.01.)
curl -sL https://daten.gdz.bkg.bund.de/produkte/vg/vg250_ebenen_0101/aktuell/vg250_01-01.utm32s.gpkg.ebenen.zip -o $R/vg250/vg250.zip
unzip -oq $R/vg250/vg250.zip -d $R/vg250

# Zensus 2022, 100 m grid: population, share aged 65+, age groups (read from the zip files)
for f in Zensus2022_Bevoelkerungszahl Anteil_ab_65-jaehrige_in_Gitterzellen Alter_in_infrastrukturellen_Altersgruppen; do
  curl -sL "https://www.destatis.de/static/DE/zensus/gitterdaten/$f.zip" -o $R/zensus/$f.zip
done

# DWD 1 km annual hot days (Tmax >= 30 C) and summer days (>= 25 C), 1991-2025
D=https://opendata.dwd.de/climate_environment/CDC/grids_germany/annual
for v in hot_days summer_days; do
  for y in $(seq 1991 2025); do
    curl -sfL "$D/$v/grids_germany_annual_${v}_${y}_17.asc.gz" -o "$R/dwd/$v/grids_germany_annual_${v}_${y}_17.asc.gz" || echo "missing $v $y"
  done
done

# DWD UHI-MAP v7 (CORINE 2018 based), annual 2010-2024: daily-max UHI and extra tropical nights (validation only)
wget -q -r -l2 -np -nd -A "uhi-map_v7_clc2018_uhi_daymax-mean_p1y_*.nc,uhi-map_v7_clc2018_tropical-nights_diff_p1y_*.nc" \
  -P $R/dwd/uhimap "$D/Project_UHI-MAP/"

bash scripts/03_download_ghsl.sh
