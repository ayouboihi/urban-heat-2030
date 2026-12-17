#!/usr/bin/env bash
# GHSL R2023A 100 m tiles covering Germany (Mollweide tiles R3-R4 x C19-C20).
cd "$(dirname "$0")/.."; mkdir -p data/raw/ghsl; cd data/raw/ghsl
B=https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL
P=( "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100"
    "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2015_GLOBE_R2023A_54009_100"
    "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100"
    "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100"
    "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2030_GLOBE_R2023A_54009_100"
    "GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100"
    "GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E2030_GLOBE_R2023A_54009_100" )
for p in "${P[@]}"; do
  n=$(basename $p)
  for t in R3_C19 R3_C20 R4_C19 R4_C20; do
    f=${n}_V1_0_${t}.zip
    [ -s "$f" ] || curl -sf -o "$f" "$B/$p/V1-0/tiles/$f" || echo "missing $f"
  done
done
ls -la | head -40
