#!/usr/bin/env bash
# Run 02_landsat.py for all cities in N parallel workers (interleaved city lists). Logs in outputs/.
cd "$(dirname "$0")/.."
N=${N:-3}
read -ra A < outputs/ags.txt
for w in $(seq 0 $((N-1))); do
  L=(); for i in "${!A[@]}"; do [ $((i % N)) -eq $w ] && L+=("${A[$i]}"); done
  PYTHONIOENCODING=utf-8 ./run.sh scripts/02_landsat.py "${L[@]}" > outputs/landsat_w$w.log 2>&1 &
done
wait
echo "all workers done"
