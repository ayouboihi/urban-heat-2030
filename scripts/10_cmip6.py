"""Hot days and summer days from NEX-GDDP-CMIP6 (0.25 deg, bias-corrected, Planetary Computer) over Germany.

For 10 CMIP6 models: counts of days with Tmax >= 30 C (hot days) and >= 25 C (summer days) per year,
baseline 2013-2022 (historical to 2014, then the scenario) and near future 2026-2035 under
SSP2-4.5 and SSP5-8.5. The 2030 change is applied to the observed DWD climatology per city
(delta method) in scripts/11_scenario.py.
Output: data/grid/cmip6/<model>_<scenario>_<year>.npz (resumable), outputs/cmip6_city_deltas.csv
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import aiohttp
import fsspec
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

MODELS = ["ACCESS-CM2", "CNRM-ESM2-1", "EC-Earth3", "GFDL-ESM4", "IPSL-CM6A-LR",
          "MIROC6", "MPI-ESM1-2-HR", "MRI-ESM2-0", "NorESM2-MM", "UKESM1-0-LL"]
BASE = range(2013, 2023)
FUT = range(2026, 2036)
OUTDIR = C.GRID / "cmip6"
BOX = dict(lat=slice(47.0, 55.25), lon=slice(5.75, 15.25))


def jobs():
    for m in MODELS:
        for y in BASE:
            yield m, ("historical" if y <= 2014 else "ssp245"), y
        for s in ("ssp245", "ssp585"):
            for y in FUT:
                yield m, s, y


def run(job):
    m, s, y = job
    out = OUTDIR / f"{m}_{s}_{y}.npz"
    if out.exists():
        return "skip"
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    items = list(cat.search(collections=["nasa-nex-gddp-cmip6"], query={
        "cmip6:model": {"eq": m}, "cmip6:scenario": {"eq": s}, "cmip6:year": {"eq": y}}).items())
    if not items:
        return "missing"
    for attempt in range(3):
        try:
            # a stalled read used to hang the whole run: cap each file at 15 min, 2 min without data
            to = aiohttp.ClientTimeout(total=900, sock_read=120)
            with fsspec.open(items[0].assets["tasmax"].href, client_kwargs={"timeout": to}).open() as f:
                ds = xr.open_dataset(f, engine="h5netcdf")
                t = ds.tasmax.sel(**BOX).load() - 273.15
            break
        except Exception as e:  # network
            if attempt == 2:
                return f"error {e}"[:120]
            time.sleep(15)
    np.savez_compressed(out, hot=(t >= 30).sum("time").values.astype("int16"),
                        summer=(t >= 25).sum("time").values.astype("int16"),
                        lat=t.lat.values, lon=t.lon.values)
    return "ok"


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    js = list(jobs())
    with ThreadPoolExecutor(int(os.environ.get("THREADS", 4))) as ex:
        futs = {ex.submit(run, j): j for j in js}
        for f in as_completed(futs):
            print(*futs[f], f.result(), flush=True)


if __name__ == "__main__":
    main()
