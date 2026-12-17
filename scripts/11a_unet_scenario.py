"""U-Net predictions for the 2030 scenario states (src/scenario.py), so 11_scenario.py can use the
XGBoost + U-Net ensemble. Run with: ENV=torchenv ./run.sh scripts/11a_unet_scenario.py
Needs outputs/unet_final.pt (FINAL=1 scripts/09_unet.py) and outputs/cmip6_city_summary.csv.
Output: data/grid/scenario_unet/<AGS>.npz (one float32 grid per state)
"""
import importlib.util, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C
from src.scenario import climate_proj, stacks

spec = importlib.util.spec_from_file_location("unet", ROOT / "scripts" / "09_unet.py")
U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)


def main():
    out = C.GRID / "scenario_unet"; out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(C.OUT / "unet_final.pt", weights_only=False)
    mu, sd = ck["mu"], ck["sd"]
    model = U.UNet(len(mu) + 1); model.load_state_dict(ck["state"])
    proj = climate_proj()
    for ags in pd.read_csv(C.OUT / "city_context.csv", dtype={"ags": str}).ags:
        S, _ = stacks(ags, proj)
        pred = {}
        for k, X in S.items():
            p = U.predict(model, U.prep(X, mu, sd)).astype("float32")
            p[~np.all(np.isfinite(X), 0)] = np.nan
            pred[k] = p
        np.savez_compressed(out / f"{ags}.npz", **pred)
        print(ags, flush=True)


if __name__ == "__main__":
    main()
