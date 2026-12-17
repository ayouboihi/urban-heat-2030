"""U-Net model of summer SUHI at 100 m, same leave-city-out folds as XGBoost (outputs/cv_cities.csv).

Input: the 25 predictors of src/features.py (standardised, NaN -> 0) + a validity channel.
Training: random 64 x 64 patches (6.4 km) from the training cities, masked MSE on cells with SUHI.
Prediction: whole city window at once (fully convolutional), cells without data set to NaN.
Run with: ENV=torchenv ./run.sh scripts/09_unet.py
Outputs: outputs/preds/unet_<AGS>.npy, outputs/cv_cities_unet.csv, outputs/unet_fold<k>.pt
FINAL=1: one model on all cities (6 held for early stopping) -> outputs/unet_final.pt (+ mu/sd), for scripts/11_scenario.py
"""
import os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import city_stack, target

P = 64
BATCH = 16
STEPS = int(os.environ.get("STEPS", 150))
EPOCHS = int(os.environ.get("EPOCHS", 20))
torch.manual_seed(0); rng = np.random.default_rng(0)
torch.set_num_threads(8)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin, base=24):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([block(cin, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2]), block(ch[2], ch[3])])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(3)])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in range(3)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < 3:
                skips.append(x); x = F.max_pool2d(x, 2)
        for i in reversed(range(3)):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)[:, 0]


def load():
    folds = pd.read_csv(C.OUT / "cv_cities.csv", dtype={"ags": str})[["ags", "city", "fold"]]
    data = {}
    for r in folds.itertuples():
        X, names = city_stack(r.ags)
        y, inside = target(r.ags)
        data[r.ags] = dict(X=X, y=y, inside=inside, name=r.city, fold=r.fold)
    return data, folds


def stats(data, train):
    allx = np.concatenate([data[a]["X"].reshape(data[a]["X"].shape[0], -1) for a in train], 1)
    return np.nanmean(allx, 1), np.nanstd(allx, 1) + 1e-6


def prep(X, mu, sd):
    x = (X - mu[:, None, None]) / sd[:, None, None]
    valid = np.all(np.isfinite(x), 0)
    return np.concatenate([np.nan_to_num(x), valid[None].astype("float32")]).astype("float32")


def batch(xs, data, train):
    xb, yb = [], []
    while len(xb) < BATCH:
        a = train[rng.integers(len(train))]
        x, y = xs[a], data[a]["y"]
        H, W = y.shape
        if H < P or W < P:
            continue
        i, j = rng.integers(0, H - P + 1), rng.integers(0, W - P + 1)
        t = y[i:i + P, j:j + P]
        if np.isfinite(t).mean() < 0.5:
            continue
        xp, tp = x[:, i:i + P, j:j + P], t
        if rng.random() < 0.5:                      # flips: the target has no preferred direction
            xp, tp = xp[:, :, ::-1], tp[:, ::-1]
        if rng.random() < 0.5:
            xp, tp = xp[:, ::-1], tp[::-1]
        xb.append(xp.copy()); yb.append(tp.copy())
    return torch.from_numpy(np.stack(xb)), torch.from_numpy(np.stack(yb))


def masked_mse(p, y):
    m = torch.isfinite(y)
    return ((p[m] - y[m]) ** 2).mean()


@torch.no_grad()
def predict(model, x):
    model.eval()
    H, W = x.shape[1:]
    ph, pw = (-H) % 8, (-W) % 8
    t = F.pad(torch.from_numpy(x)[None], (0, pw, 0, ph), mode="reflect")
    return model(t)[0, :H, :W].numpy()


def r2(o, p):
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)


def fit(data, train, tag):
    """Train on `train` minus its first 6 cities, early-stop on those 6. Return model, mu, sd."""
    val, train_fit = train[:6], train[6:]
    mu, sd = stats(data, train_fit)
    xs = {a: prep(data[a]["X"], mu, sd) for a in data}
    model = UNet(xs[train[0]].shape[0])
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, best_state, t0 = np.inf, None, time.time()
    for ep in range(EPOCHS):
        model.train()
        for _ in range(STEPS):
            xb, yb = batch(xs, data, train_fit)
            loss = masked_mse(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        vl = []
        for a in val:
            p, y = predict(model, xs[a]), data[a]["y"]
            m = np.isfinite(y) & data[a]["inside"]
            vl.append(np.mean((p[m] - y[m]) ** 2))
        v = float(np.mean(vl))
        if v < best:
            best, best_state = v, {n: t.clone() for n, t in model.state_dict().items()}
        print(f"fold {tag} ep {ep:2d} loss {loss.item():.3f} val_mse {v:.3f}  {time.time() - t0:5.0f}s", flush=True)
    model.load_state_dict(best_state)
    return model, mu, sd, xs


def main():
    data, folds = load()
    if os.environ.get("FINAL"):
        model, mu, sd, _ = fit(data, list(data), "final")
        torch.save(dict(state=model.state_dict(), mu=mu, sd=sd), C.OUT / "unet_final.pt")
        return
    rows = []
    for k in sorted(folds.fold.unique()):
        test = list(folds.ags[folds.fold == k]); train = [a for a in data if a not in test]
        model, mu, sd, xs = fit(data, train, k)
        torch.save(model.state_dict(), C.OUT / f"unet_fold{k}.pt")
        for a in test:
            d = data[a]
            p = predict(model, xs[a]).astype("float32")
            p[~np.all(np.isfinite(d["X"]), 0)] = np.nan
            np.save(C.OUT / "preds" / f"unet_{a}.npy", p)
            m = np.isfinite(d["y"]) & d["inside"] & np.isfinite(p)
            o, q = d["y"][m], p[m]
            rows.append(dict(fold=k, city=d["name"], ags=a, r2_unet=r2(o, q),
                             rmse_unet=np.sqrt(np.mean((o - q) ** 2)), r_unet=np.corrcoef(o, q)[0, 1]))
        print(pd.DataFrame(rows).query("fold == @k")[["city", "r2_unet", "rmse_unet"]].round(2).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(C.OUT / "cv_cities_unet.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
