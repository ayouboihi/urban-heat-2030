import importlib.util
from pathlib import Path

import numpy as np

from src.features import FEATURES
from src.scenario import IX, apply_lc

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def stack(ny=30, nx=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((len(FEATURES), ny, nx)).astype("float32")
    share = rng.dirichlet(np.ones(6), (ny, nx)).transpose(2, 0, 1)        # land-cover shares sum to 1
    for i, k in enumerate(("wc_built", "wc_tree", "wc_grass", "wc_crop", "wc_water", "wc_bare")):
        X[IX[k]] = share[i]
    for k in ("built", "tree", "grass"):                                    # neighbourhoods as in 04_static
        from src.scenario import nbr
        X[IX[f"wc_{k}_300m"]] = nbr(X[IX[f"wc_{k}"]], 3)
        X[IX[f"wc_{k}_1km"]] = nbr(X[IX[f"wc_{k}"]], 11)
    return X


def test_apply_lc_zero_change_is_identity():
    X = stack()
    assert np.allclose(apply_lc(X, 0, 0), X, atol=1e-6)


def test_apply_lc_keeps_shares_summing_to_one():
    X = stack()
    Y = apply_lc(X, 0.2, 0.1)
    tot = sum(Y[IX[k]] for k in ("wc_built", "wc_tree", "wc_grass", "wc_crop", "wc_water", "wc_bare"))
    assert np.all(tot <= 1 + 1e-5) and np.all(Y[IX["wc_built"]] >= X[IX["wc_built"]] - 1e-6)
    assert np.all(Y[IX["lulc_built"]] >= X[IX["lulc_built"]] - 1e-6)     # LULC moves with WorldCover


def test_apply_lc_nan_does_not_spread():
    X = stack(); X[:6, 3, 3] = np.nan                                      # one missing cell (as in Hamburg)
    Y = apply_lc(X, 0, 0)
    assert np.isfinite(Y[IX["wc_built_1km"]]).all()


def test_reference_fit_recovers_lapse_rate():
    suhi = load_script("06_suhi")
    rng = np.random.default_rng(1)
    elev = rng.uniform(100, 600, 5000); lst = 30 - 0.005 * elev + rng.normal(0, .3, 5000)
    a, b, n = suhi.fit_reference(lst, elev, np.ones(5000, bool), np.full(5000, .7))
    assert abs(b + 0.005) < 5e-4 and abs(a - 30) < .3 and n == 5000
