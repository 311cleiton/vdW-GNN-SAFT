#!/usr/bin/env python3
"""
gardas_coutinho.py  --  the physically based density correlation of the paper (Sections 2.4 and 3.3).

Gardas and Coutinho (Fluid Phase Equilib. 263 (2008) 26-32) write the density of an ionic liquid as

    rho = MW / (N_A * V * (a + b*T + c*P))

with V the volume of the ion pair and three coefficients a, b, c common to all ionic liquids. They
summed V from tabulated ion and group volumes. Here V is the van der Waals volume of the `vdW` column
(A^3 per ion pair), the descriptor of the volume-aware model, so that the correlation covers every
ionic liquid of the dataset. Equivalently,

    1/phi = a + b*T + c*P,    phi = N_A * 1e-24 * vdW * rho / (1000 * MW),

with phi the molar packing fraction of the paper's Section 2.1, T in K and P in kPa.

a, b and c are fitted on the training molecules (split == 'train' of train_val.csv), the rows the
baselines are fitted on: ordinary least squares on 1/phi gives the starting point, and Gauss-Newton
iterations on the relative density error, the quantity the MAPE measures, give the coefficients.
The correlation is then scored on every subset with the metrics of evaluate.py: point MAPE (Eq. 1),
molecule-level MAPE (Eq. 2), AAD, bias (predicted - experimental) and RMSE.

It needs only numpy and pandas.

    python scripts/gardas_coutinho.py [--json results/gardas_coutinho.json]

The last lines check the result against the paper (Section 3.3): a = 1.660, b = 1.586e-3 1/K,
c = -1.502e-6 1/kPa, and on the test set a point MAPE of 8.1 % and a molecule-level MAPE of 8.0 %.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
NA_E24 = 6.02214076e23 * 1e-24          # Avogadro constant x 1e-24 cm^3 per A^3

PAPER = {"a": 1.660, "b": 1.586e-3, "c": -1.502e-6, "test_point_MAPE": 8.1, "test_mol_MAPE": 8.0}


def inverse_phi(df: pd.DataFrame) -> np.ndarray:
    """1/phi of every measurement: the molar volume over N_A times the van der Waals volume"""
    return (1000.0 * df.MW_g_mol / (NA_E24 * df.vdW * df.density_kg_m3)).to_numpy()


def predict(df: pd.DataFrame, coef: np.ndarray) -> np.ndarray:
    a, b, c = coef
    return (1000.0 * df.MW_g_mol / (NA_E24 * df.vdW * (a + b * df.T_K + c * df.P_kPa))).to_numpy()


def fit(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([np.ones(len(train)), train.T_K.to_numpy(), train.P_kPa.to_numpy()])
    ols, *_ = np.linalg.lstsq(X, inverse_phi(train), rcond=None)
    # relative error r = rho_pred / rho_exp - 1 = K / (X @ coef) - 1, with K = 1/phi of the measurement
    K = inverse_phi(train)
    scale = np.array([1.0, 1e-3, 1e-6])                       # coefficient magnitudes, for conditioning
    coef = ols.copy()
    for _ in range(50):
        D = X @ coef
        r = K / D - 1.0
        J = -(K / D ** 2)[:, None] * X * scale
        step, *_ = np.linalg.lstsq(J, -r, rcond=None)
        coef = coef + step * scale
        if np.max(np.abs(step)) < 1e-12:
            break
    else:
        raise RuntimeError("Gauss-Newton did not converge")
    return ols, coef


def metrics(df: pd.DataFrame, pred: np.ndarray) -> dict:
    exp = df.density_kg_m3.to_numpy()
    ape = np.abs(pred - exp) / exp * 100.0
    return {"points": int(len(df)), "molecules": int(df.smiles.nunique()),
            "point_MAPE": float(ape.mean()),
            "mol_MAPE": float(pd.Series(ape).groupby(df.smiles.to_numpy()).mean().mean()),
            "AAD": float(np.abs(pred - exp).mean()), "bias": float((pred - exp).mean()),
            "RMSE": float(np.sqrt(((pred - exp) ** 2).mean()))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-val-csv", default=os.path.join(DATA, "train_val.csv"))
    ap.add_argument("--test-csv", default=os.path.join(DATA, "test1.csv"))
    ap.add_argument("--json", help="also write the coefficients and the metrics to this file")
    args = ap.parse_args()

    tv, te = pd.read_csv(args.train_val_csv), pd.read_csv(args.test_csv)
    tr, va = tv[tv.split == "train"], tv[tv.split == "val"]
    assert te.split.eq("test").all() and tv.vdW.notna().all() and te.vdW.notna().all()
    assert not set(tr.smiles) & set(te.smiles) and not set(va.smiles) & set(te.smiles), "splits overlap"

    ols, coef = fit(tr)
    out = {"fitted_on": f"split == 'train' of {os.path.basename(args.train_val_csv)}",
           "units": "T in K, P in kPa",
           "coefficients": dict(zip("abc", map(float, coef))),
           "coefficients_ols_start": dict(zip("abc", map(float, ols)))}
    print("1/phi = a + b*T + c*P  (T in K, P in kPa), fitted on the training molecules")
    print(f"  a = {coef[0]:.4f}   b = {coef[1]:.4e} 1/K   c = {coef[2]:.4e} 1/kPa")
    print(f"  {'subset':10s} {'points':>7s} {'ILs':>5s} {'point MAPE':>11s} {'mol MAPE':>9s} "
          f"{'AAD':>7s} {'bias':>7s} {'RMSE':>7s}   (%, kg/m3)")
    for name, df in (("train", tr), ("val", va), ("test", te)):
        m = metrics(df, predict(df, coef))
        out[name] = m
        print(f"  {name:10s} {m['points']:7d} {m['molecules']:5d} {m['point_MAPE']:11.2f} {m['mol_MAPE']:9.2f} "
              f"{m['AAD']:7.1f} {m['bias']:+7.1f} {m['RMSE']:7.1f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"  written {args.json}")

    # the paper's values, at the digits it reports
    got = {"a": round(float(coef[0]), 3), "b": round(float(coef[1]) * 1e3, 3) / 1e3,
           "c": round(float(coef[2]) * 1e6, 3) / 1e6,
           "test_point_MAPE": round(out["test"]["point_MAPE"], 1), "test_mol_MAPE": round(out["test"]["mol_MAPE"], 1)}
    bad = [k for k in PAPER if not np.isclose(got[k], PAPER[k], rtol=0, atol=abs(PAPER[k]) * 1e-9)]
    for k in PAPER:
        f = ".1f" if "MAPE" in k else ".4g"
        print(f"  [{'FAIL' if k in bad else 'OK  '}] {k:16s} {got[k]:{f}}  (paper {PAPER[k]:{f}})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
