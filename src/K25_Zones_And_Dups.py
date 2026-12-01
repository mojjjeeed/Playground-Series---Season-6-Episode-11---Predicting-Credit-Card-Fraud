"""Two checks that CV can validate:
1. Exact duplicate rows: within train (label agreement), train-test overlap.
2. Fraud-free 'staircase' zones: a row (v, r) is in the zone if no fraud has velocity <= v/m AND merchant risk <= r/m
   (the widest region of the kind the public 4-shape rule picks from). Variants by risk-flag level. Validated by
   building the zone from 4 folds' frauds and scoring the 5th fold, against the 4-shape rule at the same margin.
Run with:  .venv/bin/python -I src/K25_Zones_And_Dups.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
tr = pd.read_csv(os.path.join(ROOT, "train.csv"))
te = pd.read_csv(os.path.join(ROOT, "test.csv"))
y = tr.is_fraud.astype(int).to_numpy()
f = np.zeros(len(y), int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    f[va] = k

# 1. duplicates
feat = [c for c in tr.columns if c not in ("id", "is_fraud")]
h_tr = pd.util.hash_pandas_object(tr[feat], index=False).to_numpy()
h_te = pd.util.hash_pandas_object(te[feat].astype(tr[feat].dtypes.to_dict()), index=False).to_numpy()
g = pd.DataFrame({"h": h_tr, "y": y}).groupby("h").y.agg(["sum", "count"])
g = g[g["count"] > 1]
s, n = g["sum"].to_numpy(), g["count"].to_numpy()
print(f"train rows in exact-duplicate groups: {int(n.sum())} ({len(g)} groups)"
      + (f" | P(duplicate is fraud | row is fraud) {np.sum(s * (s - 1)) / max(np.sum(s * (n - 1)), 1):.3f} vs base {y.mean():.4f}" if len(g) else ""))
print(f"test rows with an exact copy in train: {int(np.isin(h_te, h_tr).sum())} | duplicates within test: {int(pd.Series(h_te).duplicated().sum())}")

# 2. zones
FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
v, r = tr.velocity_score.to_numpy(float), tr.merchant_risk_score.to_numpy(float)
lev = (tr[FLAGS].astype(float) > 0).sum(1).to_numpy()
print("NaN in velocity / merchant risk:", int(np.isnan(v).sum()), int(np.isnan(r).sum()))
oof = np.load(os.path.join(ROOT, "submissions", "mega_v1_oof.npy"))


def stair(vf, rf, vq, rq, m):
    """rows (vq, rq) with no fraud at (<= vq/m, <= rq/m)  <=>  rq < m * min{rf : vf <= vq/m}"""
    if len(vf) == 0:
        return np.ones(len(vq), bool)
    o = np.argsort(vf)
    vs, rs = vf[o], np.minimum.accumulate(rf[o])
    i = np.searchsorted(vs, vq / m, side="right")
    return rq < np.where(i > 0, m * rs[np.maximum(i - 1, 0)], np.inf)


def zone(kind, fr, m):
    """zone over all train rows, built from the frauds in boolean mask fr"""
    if kind == "4shapes":
        clean = lev == 0
        Z = np.zeros(len(y), bool)
        for sh in [np.ones(len(y), bool), v <= 4.1, clean & (v <= 4.1), clean & (v <= 6.0)]:
            Z |= sh & (r < m * r[fr & sh].min())
        return Z
    Z = stair(v[fr], r[fr], v, r, m)                                        # all rows vs all frauds
    for L in ([0] if kind == "stair_clean" else [0, 1] if kind == "stair_lev01" else [0, 1, 2]):
        rows, frs = lev == L, fr & (lev <= L)
        Z[rows] |= stair(v[frs], r[frs], v[rows], r[rows], m)
    return Z


best = None
for kind in ["4shapes", "stair_clean", "stair_lev01", "stair_lev012"]:
    for m in [0.95, 0.9, 0.85, 0.8]:
        d, leak, size = [], 0, 0
        for k in range(5):
            b = f == k
            Z = zone(kind, (f != k) & (y == 1), m) & b
            leak += int(y[Z].sum())
            size += int(Z.sum())
            o2 = np.where(Z, oof - 1e3, oof)
            d.append(roc_auc_score(y[b], o2[b]) - roc_auc_score(y[b], oof[b]))
        print(f"{kind:13s} m {m:.2f} | held-out zone rows {size:6d} frauds {leak} | per-fold "
              + " ".join(f"{x * 1e5:+5.1f}" for x in d) + f" | mean {np.mean(d) * 1e5:+.1f}e-5 | min {min(d) * 1e5:+.1f}", flush=True)
