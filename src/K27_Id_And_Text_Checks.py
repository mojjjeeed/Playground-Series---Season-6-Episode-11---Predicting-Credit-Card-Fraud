"""Leak-style checks on the raw files (signal that every member would miss):
1. does the row id carry fraud signal (alone, and beyond the stack)?
2. does the raw CSV text keep formatting (trailing zeros, decimal counts) that parsing as float throws away?
Run with:  .venv/bin/python -I src/K27_Id_And_Text_Checks.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
raw = pd.read_csv(os.path.join(ROOT, "train.csv"), dtype=str, keep_default_na=False)
raw_te = pd.read_csv(os.path.join(ROOT, "test.csv"), dtype=str, keep_default_na=False)
y = raw.is_fraud.astype(float).astype(int).to_numpy()
ids = raw.id.astype(float).astype(np.int64).to_numpy()
oof = np.load(os.path.join(ROOT, "submissions", "mega_v1_oof.npy"))

print(f"train ids {ids.min()}..{ids.max()} | test ids {raw_te.id.astype(float).astype(np.int64).min()}..{raw_te.id.astype(float).astype(np.int64).max()} | train sorted by id: {bool(np.all(np.diff(ids) > 0))}")
print(f"AUC of id alone {roc_auc_score(y, ids):.5f}")
b = pd.qcut(ids, 20, labels=False)
tab = pd.crosstab(b, y)
print("fraud rate by id twentile:", " ".join(f"{v:.4f}" for v in tab[1] / tab.sum(1)), f"| chi2 p {chi2_contingency(tab)[1]:.3g}")
q = pd.qcut(oof, 10, labels=False, duplicates="drop")
res = y - 1 / (1 + np.exp(-(oof - np.log(1 / y.mean() - 1) * 0)))  # sign only matters below
top = q >= 8
print(f"within the stack's top 20%: AUC of id {roc_auc_score(y[top], ids[top]):.5f} (0.5 = no signal)")

for c in raw.columns:
    if c in ("id", "is_fraud"):
        continue
    s, t = raw[c], raw_te[c]
    if not s.str.fullmatch(r"-?\d+(\.\d+)?").all():
        print(f"{c:30s} text values, e.g. {s.unique()[:4].tolist()}")
        continue
    dec = s.str.extract(r"\.(\d+)$")[0].fillna("")
    nd = dec.str.len()
    tz = dec.str.endswith("0")
    lead = s.str.match(r"-?0\d")
    extra = ""
    if tz.any() or lead.any():
        extra = f" | trailing-zero values {int(tz.sum())} (fraud rate {y[tz.to_numpy()].mean():.4f}) leading zeros {int(lead.sum())}"
    print(f"{c:30s} decimals {dict(nd.value_counts().sort_index())}{extra}")
