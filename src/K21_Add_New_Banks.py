"""Inspect (no pickles) the banks published after the K16 pool was built and report each array's OOF AUC.

Run with:  .venv/bin/python -I src/K21_Add_New_Banks.py
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.path.join(ROOT, "external", "dataset")
y = pd.read_csv(os.path.join(ROOT, "train.csv"), usecols=["is_fraud"]).is_fraud.astype(int).to_numpy()
for d in ["monya1__s6e11-34m-lm-oof-pack", "megayak__s6e11-target-first-lm",
          "azizdzhon__bpe-token-fraud-10-fold-oof-and-gpt-2-tokenizer", "mayankraaz__s6e11-fraud-lab-reproducible-predictions"]:
    print("==", d)
    for p in sorted(glob.glob(os.path.join(D, d, "**", "*"), recursive=True)):
        if p.endswith(".npz"):
            z = np.load(p, allow_pickle=False)
            for k in z.files:
                try:
                    a = z[k]
                except ValueError as e:
                    print("  ", k, "not loaded:", e)
                    continue
                extra = ""
                if a.ndim >= 1 and a.shape[0] == len(y) and a.dtype.kind == "f":
                    m = a if a.ndim == 2 else a[:, None]
                    v = [roc_auc_score(y, m[:, j]) for j in range(m.shape[1])]
                    extra = f"AUC {min(v):.5f}..{max(v):.5f}"
                elif a.dtype.kind in "US" and a.size < 80:
                    extra = str(a.tolist())
                print("  ", k, a.shape, a.dtype, extra)
        elif p.endswith(".npy"):
            a = np.load(p, allow_pickle=False)
            print("  ", os.path.basename(p), a.shape, a.dtype, f"AUC {roc_auc_score(y, a.ravel()):.6f}" if a.size == len(y) and a.dtype.kind == "f" and np.isfinite(a).all() else "")
        elif p.endswith(".csv"):
            h = pd.read_csv(p, nrows=3)
            print("  ", os.path.basename(p), list(h.columns)[:12])
        elif p.endswith((".md", ".json")):
            print("  ", os.path.basename(p), "|", open(p).read()[:500].replace("\n", " "))
