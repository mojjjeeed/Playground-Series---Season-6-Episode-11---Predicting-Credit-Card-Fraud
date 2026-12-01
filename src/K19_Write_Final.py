"""Write the K18 blends as submission files (before the zone floor of K15).

mega_v1  = rank-logit mean of: all-member rank-logit stack, all-member probit stack, 12-subset bag
mega_cln = the same stacker without distilled / pseudo-labelled / 10-fold members

Run with:  .venv/bin/python -I src/K19_Write_Final.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
M, SUB = os.path.join(ROOT, "artifacts", "mega"), os.path.join(ROOT, "submissions")
y = pd.read_csv(os.path.join(ROOT, "train.csv"), usecols=["is_fraud"]).is_fraud.astype(int).to_numpy()
ids = pd.read_csv(os.path.join(ROOT, "test.csv"), usecols=["id"]).id


def lr(v):
    u = (rankdata(v) - 0.5) / len(v)
    return np.log(u / (1 - u))


old = pd.read_csv(os.path.join(SUB, "pooled_v2_zones.csv")).is_fraud
for out, parts in {"mega_v1": ["all_ranklogit_l50", "all_probit_l100", "bag"],
                   "mega_cln": ["clean_ranklogit_l100", "clean_probit_l100"]}.items():
    oof, test = (sum(lr(np.load(os.path.join(M, f"{p}_{side}.npy"))) for p in parts) / len(parts) for side in ("oof", "test"))
    p = (rankdata(test) - 0.5) / len(test)
    np.save(os.path.join(SUB, f"{out}_oof.npy"), oof)
    pd.DataFrame({"id": ids, "is_fraud": p}).to_csv(os.path.join(SUB, f"{out}.csv"), index=False)
    print(out, f"CV {roc_auc_score(y, oof):.6f} | rank corr with pooled_v2 on test {spearmanr(p, old).statistic:.5f}")
