"""Is the 34-model pack a clean OOF? Fold-wise AUC, calibration per fold, relation of oof_prob to oof_logit.
Run with:  .venv/bin/python -I src/K22_Check_Monya.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
y = pd.read_csv(os.path.join(ROOT, "train.csv"), usecols=["is_fraud"]).is_fraud.astype(int).to_numpy()
z = np.load(os.path.join(ROOT, "external", "dataset", "monya1__s6e11-34m-lm-oof-pack", "monya1_34m_lm_stack.npz"))
f = np.zeros(len(y), int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    f[va] = k
mine = np.load(os.path.join(ROOT, "submissions", "mega_v1_oof.npy"))
for key in ["oof_logit", "oof_prob"]:
    p = z[key].astype(float)
    print(key, f"{roc_auc_score(y, p):.6f}", "folds", " ".join(f"{roc_auc_score(y[f == k], p[f == k]):.6f}" for k in range(5)),
          f"| rank corr with mine {spearmanr(p, mine).statistic:.5f} | range {p.min():.4g}..{p.max():.4g}")
print("mine     ", f"{roc_auc_score(y, mine):.6f}", "folds", " ".join(f"{roc_auc_score(y[f == k], mine[f == k]):.6f}" for k in range(5)))
print("spearman logit vs prob: train", round(spearmanr(z["oof_logit"], z["oof_prob"]).statistic, 6),
      "test", round(spearmanr(z["test_logit"], z["test_prob"]).statistic, 6))
