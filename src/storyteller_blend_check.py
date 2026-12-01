"""Honest blend test for the Storyteller-lite pilot (fold 0).

Blend = rank(LGBM) + w * rank(Storyteller). The weight w is chosen on one random half of the evaluation rows and
scored on the other half (and vice versa), repeated over many random splits, so the reported gain is not inflated by
picking w on the same rows it is judged on.
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

y = pd.read_csv("train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
ev, story = np.load("artifacts/storyteller_lite_fold0_eval.npy").T
ev = ev.astype(int); yv = y[ev]
lgbm = np.load("oof/lgbm_digits_h10_5seed_oof.npy")[ev]
r_l, r_s = rankdata(lgbm) / len(ev), rankdata(story) / len(ev)
W = np.linspace(0, 1.5, 31)

print(f"eval rows {len(ev)} (fraud {yv.sum()})  LGBM {roc_auc_score(yv, lgbm):.5f}  Storyteller {roc_auc_score(yv, story):.5f}  "
      f"rank corr {np.corrcoef(r_l, r_s)[0, 1]:.3f}")
print("in-sample curve (optimistic):", {round(w, 2): round(roc_auc_score(yv, r_l + w * r_s), 5) for w in W[::5]})
rng = np.random.default_rng(0); gains = []
for _ in range(200):
    m = rng.random(len(ev)) < 0.5
    for a, b in ((m, ~m), (~m, m)):
        w = W[np.argmax([roc_auc_score(yv[a], r_l[a] + w_ * r_s[a]) for w_ in W])]
        gains.append(roc_auc_score(yv[b], r_l[b] + w * r_s[b]) - roc_auc_score(yv[b], r_l[b]))
gains = np.array(gains)
print(f"HONEST blend gain over LGBM (weight picked on the other half): mean {gains.mean():+.5f}, "
      f"std {gains.std():.5f}, positive in {np.mean(gains > 0):.0%} of splits")
