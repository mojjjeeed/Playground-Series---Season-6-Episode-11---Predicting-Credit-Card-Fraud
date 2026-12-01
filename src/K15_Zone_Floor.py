"""Zero-fraud zone floor: move test rows from fraud-free feature regions below all other rows.

The four rule shapes are the public ones (monya1 / daoviet); the merchant-risk thresholds are re-derived here from
train labels as MARGIN x (lowest merchant risk of any fraud in that shape). Order inside each group is kept.
Held-out check (thresholds from 4 folds, scored on the 5th), margin 0.9: own_stack_v3 +4.8e-5, pooled_v1 +3.2e-5,
5/5 folds up. Margin 1.0 let 2 held-out frauds into the zone and lost on that fold.

Usage: python src/K15_Zone_Floor.py own_stack_v3 own_stack_v4      (names inside submissions/, without extension)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MARGIN = 0.9
FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def shapes(df):
    v = df.velocity_score.to_numpy()
    clean = (df[FLAGS].astype(float) == 0).all(axis=1).to_numpy()
    return [np.ones(len(df), bool), v <= 4.1, clean & (v <= 4.1), clean & (v <= 6.0)]


def floor(score, zone):
    u = (rankdata(score) - 0.5) / len(score)
    u[zone] -= 1.0
    return (rankdata(u) - 0.5) / len(u)


def main(src, dst):
    tr = pd.read_csv(os.path.join(ROOT, "train.csv"))
    te = pd.read_csv(os.path.join(ROOT, "test.csv"))
    y = tr.is_fraud.astype(int).to_numpy()
    r_tr, r_te = tr.merchant_risk_score.to_numpy(), te.merchant_risk_score.to_numpy()
    z_tr, z_te = np.zeros(len(tr), bool), np.zeros(len(te), bool)
    for s_tr, s_te in zip(shapes(tr), shapes(te)):
        t = MARGIN * np.nanmin(r_tr[s_tr & (y == 1)])
        z_tr |= s_tr & (r_tr < t)
        z_te |= s_te & (r_te < t)
        print(f"  threshold {t:.3f}")
    sub = pd.read_csv(os.path.join(ROOT, "submissions", f"{src}.csv"))
    assert (sub.id.to_numpy() == te.id.to_numpy()).all()
    oof = np.load(os.path.join(ROOT, "submissions", src.replace("_wide_plus_owngpt2", "") + "_oof.npy")).ravel()
    new_oof = floor(oof, z_tr)
    print(f"zone rows: train {z_tr.sum()} (frauds {y[z_tr].sum()}), test {z_te.sum()}")
    print(f"OOF AUC {roc_auc_score(y, oof):.6f} -> {roc_auc_score(y, new_oof):.6f} (in-sample thresholds)")
    p = floor(sub.is_fraud.to_numpy(), z_te)
    assert p[z_te].max() < p[~z_te].min() and np.isfinite(p).all()
    np.save(os.path.join(ROOT, "submissions", f"{dst}_oof.npy"), new_oof)
    sub.assign(is_fraud=p).to_csv(os.path.join(ROOT, "submissions", f"{dst}.csv"), index=False)
    print("wrote", f"submissions/{dst}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
