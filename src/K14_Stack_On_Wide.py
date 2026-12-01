"""Does a new own member add to the strongest stack?  Nested test, same 5 folds, no public files in the new members.

Base = goodpjw2008's wide-LM-stack nested OOF (its own out-of-fold output, one number per training row) and its test column.
New members = own K9/K13 language-model parts under external/output/mojjeed__*/parts (assembled like K10_Own_Stack).
For each held-out fold k: rank-logit every column within its fold, fit L2 logistic regression on the other four folds
([base] vs [base + members]), score fold k. Reports the paired gain per fold, so a +1e-5 gain is not mistaken for noise.

Usage: python src/K14_Stack_On_Wide.py [--only regex] [--C 1.0]
"""
import argparse, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import K10_Own_Stack as K10                                       # noqa: E402

ART = f"{ROOT}/external/dataset/goodpjw2008__s6e11-fraud-series-artifacts"


def rank_logit(v, f):
    o = np.zeros(len(v))
    for k in np.unique(f):
        m = f == k
        o[m] = norm.ppf((rankdata(v[m]) - 0.5) / m.sum())
    return o


def nested(X, y, f, C):
    oof = np.zeros(len(y))
    for k in range(5):
        a, b = f != k, f == k
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
        m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((X[a] - mu) / sd, y[a])
        oof[b] = m.decision_function((X[b] - mu) / sd)
    return oof, [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--glob_own", default="gpt2|neo|cgpt|cneo|c[a-z0-9]+(tf|any|last)")
    a = ap.parse_args()
    tr = pd.read_csv(f"{ROOT}/train.csv", usecols=["is_fraud"]); y = tr.is_fraud.astype(int).to_numpy()
    f = K10.folds(y)
    base = rank_logit(np.load(f"{ART}/wide_lm_stack_nested.npy"), f)
    n_te = 299984
    pairs = [p for p in K10.gpt_pairs(len(y), n_te, y, f) if re.search(a.only, p[0])]
    print(f"base (wide LM stack) AUC {roc_auc_score(y, base):.6f}; candidate own members: {[p[0] for p in pairs]}")
    b_oof, b_f = nested(base[:, None], y, f, a.C)
    print(f"base alone through the same procedure: mean fold AUC {np.mean(b_f):.6f}")
    cols = {name: rank_logit(o, f) for name, o, _ in pairs}
    for name, v in cols.items():
        o, fa = nested(np.c_[base, v], y, f, a.C)
        d = np.array(fa) - np.array(b_f)
        print(f"  + {name:22s} single AUC {roc_auc_score(y, v):.6f} | gain {d.mean()*1e5:+6.2f}e-5 (folds up {int((d>0).sum())}/5, t={d.mean()/(d.std(ddof=1)/np.sqrt(5)+1e-12):+.1f})")
    if len(cols) > 1:
        X = np.c_[base, np.stack(list(cols.values()), 1)]
        o, fa = nested(X, y, f, a.C)
        d = np.array(fa) - np.array(b_f)
        print(f"  + ALL {len(cols)} members: gain {d.mean()*1e5:+6.2f}e-5 (folds up {int((d>0).sum())}/5)")


if __name__ == "__main__":
    main()
