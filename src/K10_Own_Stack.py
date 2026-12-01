"""Own-models-only level-2 stack (Chris Deotte's stack.py recipe): one L2 logistic regression on the logits of every OWN
OOF / test pair, same 5 folds as the level-1 models; test = mean of the 5 fold stackers.

No public OOF banks, no public submission files: members come only from
  oof/                                                  (local own models)
  external/output/mojjeed__credit-card-majeed/oof/      (own Kaggle GPU run K3)
  external/output/mojjeed__s6e11-k9-gpt-2-storyteller-tpu*/   (own GPT-2 Storyteller, assembled from fold parts)
  external/output/mojjeed__s6e11-k13-*/                       (own compact-format LM: label-anywhere / target-first, from fold parts)
  external/output/mojjeed__*/oof/                       (any later own Kaggle run)

Usage: python src/K10_Own_Stack.py [--C 1.0] [--exclude regex] [--out submissions/own_stack.csv]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def folds(y):
    from sklearn.model_selection import StratifiedKFold
    f = np.zeros(len(y), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        f[va] = k
    return f


def to_logits(o, t):
    if o.min() >= 0 and o.max() <= 1 and t.min() >= 0 and t.max() <= 1:
        f = lambda p: np.log(np.clip(p, 1e-15, 1 - 1e-15) / (1 - np.clip(p, 1e-15, 1 - 1e-15)))  # noqa: E731
        o, t = f(o), f(t)
    return np.clip(o, -30, 30), np.clip(t, -30, 30)


def _gpt_parts():
    """{tag: {fold: path to <tag>_f<k>_oof_scores.npy or <tag>_f<k>_oof.npy}} from every own K9 run output."""
    parts = {}
    dirs = [d for pat in ("mojjeed__s6e11-k9-*", "mojjeed__s6e11-k13-*")           # K9 (long format) and K13 (compact format)
            for d in glob.glob(os.path.join(ROOT, "external", "output", pat))]
    for d in sorted(dirs):
        for p in glob.glob(os.path.join(d, "**", "*_f[0-4]_oof*.npy"), recursive=True):
            m = re.search(r"([a-z0-9]+)_f(\d)_oof(_scores)?\.npy$", os.path.basename(p))
            if m:
                parts.setdefault(m.group(1), {})[int(m.group(2))] = p
    return parts


def gpt_pairs(n_tr, n_te, y=None, f=None):
    """Assemble every K9 GPT member once all 5 folds exist: LLR members from *_oof_scores.npy ([n, K, 2]: mean of per-order
    LLRs, and log-sum-exp pooling for the label-first / anywhere readouts) and the field-reweighting head from *fields*."""
    out = []
    for tag, parts in sorted(_gpt_parts().items()):
        if sorted(parts) != [0, 1, 2, 3, 4]:
            print(f"{tag}: folds {sorted(parts)} only, not stacked yet")
            continue
        if tag.endswith("fields"):
            if y is not None:
                out += field_head(tag, parts, n_tr, n_te, y, f)
            continue
        pools = {"mean": lambda s: (s[..., 1] - s[..., 0]).mean(1)}
        if "last" not in tag:                       # also seed reruns such as cgpt2lasts2
            pools["lse"] = lambda s: np.logaddexp.reduce(s[..., 1], 1) - np.logaddexp.reduce(s[..., 0], 1)
        res = {k: (np.zeros(n_tr), np.zeros(n_te)) for k in pools}
        for k, p in parts.items():
            idx = np.load(p.replace("_oof_scores.npy", "_val_idx.npy"))
            so = np.load(p).astype(np.float64)
            st = np.load(p.replace("_oof_scores", "_test_scores")).astype(np.float64)
            for name, fn in pools.items():
                res[name][0][idx] = fn(so)
                res[name][1][:] += fn(st) / 5
        out += [(f"{tag}_{name}", o, t) for name, (o, t) in res.items()]
    return out


def field_head(tag, parts, n_tr, n_te, y, f):
    """Per-field GPT evidence [n, 24] -> 4-leaf LightGBM that re-weights the fields. The features of every train row are
    out-of-fold (made by the GPT fold model that did not see the row), so the head is cross-fitted on the same 5 folds:
    fit on 4 folds' features, predict the 5th; test = mean over the 5 heads of the mean GPT-fold test features."""
    import lightgbm as lgb
    F = None
    T = 0.0
    for k, p in parts.items():
        idx = np.load(p.replace("_oof.npy", "_val_idx.npy"))
        fo = np.load(p).astype(np.float32)
        if F is None:
            F = np.zeros((n_tr, fo.shape[1]), np.float32)
        F[idx] = fo
        T = T + np.load(p.replace("_oof.npy", "_test.npy")).astype(np.float32) / 5
    F = np.hstack([F, F.sum(1, keepdims=True)])
    T = np.hstack([T, T.sum(1, keepdims=True)])
    oof, test = np.zeros(n_tr), np.zeros(n_te)
    params = dict(objective="binary", learning_rate=0.03, num_leaves=4, min_child_samples=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0)
    for k in range(5):
        a, b = f != k, f == k
        init_a, init_b = F[a, -1], F[b, -1]                       # start from the plain sum of the fields
        bst = lgb.train(params, lgb.Dataset(F[a], y[a], init_score=init_a), 3000,
                        valid_sets=[lgb.Dataset(F[b], y[b], init_score=init_b)],
                        callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = init_b + bst.predict(F[b], raw_score=True, num_iteration=bst.best_iteration)
        test += (T[:, -1] + bst.predict(T, raw_score=True, num_iteration=bst.best_iteration)) / 5
    print(f"{tag}: sum-of-fields AUC {roc_auc_score(y, F[:, -1]):.6f} -> field head AUC {roc_auc_score(y, oof):.6f}")
    return [(f"{tag}_head", oof, test)]


def load_pairs(n_tr, n_te, exclude, y=None, f=None):
    pairs, seen = [], set()
    dirs = [os.path.join(ROOT, "oof")] + sorted(glob.glob(os.path.join(ROOT, "external", "output", "mojjeed__*", "oof")))
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
            name = os.path.basename(p)[:-8]
            tp = p[:-8] + "_test.npy"
            if not os.path.exists(tp) or name in seen or (exclude and re.search(exclude, name)):
                continue
            o, t = np.load(p).astype(np.float64).ravel(), np.load(tp).astype(np.float64).ravel()
            if len(o) != n_tr or len(t) != n_te or not (np.isfinite(o).all() and np.isfinite(t).all()):
                continue
            seen.add(name)
            pairs.append((name, o, t))
    pairs += [p for p in gpt_pairs(n_tr, n_te, y, f) if not (exclude and re.search(exclude, p[0]))]
    return pairs


def stack(Xo, Xt, y, f, C):
    oof, test, coefs = np.zeros(len(y)), np.zeros(len(Xt)), []
    for k in range(5):
        a, b = f != k, f == k
        mu, sd = Xo[a].mean(0), Xo[a].std(0) + 1e-12
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=10000, tol=1e-8).fit((Xo[a] - mu) / sd, y[a])
        oof[b] = m.decision_function((Xo[b] - mu) / sd)
        test += m.decision_function((Xt - mu) / sd) / 5
        coefs.append(m.coef_.ravel() / sd)
    return oof, test, np.mean(coefs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "submissions", "own_stack.csv"))
    a = ap.parse_args()
    tr = pd.read_csv(os.path.join(ROOT, "train.csv"), usecols=["id", "is_fraud"])
    te = pd.read_csv(os.path.join(ROOT, "test.csv"), usecols=["id"])
    y = tr.is_fraud.astype(int).to_numpy()
    f = folds(y)
    pairs = load_pairs(len(y), len(te), a.exclude, y, f)
    Xo, Xt = [], []
    print(f"{len(pairs)} own pairs:")
    for name, o, t in pairs:
        lo, lt = to_logits(o, t)
        Xo.append(lo)
        Xt.append(lt)
        print(f"  {name:40s} OOF AUC {roc_auc_score(y, lo):.6f}")
    Xo, Xt = np.stack(Xo, 1), np.stack(Xt, 1)
    oof, test, coef = stack(Xo, Xt, y, f, a.C)
    print(f"\nown stack (C={a.C}): CV AUC {roc_auc_score(y, oof):.6f} | folds "
          + " ".join(f"{roc_auc_score(y[f == k], oof[f == k]):.6f}" for k in range(5)))
    for (name, _, _), c in sorted(zip(pairs, coef), key=lambda z: -abs(z[1]))[:15]:
        print(f"  {c:+.4f}  {name}")
    np.save(a.out.replace(".csv", "_oof.npy"), oof)
    pd.DataFrame({"id": te.id, "is_fraud": 1 / (1 + np.exp(-test))}).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
