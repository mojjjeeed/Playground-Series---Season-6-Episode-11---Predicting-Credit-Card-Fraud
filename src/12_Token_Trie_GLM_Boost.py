"""Own model family: GPT-2 BPE token-trie target encodings -> GLM -> shallow trees boosted from the GLM's logit.

The competition rows were written by a GPT-2 (GReaT) one BPE token at a time: `account_balance_usd is 1269.35` is the token
sequence " 12" "69" "." "35", each chosen given the label-first prefix. So the fraud rate is encoded per token path. For every
numeric column we target-encode
  - every token PREFIX of the value (" 12", " 12|69", " 12|69|.", full value), i.e. the generator's trie, and
  - every token at its POSITION alone ("69" as 2nd token, "35" as last token),
plus the full value of every other column. Encodings are cross-fitted inside each training fold (sklearn TargetEncoder,
cv=5), validation / test rows use the fold's training rows only.

Members written (same StratifiedKFold(5, shuffle, 42) split as every own model):
  oof/tt_glm_{oof,test}.npy        logistic regression on the encoding logits (+ one-hot low-cardinality values)
  oof/tt_glmboost_{oof,test}.npy   4-leaf LightGBM on raw + encodings, init_score = the GLM's logit
Usage: python src/12_Token_Trie_GLM_Boost.py [--folds 0,1,2,3,4] [--smooth 20]
"""
import argparse
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OOF = os.path.join(ROOT, "oof")
PARTS = os.path.join(ROOT, "artifacts", "tt_parts")
TARGET = "is_fraud"


def value_str(s):
    if s.dtype == bool:
        return np.where(s.to_numpy(), "True", "False").astype(object)
    if s.dtype.kind == "f":
        return np.array([str(float(v)) for v in s], dtype=object)
    if s.dtype.kind in "iu":
        return np.array([str(int(v)) for v in s], dtype=object)
    return s.astype(str).to_numpy(dtype=object)


def token_keys(frame):
    """Label-free keys: per column the full value, and for multi-token values every token prefix and every token alone."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    keys = {}
    for c in frame.columns:
        vs = value_str(frame[c])
        codes, uniq = pd.factorize(vs)
        keys[f"v|{c}"] = codes
        toks = [tok.convert_ids_to_tokens(tok(" " + u)["input_ids"]) for u in uniq]
        depth = max(len(t) for t in toks)
        if depth < 2:
            continue
        for d in range(1, depth):                                     # proper prefixes (full value is v|c)
            pref = np.array(["|".join(t[:d]) if len(t) > d else "|".join(t) + "$" for t in toks], dtype=object)
            keys[f"p{d}|{c}"] = pd.factorize(pref)[0][codes]
        for d in range(1, depth):                                     # token at position d alone (0-based, d >= 1)
            alone = np.array([t[d] if len(t) > d else "<none>" for t in toks], dtype=object)
            keys[f"t{d}|{c}"] = pd.factorize(alone)[0][codes]
        last = np.array([t[-1] for t in toks], dtype=object)
        keys[f"last|{c}"] = pd.factorize(last)[0][codes]
        ntok = np.array([len(t) for t in toks])
        keys[f"len|{c}"] = ntok[codes]
    K = pd.DataFrame(keys)
    # drop exact duplicate key columns (e.g. last token == token at the last position for fixed-length values)
    sig = {c: pd.util.hash_array(K[c].to_numpy()).sum() for c in K.columns}
    keep, seen = [], set()
    for c in K.columns:
        if sig[c] not in seen:
            keep.append(c)
            seen.add(sig[c])
    return K[keep]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--smooth", type=float, default=20.0)
    ap.add_argument("--C", type=float, default=0.3)
    a = ap.parse_args()
    os.makedirs(PARTS, exist_ok=True)
    t0 = time.time()
    tr = pd.read_csv(os.path.join(ROOT, "train.csv"))
    te = pd.read_csv(os.path.join(ROOT, "test.csv"))
    y = tr[TARGET].astype(int).to_numpy()
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    n_tr = len(tr)
    frame = pd.concat([tr[cols], te[cols]], ignore_index=True)
    K = token_keys(frame)
    print(f"{K.shape[1]} keys: {list(K.columns)}", flush=True)
    num = [c for c in cols if frame[c].dtype.kind in "fi"]
    raw = frame[num].astype(np.float32).copy()
    for c in cols:
        if c not in num:
            raw[c] = pd.factorize(value_str(frame[c]))[0].astype(np.float32)
    low = [c for c in cols if frame[c].nunique() <= 64]
    onehot = pd.get_dummies(frame[low].astype(str), sparse=False).astype(np.float32).to_numpy()
    f = np.zeros(n_tr, np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr), y)):
        f[va] = k
    Kv = K.to_numpy()
    te_idx = np.arange(n_tr, len(frame))

    for k in [int(x) for x in a.folds.split(",")]:
        out = os.path.join(PARTS, f"f{k}.npz")
        if os.path.exists(out):
            continue
        tk = time.time()
        fit, val = np.flatnonzero(f != k), np.flatnonzero(f == k)
        enc = TargetEncoder(target_type="binary", smooth=a.smooth, cv=5, shuffle=True, random_state=k)
        E_fit = logit(enc.fit_transform(Kv[fit], y[fit]))
        E_val, E_te = logit(enc.transform(Kv[val])), logit(enc.transform(Kv[te_idx]))
        mu, sd = E_fit.mean(0), E_fit.std(0) + 1e-9
        Z = lambda E, rows: np.hstack([(E - mu) / sd, onehot[rows]])  # noqa: E731
        glm = LogisticRegression(C=a.C, max_iter=3000, tol=1e-6).fit(Z(E_fit, fit), y[fit])
        g_fit, g_val, g_te = (glm.decision_function(Z(E, r)) for E, r in ((E_fit, fit), (E_val, val), (E_te, te_idx)))
        print(f"fold {k}: GLM AUC {roc_auc_score(y[val], g_val):.6f} ({time.time() - tk:.0f}s)", flush=True)
        X = lambda E, rows: np.hstack([raw.to_numpy()[rows], E]).astype(np.float32)  # noqa: E731
        params = dict(objective="binary", learning_rate=0.03, num_leaves=4, min_child_samples=200, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=k, num_threads=os.cpu_count())
        dtr = lgb.Dataset(X(E_fit, fit), y[fit], init_score=g_fit)
        dva = lgb.Dataset(X(E_val, val), y[val], init_score=g_val, reference=dtr)
        bst = lgb.train(params, dtr, 6000, valid_sets=[dva], callbacks=[lgb.early_stopping(300, verbose=False)])
        b_val = g_val + bst.predict(X(E_val, val), raw_score=True, num_iteration=bst.best_iteration)
        b_te = g_te + bst.predict(X(E_te, te_idx), raw_score=True, num_iteration=bst.best_iteration)
        print(f"fold {k}: GLM-boost AUC {roc_auc_score(y[val], b_val):.6f} ({bst.best_iteration} rounds, "
              f"{time.time() - tk:.0f}s)", flush=True)
        np.savez(out, val=val, glm_val=g_val, glm_te=g_te, gb_val=b_val, gb_te=b_te)

    parts = [os.path.join(PARTS, f"f{k}.npz") for k in range(5)]
    if all(os.path.exists(p) for p in parts):
        for name, kv, kt in (("tt_glm", "glm_val", "glm_te"), ("tt_glmboost", "gb_val", "gb_te")):
            o, t = np.zeros(n_tr), np.zeros(len(te))
            for p in parts:
                z = np.load(p)
                o[z["val"]] = z[kv]
                t += z[kt] / 5
            np.save(os.path.join(OOF, f"{name}_oof.npy"), o)
            np.save(os.path.join(OOF, f"{name}_test.npy"), t)
            print(f"{name}: OOF AUC {roc_auc_score(y, o):.6f}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
