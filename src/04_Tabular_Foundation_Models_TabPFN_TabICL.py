# %% [markdown]
# # 04 · Tabular Foundation Models — TabICL & TabPFN
#
# TFMs do in-context learning: no gradient training, the "fit" is just storing a context set, and prediction runs a
# pretrained transformer over (context + query). Context size is limited by memory/time, so per fold we build a
# **class-balanced context** sampled *only from that fold's training rows*:
# all-ish positives + a random sample of negatives. AUC is rank-based, so changing the class prior in the context
# does not hurt; it gives the model far more fraud examples to learn from.
#
# Leakage: the validation fold is never in the context. OOF covers every training row; to save compute, test is
# predicted by the first 2 fold contexts and averaged (each context drawn only from that fold's training rows).

# %%
import sys, time, warnings, os
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import numpy as np, pandas as pd, torch
from common import *

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

N_POS, N_NEG = 3000, 9000          # context per fold (set from the speed benchmark)
CHUNK = 20000                       # query rows per predict call (bounds memory)

def context_idx(train_mask, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(train_mask & (y == 1))[0]; neg = np.where(train_mask & (y == 0))[0]
    return np.r_[rng.choice(pos, min(N_POS, len(pos)), replace=False), rng.choice(neg, N_NEG, replace=False)]

def frame(df):
    X = df[RAW].copy()
    for c in CAT: X[c] = pd.Categorical(X[c], categories=sorted(train[c].unique())).codes
    return X.astype(np.float32)

X, Xt = frame(train), frame(test)

def predict_chunked(m, Xq):
    return np.concatenate([m.predict_proba(Xq.iloc[i:i + CHUNK])[:, 1] for i in range(0, len(Xq), CHUNK)])

def run_tfm(name, make, n_test_folds=2):
    oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); t = time.time()
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        ci = context_idx(tr, seed=k)
        m = make(); m.fit(X.iloc[ci], y[ci])
        oof[va] = predict_chunked(m, X[va])
        if k < n_test_folds:
            pt += predict_chunked(m, Xt) / n_test_folds
        print(f"  fold {k} auc {auc(y[va], oof[va]):.5f}  {time.time()-t:.0f}s", flush=True)
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t), "context": [N_POS, N_NEG]})

# %% [markdown]
# ## TabICL

# %%
from tabicl import TabICLClassifier
run_tfm("tabicl", lambda: TabICLClassifier(device="cpu", n_estimators=2, kv_cache=True, random_state=0))

# %% [markdown]
# ## TabPFN v2.5 (gated weights; HF token loaded from .env by common.py)

# %%
from tabpfn import TabPFNClassifier
run_tfm("tabpfn", lambda: TabPFNClassifier(device=DEV, n_estimators=2, random_state=0,
                                           ignore_pretraining_limits=True))

# %%
import json
lb = pd.DataFrame(json.load(open("../artifacts/cv_leaderboard.json"))).T.sort_values("cv_auc", ascending=False)
lb[["cv_auc", "fold_std", "folds", "secs"]]
