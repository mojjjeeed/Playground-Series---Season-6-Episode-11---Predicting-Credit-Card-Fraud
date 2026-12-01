# %% [markdown]
# # 09 · Digit keys + per-value target encoding → 4-leaf LightGBM
#
# Reproduces the recipe of the public notebook *S6E11 Fraud | LB 0.95095 | Shallow Digit Models* (G. Mamarin,
# OOF 0.95026) on **our** folds so it can be stacked with everything else.
#
# * Per fold: features are built from that fold's training rows only (`src/digit_features.py`); TargetEncoder cross-fits
#   the training rows internally, so no row is encoded with its own label, and validation/test never feed statistics.
# * Fold feature matrices are cached in `artifacts/digitfe/` for the other models (XGBoost, CatBoost, NNs, TFMs).
# * Model (their `h10_small_trees`): LightGBM, 4 leaves, 1600 trees, lr 0.03, no early stopping.

# %%
import sys, time, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import numpy as np, pandas as pd, lightgbm as lgb
from common import *
from digit_features import fold_features

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
FE_DIR = "../artifacts/digitfe"; os.makedirs(FE_DIR, exist_ok=True)

# %% [markdown]
# ## Build and cache fold features

# %%
t = time.time()
for k in range(N_FOLDS):
    if os.path.exists(f"{FE_DIR}/fold{k}_test.npy"):
        continue
    tr, va = fold_ids != k, fold_ids == k
    Xf, Xv, Xt = fold_features(train[tr], y[tr], [train[va], test], RAW, CAT)
    np.save(f"{FE_DIR}/fold{k}_fit.npy", Xf.values); np.save(f"{FE_DIR}/fold{k}_val.npy", Xv.values)
    np.save(f"{FE_DIR}/fold{k}_test.npy", Xt.values)
    if k == 0:
        pd.Series(Xf.columns).to_csv(f"{FE_DIR}/columns.csv", index=False)
    print(f"fold {k} features {Xf.shape}  {time.time()-t:.0f}s", flush=True)
COLS = pd.read_csv(f"{FE_DIR}/columns.csv").iloc[:, 0].tolist()
print(len(COLS), "features")

# %% [markdown]
# ## 4-leaf LightGBM (public recipe h10)

# %%
H10 = dict(n_estimators=1600, num_leaves=4, learning_rate=0.03, min_child_samples=100, reg_lambda=1.0,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbosity=-1, n_jobs=10)

def run_lgbm_fe(name, params, seeds=(42,)):
    oof = np.zeros(len(y)); pt = np.zeros(len(test)); t = time.time()
    cat_idx = [COLS.index(c) for c in CAT]
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        Xf, Xv, Xt = (np.load(f"{FE_DIR}/fold{k}_{p}.npy") for p in ("fit", "val", "test"))
        for s in seeds:
            m = lgb.LGBMClassifier(**params, random_state=s).fit(Xf, y[tr], categorical_feature=cat_idx)
            oof[va] += m.predict_proba(Xv)[:, 1] / len(seeds); pt += m.predict_proba(Xt)[:, 1] / (N_FOLDS * len(seeds))
        print(f"  {name} fold {k}: {auc(y[va], oof[va]):.5f}  {time.time()-t:.0f}s", flush=True)
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t), "seeds": list(seeds)})

run_lgbm_fe("lgbm_digits_h10", H10)
