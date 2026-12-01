# %% [markdown]
# # 10 · More models on the digit/value-TE features — LightGBM seeds, XGBoost, CatBoost
#
# Uses the per-fold feature matrices cached by notebook 09 (`artifacts/digitfe/`), so every model sees exactly the same
# leak-free features and folds. Strong-but-different members for the stack.

# %%
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from common import *

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
FE_DIR = "../artifacts/digitfe"
COLS = pd.read_csv(f"{FE_DIR}/columns.csv").iloc[:, 0].tolist()
CAT_IDX = [COLS.index(c) for c in CAT]

def fold_data(k):
    return [np.load(f"{FE_DIR}/fold{k}_{p}.npy") for p in ("fit", "val", "test")]

def run(name, fit):
    oof = np.zeros(len(y)); pt = np.zeros(len(test)); t = time.time()
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        Xf, Xv, Xt = fold_data(k)
        pv, ptk = fit(Xf, y[tr], Xv, y[va], Xt)
        oof[va] = pv; pt += ptk / N_FOLDS
        print(f"  {name} fold {k}: {auc(y[va], pv):.5f}  {time.time()-t:.0f}s", flush=True)
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

# %% [markdown]
# ## LightGBM 4-leaf (public h10 recipe) × 5 seeds

# %%
H10 = dict(n_estimators=1600, num_leaves=4, learning_rate=0.03, min_child_samples=100, reg_lambda=1.0,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbosity=-1, n_jobs=10)
def lgbm_seeds(Xf, yf, Xv, yv, Xt, seeds=(42, 1, 2, 3, 4)):
    pv = pt = 0
    for s in seeds:
        m = lgb.LGBMClassifier(**H10, random_state=s).fit(Xf, yf, categorical_feature=CAT_IDX)
        pv = pv + m.predict_proba(Xv)[:, 1] / len(seeds); pt = pt + m.predict_proba(Xt)[:, 1] / len(seeds)
    return pv, pt
run("lgbm_digits_h10_5seed", lgbm_seeds)

# %% [markdown]
# ## XGBoost depth 2 / depth 3 (early stopping on the validation fold, like the other GBDTs)

# %%
def xgb_fit(params):
    def fit(Xf, yf, Xv, yv, Xt):
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "nthread": 10, "seed": 0, **params}
        dtr, dva, dte = xgb.DMatrix(Xf, yf), xgb.DMatrix(Xv, yv), xgb.DMatrix(Xt)
        b = xgb.train(p, dtr, 20000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
        r = (0, b.best_iteration + 1)
        return b.predict(dva, iteration_range=r), b.predict(dte, iteration_range=r)
    return fit
run("xgb_digits_d2", xgb_fit(dict(max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, reg_lambda=1.0)))

# %%
run("xgb_digits_d3", xgb_fit(dict(max_depth=3, learning_rate=0.02, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, reg_lambda=1.0)))

# %% [markdown]
# ## CatBoost depth 4

# %%
def cat_fit(Xf, yf, Xv, yv, Xt):
    m = CatBoostClassifier(iterations=20000, learning_rate=0.06, depth=4, l2_leaf_reg=5, eval_metric="AUC",
                           random_seed=0, thread_count=10, verbose=False)
    m.fit(Xf, yf, eval_set=(Xv, yv), early_stopping_rounds=300)
    return m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
run("cat_digits_d4", cat_fit)
