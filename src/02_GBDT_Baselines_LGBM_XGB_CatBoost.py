# %% [markdown]
# # 02 · GBDT base models — LightGBM, XGBoost, CatBoost
#
# * Same 5 stratified folds for every model (`artifacts/folds.npy`), OOF + test predictions saved to `oof/`.
# * Test predictions = average of the 5 fold models (each fold model never sees its validation rows).
# * Early stopping on the validation fold is a mild optimistic bias shared by all models; it's standard and
#   small here, but the final ensemble weights are fit on OOF only, never on test.
# * EDA/probe finding: shallow trees (≈7 leaves / depth 3-4) beat deeper ones → the signal is mostly additive
#   with a few low-order interactions.

# %%
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier, Pool
from common import *

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
print(train.shape, test.shape, "fraud rate", y.mean().round(5))

# %% [markdown]
# ## LightGBM (native categorical)

# %%
def run_lgbm(name, cols, params, seeds=(0,)):
    X = train[cols].copy(); Xt = test[cols].copy()
    for c in [c for c in CAT if c in cols]:
        X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
    oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); t = time.time()
    for s in seeds:
        for k in range(N_FOLDS):
            tr, va = fold_ids != k, fold_ids == k
            m = lgb.LGBMClassifier(**params, random_state=s)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(300, verbose=False)])
            oof[va] += m.predict_proba(X[va])[:, 1] / len(seeds)
            pt += m.predict_proba(Xt)[:, 1] / (N_FOLDS * len(seeds))
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

lgb_params = dict(n_estimators=20000, learning_rate=0.02, num_leaves=8, max_depth=3, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, n_jobs=10)
run_lgbm("lgbm_d3", RAW, lgb_params)

# %% [markdown]
# ## XGBoost (native categorical, hist)

# %%
def run_xgb(name, cols, params):
    X = train[cols].copy(); Xt = test[cols].copy()
    for c in [c for c in CAT if c in cols]:
        X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
    oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); t = time.time()
    dt = xgb.DMatrix(Xt, enable_categorical=True)
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        dtr = xgb.DMatrix(X[tr], y[tr], enable_categorical=True); dva = xgb.DMatrix(X[va], y[va], enable_categorical=True)
        b = xgb.train(params, dtr, 20000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
        oof[va] = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
        pt += b.predict(dt, iteration_range=(0, b.best_iteration + 1)) / N_FOLDS
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

xgb_params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", learning_rate=0.02,
                  max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
                  max_cat_to_onehot=16, nthread=10, seed=0)
run_xgb("xgb_d3", RAW, xgb_params)

# %% [markdown]
# ## CatBoost (ordered target statistics for categoricals — leak-free by construction)

# %%
def run_cat(name, cols, params):
    cats = [c for c in CAT if c in cols]
    oof = np.zeros(len(train)); pt = np.zeros(len(test)); t = time.time()
    tp = Pool(test[cols], cat_features=cats)
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        m = CatBoostClassifier(**params)
        m.fit(Pool(train.loc[tr, cols], y[tr], cat_features=cats), eval_set=Pool(train.loc[va, cols], y[va], cat_features=cats),
              early_stopping_rounds=300, verbose=False)
        oof[va] = m.predict_proba(train.loc[va, cols])[:, 1]; pt += m.predict_proba(tp)[:, 1] / N_FOLDS
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

cat_params = dict(iterations=20000, learning_rate=0.05, depth=4, l2_leaf_reg=5, eval_metric="AUC",
                  random_seed=0, thread_count=10, border_count=254)
run_cat("cat_d4", RAW, cat_params)

# %% [markdown]
# ## Summary

# %%
import json
lb = pd.DataFrame(json.load(open("../artifacts/cv_leaderboard.json"))).T.sort_values("cv_auc", ascending=False)
lb[["cv_auc", "fold_std", "folds", "secs"]]

# %%
for name in ["lgbm_d3", "xgb_d3", "cat_d4"]:
    write_submission(name, test.id, np.load(f"../oof/{name}_test.npy"))
oofs = pd.DataFrame({n: np.load(f"../oof/{n}_oof.npy") for n in ["lgbm_d3", "xgb_d3", "cat_d4"]})
print("OOF rank correlation:\n", oofs.rank().corr().round(4))
print("Simple rank-average of 3 GBDTs:", round(auc(y, oofs.rank().mean(1)), 5))
