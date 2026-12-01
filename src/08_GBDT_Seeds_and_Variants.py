# %% [markdown]
# # 08 · GBDT seed-averaging and variants
#
# * **Seed averaging**: the same depth-3 LightGBM / XGBoost re-trained with different seeds (row/column subsampling
#   changes), predictions averaged. Lowers prediction variance → small, reliable gain on unseen data.
# * **Variants** for ensemble diversity: LightGBM extra-trees (random split thresholds), XGBoost depth-2 slow learner.
#
# Same folds as every other notebook (`artifacts/folds.npy`); every OOF prediction comes from a model that never saw
# that row; test = average over fold models and seeds.

# %%
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from common import *

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
X = train[RAW].copy(); Xt = test[RAW].copy()
for c in CAT:
    X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)

# %%
def lgbm_oof(params, seed):
    oof = np.zeros(len(X)); pt = np.zeros(len(Xt))
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        m = lgb.LGBMClassifier(**params, random_state=seed)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[va] = m.predict_proba(X[va])[:, 1]; pt += m.predict_proba(Xt)[:, 1] / N_FOLDS
    return oof, pt

def xgb_oof(params, seed):
    oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); dt = xgb.DMatrix(Xt, enable_categorical=True)
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        dtr = xgb.DMatrix(X[tr], y[tr], enable_categorical=True); dva = xgb.DMatrix(X[va], y[va], enable_categorical=True)
        b = xgb.train({**params, "seed": seed}, dtr, 30000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
        oof[va] = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
        pt += b.predict(dt, iteration_range=(0, b.best_iteration + 1)) / N_FOLDS
    return oof, pt

def seed_avg(name, fn, params, seeds):
    t = time.time(); oofs, pts = [], []
    for s in seeds:
        o, p = fn(params, s); oofs.append(o); pts.append(p)
        print(f"  {name} seed {s}: {auc(y, o):.5f}  running-avg {auc(y, np.mean(oofs, 0)):.5f}  {time.time()-t:.0f}s", flush=True)
    return save_oof(name, np.mean(oofs, 0), np.mean(pts, 0), y, fold_ids, {"secs": round(time.time() - t), "seeds": list(seeds)})

# %% [markdown]
# ## LightGBM depth-3 × 5 seeds

# %%
lgb_d3 = dict(n_estimators=20000, learning_rate=0.02, num_leaves=8, max_depth=3, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, n_jobs=10)
seed_avg("lgbm_d3_5seed", lgbm_oof, lgb_d3, range(5))

# %% [markdown]
# ## XGBoost depth-3 × 3 seeds

# %%
xgb_d3 = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", learning_rate=0.02, max_depth=3,
              min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, max_cat_to_onehot=16, nthread=10)
seed_avg("xgb_d3_3seed", xgb_oof, xgb_d3, range(3))

# %% [markdown]
# ## Variants for diversity

# %%
seed_avg("lgbm_extratrees_d4", lgbm_oof, {**lgb_d3, "extra_trees": True, "max_depth": 4, "num_leaves": 15,
                                           "learning_rate": 0.03}, range(2))
seed_avg("xgb_d2_slow", xgb_oof, {**xgb_d3, "max_depth": 2, "learning_rate": 0.015}, range(1))

# %%
import json
lb = pd.DataFrame(json.load(open("../artifacts/cv_leaderboard.json"))).T.sort_values("cv_auc", ascending=False)
lb[["cv_auc", "fold_std", "secs"]]
