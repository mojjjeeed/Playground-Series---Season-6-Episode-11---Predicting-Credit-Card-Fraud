# %% [markdown]
# # 03 · Linear model + neural nets (RealMLP, TabM)
#
# Past Playground winners (S6E2, S6E3, S6E5, S6E8) consistently had **RealMLP** and **TabM** among their
# strongest / most diverse models. EDA showed the signal is largely additive, so a spline logistic regression is a
# strong and *very* different (low-correlation) ensemble member as well.
#
# Same folds as every other notebook; validation fold is used only for best-epoch selection (same as GBDT early stopping).
# Epochs/batch sizes are sized for CPU: RealMLP ~10 s/epoch at batch 1024 on 560k rows (timed on fold 0).

# %%
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import numpy as np, pandas as pd, torch
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from sklearn.linear_model import LogisticRegression
from common import *

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
LOWCARD = ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"]
CONT = [c for c in NUM if c not in LOWCARD]

# %% [markdown]
# ## Spline logistic regression
# Quantile-knot cubic splines on continuous columns, one-hot on categoricals and low-cardinality integers.

# %%
def lr_pipe(C=1.0):
    ct = ColumnTransformer([
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT + LOWCARD),
        ("sp", SplineTransformer(n_knots=12, degree=3, knots="quantile"), CONT),
        ("b", "passthrough", BOOL)])
    return make_pipeline(ct, LogisticRegression(C=C, max_iter=3000))

oof = np.zeros(len(train)); pt = np.zeros(len(test)); t = time.time()
for k in range(N_FOLDS):
    tr, va = fold_ids != k, fold_ids == k
    m = lr_pipe().fit(train.loc[tr, RAW], y[tr])
    oof[va] = m.predict_proba(train.loc[va, RAW])[:, 1]; pt += m.predict_proba(test[RAW])[:, 1] / N_FOLDS
save_oof("lr_spline", oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

# %% [markdown]
# ## RealMLP and TabM (pytabkit, tuned-default "TD" configs)

# %%
from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

def to_frame(df):
    X = df[RAW].copy()
    for c in CAT: X[c] = pd.Categorical(X[c], categories=sorted(train[c].unique()))
    return X

X, Xt = to_frame(train), to_frame(test)

def run_nn(name, make):
    oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); t = time.time()
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        m = make()
        m.fit(X[tr], y[tr], X[va], y[va], cat_col_names=CAT)
        oof[va] = m.predict_proba(X[va])[:, 1]; pt += m.predict_proba(Xt)[:, 1] / N_FOLDS
        print(f"  fold {k} auc {auc(y[va], oof[va]):.5f}  {time.time()-t:.0f}s", flush=True)
    return save_oof(name, oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

DEVICE = "cpu"
torch.set_num_threads(10)
run_nn("realmlp_td", lambda: RealMLP_TD_Classifier(device=DEVICE, random_state=0, n_epochs=24, batch_size=1024,
                                                  val_metric_name="1-auc_ovr", verbosity=0))

# %%
run_nn("tabm_d", lambda: TabM_D_Classifier(device=DEVICE, random_state=0, n_epochs=12, batch_size=2048,
                                          val_metric_name="1-auc_ovr", verbosity=0))

# %% [markdown]
# ## Summary

# %%
import json
lb = pd.DataFrame(json.load(open("../artifacts/cv_leaderboard.json"))).T.sort_values("cv_auc", ascending=False)
lb[["cv_auc", "fold_std", "folds", "secs"]]
