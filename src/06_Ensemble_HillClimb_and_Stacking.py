# %% [markdown]
# # S6E11 Fraud · Hill Climbing & Logistic Stacking with **honest (nested) CV**
#
# **Playground Series S6E11 — Predicting Credit Card Fraud** (metric: ROC-AUC)
#
# This notebook combines many models' out-of-fold (OOF) predictions into one submission, two ways:
#
# 1. **Hill climbing** — greedy forward selection *with replacement*: start from the best model, repeatedly add the model
#    that most improves AUC of the running average, stop when nothing helps. Simple, robust, hard to overfit.
# 2. **Logistic-regression stacking** — an L2-regularised logistic regression on the models' logits.
#
# ### The one thing most ensembling notebooks get wrong
# If you choose blend weights on the full OOF set and then report the AUC of that blend *on the same OOF set*, the score
# is optimistic — the weights have seen the answers. Here every ensemble is also scored with **nested CV**:
# for each fold *k*, weights are learned on the OOF rows of the other 4 folds and evaluated on fold *k*.
# The nested score is the number to trust when deciding what to submit.
#
# ### What you need
# OOF/test prediction pairs saved as `<name>_oof.npy` (one value per train row, in train order) and `<name>_test.npy`
# (one value per test row, in test order), **all built on the same folds**:
# `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `is_fraud`.
#
# On Kaggle: attach the competition data and a dataset containing your pairs. Locally: put them in `../oof/`.
#
# ### Results with my models (recorded run)
# | | CV AUC | Public LB |
# |---|---|---|
# | Best single model (4-leaf LightGBM on digit/value target-encoding features, 5 seeds) | 0.95036 | — |
# | **Hill climbing (nested CV)** | **0.95050** | **0.95112** |
#
# Throughout this competition the public LB has tracked CV closely (public ≈ CV + 0.0005), so trusting CV works.

# %% [markdown]
# ## 1. Setup — locate data and OOF pairs (works on Kaggle and locally)

# %%
import glob, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TARGET = "is_fraud"
N_FOLDS = 5

ON_KAGGLE = os.path.exists("/kaggle/input")
if ON_KAGGLE:
    # competition files: the folder that contains train.csv for this competition
    DATA_DIR = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
                if "playground-series-s6e11" in p][0].rsplit("/", 1)[0]
    OOF_GLOB = "/kaggle/input/**/*_oof.npy"          # any attached dataset holding OOF/test pairs
    OUT_DIR = "/kaggle/working"
else:
    DATA_DIR, OOF_GLOB, OUT_DIR = "..", "../oof/*_oof.npy", "../submissions"
os.makedirs(OUT_DIR, exist_ok=True)

train = pd.read_csv(f"{DATA_DIR}/train.csv", usecols=["id", TARGET])
test = pd.read_csv(f"{DATA_DIR}/test.csv", usecols=["id"])
y = train[TARGET].astype(int).values
print(f"train rows {len(train):,} | test rows {len(test):,} | fraud rate {y.mean():.4%}")

# %% [markdown]
# ### Folds
# The ensemble must be evaluated on the **same folds** the base models used for their OOF predictions; otherwise a model's
# OOF value for a row could come from a model that trained on rows in the stacker's validation fold.
# If a `folds.npy` is attached we use it; otherwise we rebuild the community-standard split.

# %%
fold_files = glob.glob("/kaggle/input/**/folds.npy", recursive=True) if ON_KAGGLE else glob.glob("../artifacts/folds.npy")
if fold_files:
    fold_ids = np.load(fold_files[0]).astype(int)
else:
    fold_ids = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        fold_ids[va] = k
print("rows per fold:", np.bincount(fold_ids))

# %% [markdown]
# ## 2. Load every OOF/test pair and score each model on its own

# %%
OOF, TST = {}, {}
for oof_path in sorted(glob.glob(OOF_GLOB, recursive=True)):
    test_path = oof_path.replace("_oof.npy", "_test.npy")
    if not os.path.exists(test_path):
        continue
    o, t = np.load(oof_path).ravel(), np.load(test_path).ravel()
    # basic sanity checks: right lengths, not constant
    if len(o) != len(y) or len(t) != len(test) or np.std(o) == 0:
        print("skipped (shape/constant):", os.path.basename(oof_path)); continue
    name = os.path.basename(oof_path)[: -len("_oof.npy")]
    OOF[name], TST[name] = o, t
OOF, TST = pd.DataFrame(OOF), pd.DataFrame(TST)
names = list(OOF.columns)

single = pd.Series({n: roc_auc_score(y, OOF[n]) for n in names}).sort_values(ascending=False)
print(f"{len(names)} models loaded")
single.to_frame("cv_auc").round(5)

# %% [markdown]
# ### How different are the models?
# An ensemble only helps if members make *different* mistakes. Rank correlation close to 1.0 means two models order the
# rows almost identically — averaging them adds little. Look for strong models with lower correlation.

# %%
OOF.rank().corr().round(4)

# %% [markdown]
# ## 3. Hill climbing
# * Predictions are converted to **ranks** (scaled to 0–1) first. AUC only cares about order, and ranks put models with
#   different probability scales on equal footing.
# * Selection *with replacement*: a strong model can be picked several times, which is how it earns a larger weight.
# * Stops as soon as no addition improves AUC by more than `tol`.

# %%
def to_rank(df):
    """Rank-normalise each column to (0, 1]."""
    return df.apply(lambda c: rankdata(c) / len(c))

def hill_climb(P, yv, max_iter=60, tol=1e-6):
    """Greedy forward selection with replacement. Returns (weights per model, final AUC)."""
    cols = list(P.columns)
    counts = {c: 0 for c in cols}
    # start from the single best model
    best_c = max(cols, key=lambda c: roc_auc_score(yv, P[c]))
    counts[best_c] = 1
    cur, n = P[best_c].values.copy(), 1
    best = roc_auc_score(yv, cur)
    for _ in range(max_iter):
        # try adding each model once more to the running average
        scores = {c: roc_auc_score(yv, (cur * n + P[c].values) / (n + 1)) for c in cols}
        c, s = max(scores.items(), key=lambda kv: kv[1])
        if s - best < tol:
            break
        cur = (cur * n + P[c].values) / (n + 1); n += 1; counts[c] += 1; best = s
    w = pd.Series(counts, dtype=float)
    return w / w.sum(), best

# %% [markdown]
# ### Nested evaluation of hill climbing
# For each fold *k*: run hill climbing on the other 4 folds' OOF predictions only, then apply those weights to fold *k*.
# Fold *k* never influences its own weights, so the pooled AUC is an honest estimate of how the procedure generalises.

# %%
R_oof = to_rank(OOF)
nested_hc = np.zeros(len(y))
for k in range(N_FOLDS):
    tr, va = fold_ids != k, fold_ids == k
    w_k, _ = hill_climb(R_oof[tr], y[tr])
    # rank within the held-out fold (ranks are monotone, so AUC is unchanged by this choice)
    nested_hc[va] = (to_rank(OOF[va]) * w_k).sum(1)
hc_nested = roc_auc_score(y, nested_hc)

# final weights: fit on ALL OOF rows (this is what gets applied to test)
w_all, hc_insample = hill_climb(R_oof, y)
print(f"Hill climb  nested CV AUC {hc_nested:.5f}   (in-sample, optimistic: {hc_insample:.5f})")
print(f"Best single model        {single.iloc[0]:.5f}  ({single.index[0]})")
w_all[w_all > 0].sort_values(ascending=False).round(3).to_frame("weight")

# %% [markdown]
# ## 4. Logistic-regression stacker
# * Inputs are the models' **logits** (`log(p / (1-p))`), the natural scale for a logistic model.
# * Strong L2 regularisation (`C=0.05`) because the inputs are highly correlated.
# * Same nested protocol: fit on 4 folds of OOF, predict the 5th.

# %%
def logits(df):
    return logit(df.clip(1e-6, 1 - 1e-6)).values

L_oof, L_tst = logits(OOF), logits(TST)
nested_lr = np.zeros(len(y))
for k in range(N_FOLDS):
    tr, va = fold_ids != k, fold_ids == k
    m = LogisticRegression(C=0.05, max_iter=2000).fit(L_oof[tr], y[tr])
    nested_lr[va] = m.predict_proba(L_oof[va])[:, 1]
lr_nested = roc_auc_score(y, nested_lr)

stacker = LogisticRegression(C=0.05, max_iter=2000).fit(L_oof, y)     # final stacker on all OOF rows
print(f"LR stacker nested CV AUC {lr_nested:.5f}")
pd.Series(stacker.coef_[0], index=names).sort_values(ascending=False).round(3).to_frame("coefficient")

# %% [markdown]
# ## 5. Write submissions
# Three candidates. Pick by **nested** CV, not by in-sample CV, and be wary of choosing between near-identical scores
# using the public LB alone — it is only ~20% of the test set.

# %%
R_tst = to_rank(TST)
hc_test = (R_tst * w_all).sum(1).values
lr_test = stacker.predict_proba(L_tst)[:, 1]
blend_test = 0.5 * rankdata(hc_test) / len(hc_test) + 0.5 * rankdata(lr_test) / len(lr_test)

for fname, pred in [("ens_hillclimb.csv", hc_test), ("ens_lr_stack.csv", lr_test), ("ens_hc_plus_stack.csv", blend_test)]:
    pd.DataFrame({"id": test["id"], TARGET: pred}).to_csv(f"{OUT_DIR}/{fname}", index=False)
if ON_KAGGLE:   # Kaggle's "Submit" button uses submission.csv
    pd.DataFrame({"id": test["id"], TARGET: hc_test}).to_csv(f"{OUT_DIR}/submission.csv", index=False)

summary = {"best_single": [single.index[0], float(single.iloc[0])],
           "hillclimb_nested": hc_nested, "hillclimb_insample": hc_insample, "lr_stack_nested": lr_nested,
           "hc_plus_stack_nested": roc_auc_score(y, rankdata(nested_hc) + rankdata(nested_lr)),
           "hc_weights": w_all[w_all > 0].round(4).to_dict()}
if not ON_KAGGLE:
    json.dump(summary, open("../artifacts/ensemble_summary.json", "w"), indent=1)
summary

# %% [markdown]
# ## Takeaways
# * **Score ensembles with nested CV.** The in-sample number is always at least as high and can mislead you.
# * **Diversity beats count.** Ten near-identical GBDTs (rank correlation > 0.99) add almost nothing; a strong model that
#   orders rows differently is worth far more.
# * **Same folds everywhere.** Every OOF file must come from the same split, or the stacker learns from leaked information.
# * In this competition the biggest single gain came from features, not ensembling: digit keys and per-value target
#   encodings (credit: G. Mamarin's public notebook "Shallow Digit Models") lifted a single LightGBM from 0.9476 to 0.9503 CV.
#   Hill climbing over models built on those features added another ~0.00014 CV / +0.0002 public LB.
