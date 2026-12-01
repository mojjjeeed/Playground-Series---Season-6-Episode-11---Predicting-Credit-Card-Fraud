# %% [markdown]
# # K2 · Mega-stack — every OOF/test pair (ours + TFMs + public) → L2 logistic stacker + hill climbing
#
# **How to run on Kaggle (CPU is enough)**
# 1. *Add Input* → competition **playground-series-s6e11**.
# 2. *Add Input* → our private dataset with `oof/*.npy` (upload the local `kaggle/our_oofs/` folder as a dataset).
# 3. *Add Input* → the output of the K1 TFM notebook, and any **public OOF/test datasets** you want in the pool.
# 4. Run All. Output: `submission_lr_stack.csv`, `submission_hillclimb.csv`, `submission_blend.csv`, `members.csv`.
#
# **Supported pair formats** (auto-discovered anywhere under `/kaggle/input`):
# * `<name>_oof.npy` + `<name>_test.npy` (our format)
# * `oof_<name>.csv` / `<name>_oof.csv` + matching `test_`/`sub_`/`submission_` csv with columns `id,<pred>`
#
# **Leak control**
# * Stack weights are learned on OOF predictions only; scores reported are **nested CV** (fit on 4 folds, score the 5th).
# * Members must have exactly 699,960 OOF rows / 299,984 test rows (csv files are aligned by `id`).
# * Automatic quarantine: OOF AUC above `MAX_PLAUSIBLE_AUC` (nobody's real model is that good here — a sign of a leaky OOF),
#   constant predictions, or a test prediction that barely agrees with the consensus while the OOF looks strong.
# * Folds: the community standard `StratifiedKFold(5, shuffle=True, random_state=42)` = our folds. Pairs built on other
#   folds make the nested score slightly optimistic, so prefer pairs that state these folds.

# %%
import os, glob, re, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

MAX_PLAUSIBLE_AUC = 0.9560     # public LB leaders ≈ 0.951 and CV ≈ LB − 0.0005 here; anything far above is suspicious
MIN_AUC = 0.90                 # weaker members only add noise to a 200+ member stack
MIN_TEST_CONSENSUS = 0.80      # Spearman of a member's test preds vs the consensus of strong members
C_STACK = 0.05                 # L2 strength of the logistic stacker (smaller = stronger shrinkage)
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")

DATA = glob.glob(f"{INPUT}/**/train.csv", recursive=True)
DATA = [d for d in DATA if "playground-series-s6e11" in d][0].rsplit("/", 1)[0]
train = pd.read_csv(f"{DATA}/train.csv", usecols=["id", "is_fraud"]); test = pd.read_csv(f"{DATA}/test.csv", usecols=["id"])
y = train.is_fraud.astype(int).values
fold_ids = np.zeros(len(y), dtype=int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    fold_ids[va] = k
N_TR, N_TE = len(train), len(test)
print("train", N_TR, "test", N_TE)

# %% [markdown]
# ## Discover pairs

# %%
def load_vec(path, n, ids):
    if path.endswith(".npy"):
        v = np.load(path).astype(np.float64).ravel()
        return v if len(v) == n else None
    df = pd.read_csv(path)
    if "id" not in df.columns or len(df) != n:
        return None
    pred_cols = [c for c in df.columns if c != "id" and pd.api.types.is_numeric_dtype(df[c])]
    if not pred_cols:
        return None
    s = df.set_index("id")[pred_cols[-1]].reindex(ids)
    return None if s.isna().any() else s.values.astype(np.float64)

pairs = {}
files = glob.glob(f"{INPUT}/**/*", recursive=True)
for f in files:
    b = os.path.basename(f).lower()
    if not (b.endswith(".npy") or b.endswith(".csv")) or "oof" not in b:
        continue
    stem_dir = os.path.dirname(f)
    cands = [os.path.join(stem_dir, os.path.basename(f).replace(tag, rep))
             for tag in ("_oof", "oof_", "oof") for rep in ("_test", "test_", "test", "_sub", "sub_", "submission_")
             if tag in os.path.basename(f)]
    tfile = next((c for c in cands if os.path.exists(c) and c != f), None)
    if tfile is None:
        continue
    name = re.sub(r"[^a-z0-9]+", "_", (os.path.relpath(f, INPUT).lower().replace("oof", ""))).strip("_")
    o = load_vec(f, N_TR, train.id.values); t = load_vec(tfile, N_TE, test.id.values)
    if o is not None and t is not None:
        pairs[name] = (o, t)
print(f"found {len(pairs)} valid pairs")

# %% [markdown]
# ## Quality / leak screening

# %%
rows = []
for n, (o, t) in pairs.items():
    a = roc_auc_score(y, o) if np.std(o) > 0 else 0.5
    rows.append({"member": n, "oof_auc": a, "const": np.std(o) == 0 or np.std(t) == 0})
M = pd.DataFrame(rows).set_index("member").sort_values("oof_auc", ascending=False)
strong = [n for n in M.index if MIN_AUC <= M.loc[n, "oof_auc"] <= MAX_PLAUSIBLE_AUC and not M.loc[n, "const"]][:15]
consensus = np.mean([rankdata(pairs[n][1]) for n in strong], axis=0)
M["test_consensus_spearman"] = [spearmanr(pairs[n][1], consensus).correlation for n in M.index]
def status(r):
    if r.const: return "drop: constant"
    if r.oof_auc > MAX_PLAUSIBLE_AUC: return "QUARANTINE: implausibly high OOF (likely leak)"
    if r.oof_auc < MIN_AUC: return "drop: weak"
    if r.test_consensus_spearman < MIN_TEST_CONSENSUS: return "QUARANTINE: test disagrees with consensus"
    return "keep"
M["status"] = M.apply(status, axis=1)
M.to_csv("members.csv")
keep = list(M.index[M.status == "keep"])
print(M.status.value_counts()); print(f"keeping {len(keep)} members")
M.head(30)

# %% [markdown]
# ## Logistic stacker on logits (nested CV) and hill climbing (nested CV)

# %%
def L(v): return np.clip(logit(np.clip(v, 1e-15, 1 - 1e-15)), -30, 30)
Xo = np.column_stack([L(pairs[n][0]) for n in keep]); Xt = np.column_stack([L(pairs[n][1]) for n in keep])
mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
Xo, Xt = (Xo - mu) / sd, (Xt - mu) / sd

nested_lr = np.zeros(N_TR); test_lr = np.zeros(N_TE)
for k in range(5):
    tr, va = fold_ids != k, fold_ids == k
    m = LogisticRegression(C=C_STACK, max_iter=5000).fit(Xo[tr], y[tr])
    nested_lr[va] = m.decision_function(Xo[va]); test_lr += m.decision_function(Xt) / 5
print(f"LR stack nested CV AUC {roc_auc_score(y, nested_lr):.5f}  (best single {M.loc[keep, 'oof_auc'].max():.5f})")

R_oof = np.column_stack([rankdata(pairs[n][0]) / N_TR for n in keep])
R_te = np.column_stack([rankdata(pairs[n][1]) / N_TE for n in keep])
def hill_climb(R, yv, iters=80):
    counts = np.zeros(R.shape[1]); best_j = int(np.argmax([roc_auc_score(yv, R[:, j]) for j in range(R.shape[1])]))
    counts[best_j] = 1; cur = R[:, best_j].copy(); best = roc_auc_score(yv, cur)
    for _ in range(iters):
        n = counts.sum(); sc = [roc_auc_score(yv, (cur * n + R[:, j]) / (n + 1)) for j in range(R.shape[1])]
        j = int(np.argmax(sc))
        if sc[j] - best < 1e-6: break
        cur = (cur * n + R[:, j]) / (n + 1); counts[j] += 1; best = sc[j]
    return counts / counts.sum()
nested_hc = np.zeros(N_TR)
for k in range(5):
    tr, va = fold_ids != k, fold_ids == k
    w = hill_climb(R_oof[tr], y[tr]); nested_hc[va] = R_oof[va] @ w
w_all = hill_climb(R_oof, y)
print(f"Hill-climb nested CV AUC {roc_auc_score(y, nested_hc):.5f}")
blend_nested = rankdata(nested_lr) + rankdata(nested_hc)
print(f"LR+HC rank blend nested CV AUC {roc_auc_score(y, blend_nested):.5f}")
pd.Series(w_all, index=keep)[lambda s: s > 0].sort_values(ascending=False).round(3)

# %% [markdown]
# ## Write submissions

# %%
hc_test = R_te @ w_all
pd.DataFrame({"id": test.id, "is_fraud": rankdata(test_lr) / N_TE}).to_csv("submission_lr_stack.csv", index=False)
pd.DataFrame({"id": test.id, "is_fraud": hc_test}).to_csv("submission_hillclimb.csv", index=False)
pd.DataFrame({"id": test.id, "is_fraud": (rankdata(test_lr) + rankdata(hc_test)) / (2 * N_TE)}).to_csv("submission_blend.csv", index=False)
json.dump({"members_kept": len(keep), "lr_nested": roc_auc_score(y, nested_lr), "hc_nested": roc_auc_score(y, nested_hc),
           "blend_nested": roc_auc_score(y, blend_nested)}, open("stack_summary.json", "w"), indent=1)
print(open("stack_summary.json").read())
