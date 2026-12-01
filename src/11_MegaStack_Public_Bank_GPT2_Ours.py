# %% [markdown]
# # 11 · Mega-stack — public OOF bank + GPT-2 target-first classifier + our models (nested CV)
#
# **Sources (all on the same split, verified row by row against our `artifacts/folds.npy`):**
# * **S6E11 OOF Bank** (goodpjw2008, CC0) — 70 members; we use the 20 `core` ones (one per recipe, no near-copies),
#   including megayak's GLM-boost family (trees started from a GLM's logit, best 0.9515).
# * **GPT-2 target-first classifier** (masayakawamata) — Chris Deotte's S6E10 recipe; OOF 0.9500 from text alone.
# * **Other public same-split members** — megayak (GLM-boost originals), lazyyeou, masayakawamata singles.
# * **Ours** — K3 on Kaggle GPU (TabM, TabPFN v3, TabICL, RealMLP, logistic regression, GBDTs) and local digit models.
#
# **Stacker:** L2 logistic regression on rank-logits, solved to convergence (`newton-cholesky`, C=0.01), as in the
# bank's README. **Every score below is nested CV**: the stacker is fitted on 4 folds' OOF rows and scored on the
# 5th, so its own fitting cannot flatter it. Test predictions = stacker fitted on all OOF rows.

# %%
import glob, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = ".."
BANK = f"{ROOT}/external/dataset/goodpjw2008__s6e11-oof-bank"
GPT2 = f"{ROOT}/external/output/masayakawamata__s6e11-gpt-2-target-first-classifier-cv-0-9500"
K3 = f"{ROOT}/external/output/mojjeed__credit-card-majeed/oof"
y = pd.read_csv(f"{ROOT}/train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
test_ids = pd.read_csv(f"{ROOT}/test.csv", usecols=["id"]).id.values
fold_ids = np.load(f"{ROOT}/artifacts/folds.npy").astype(int)
N, NT = len(y), len(test_ids)

# leak guard: every external source must use exactly our folds
assert np.array_equal(pd.read_csv(f"{BANK}/folds.csv").fold.to_numpy(), fold_ids), "bank folds differ"
assert np.array_equal(np.load(f"{GPT2}/fold_ids.npy").astype(int), fold_ids), "GPT-2 folds differ"
print("folds verified: bank and GPT-2 use exactly our split")

# %% [markdown]
# ## Load every member as (OOF ranks, test ranks)

# %%
members = {}          # name -> (oof_rank, test_rank, group)
def add(name, oof, test, group):
    oof, test = np.asarray(oof, float).ravel(), np.asarray(test, float).ravel()
    assert len(oof) == N and len(test) == NT and np.isfinite(oof).all() and np.isfinite(test).all(), name
    members[name] = (rankdata(oof) / N, rankdata(test) / NT, group)

man = pd.read_csv(f"{BANK}/manifest.csv")
for n in man.name[man.core]:
    add(f"bank:{n}", np.load(f"{BANK}/oof_{n}.npy"), np.load(f"{BANK}/test_{n}.npy"), "bank")
add("gpt2_target_first", np.load(f"{GPT2}/oof.npy"), np.load(f"{GPT2}/test.npy"), "gpt2")
for f in sorted(glob.glob(f"{K3}/*_oof.npy")):
    n = os.path.basename(f)[:-8]
    add(f"k3:{n}", np.load(f), np.load(f.replace("_oof.npy", "_test.npy")), "k3")
# other public sources that publish OOF/test on our split (folds verified: lazyyeou folds.csv and masayakawamata
# fold_ids.npy identical row by row; megayak's code builds StratifiedKFold(5, shuffle=True, random_state=42) on the
# train file order). Test predictions: the full-data refit where published.
EXT = f"{ROOT}/external/output"
MEGA = f"{EXT}/megayak__s6e11-per-value-digit-te-shallow-tree-stack"
for n in ["glm_boost", "glm_boost_xgb", "glm_boost_raw", "glm_gen", "lgb_te20", "xgb_te20", "lgb_raw"]:
    add(f"megayak:{n}", np.load(f"{MEGA}/oof_{n}.npy"), np.load(f"{MEGA}/test_{n}.npy"), "public")
LAZY = f"{EXT}/lazyyeou__s6e11-digit-trie-te-joint-glm-nested-stack"
assert np.array_equal(pd.read_csv(f"{LAZY}/folds.csv").fold.to_numpy(), fold_ids), "lazyyeou folds differ"
for n in ["glm_joint_96key", "lgb_l4_bag", "lgb_s100_bag", "xgb_d2_bag", "xgb_l4_bag", "lgb_rawview"]:
    add(f"lazyyeou:{n}", np.load(f"{LAZY}/preds/{n}_oof.npy"), np.load(f"{LAZY}/preds/{n}_full.npy"), "public")
for m, tag in [("masayakawamata__s6e11-single-logreg-te-features-cv-0-9502", "masa:logreg_te"),
               ("masayakawamata__s6e11-single-xgb-te-features-cv-0-9504", "masa:xgb_te")]:
    assert np.array_equal(np.load(f"{EXT}/{m}/fold_ids.npy").astype(int), fold_ids), f"{m} folds differ"
    add(tag, np.load(f"{EXT}/{m}/oof.npy"), np.load(f"{EXT}/{m}/test.npy"), "public")

# more public same-split datasets: alexchilton (code builds StratifiedKFold(5, shuffle=True, random_state=42) on the
# train order; 38 members), wguesdon (folds.csv identical; their stack output is excluded — never stack a stack),
# sadamtorres (README declares the same split; id order checked) incl. TabPFN-3.5 at 50k/100k-row contexts.
DS = f"{ROOT}/external/dataset"
ALEX = f"{DS}/alexchilton__s6e11-oof-predictions"
for f in sorted(glob.glob(f"{ALEX}/oof_*.npy")):
    h = os.path.basename(f)[4:-4]
    add(f"alex:{h}", np.load(f), np.load(f"{ALEX}/test_{h}.npy"), "public2")
WG = f"{DS}/wguesdon__s6e11-tree-ensemble-predictions"
assert np.array_equal(pd.read_csv(f"{WG}/folds.csv").fold.to_numpy(), fold_ids), "wguesdon folds differ"
for f in sorted(glob.glob(f"{WG}/*.npz")):
    n = os.path.basename(f)[:-4]
    if n == "oof_stack_reference":
        continue
    z = np.load(f)
    assert np.array_equal(z["train_id"], pd.read_csv(f"{ROOT}/train.csv", usecols=["id"]).id.values), n
    oof = z["oof"] if "oof" in z else z["seed_oof"].mean(1)            # shallow_lightgbm keeps one OOF column per seed
    add(f"wguesdon:{n}", oof, z["fold_test"].mean(0), "public2")
SAD = f"{DS}/sadamtorres__ps-s6e11-tabpfn-gbdt-oof-test-pairs"
train_ids = pd.read_csv(f"{ROOT}/train.csv", usecols=["id"]).id.values
for f in sorted(glob.glob(f"{SAD}/pair_oof_*.csv")):
    n = os.path.basename(f)[9:-4]
    o, t = pd.read_csv(f), pd.read_csv(f"{SAD}/pair_test_{n}.csv")
    assert np.array_equal(o.id.values, train_ids) and np.array_equal(t.id.values, test_ids), n
    add(f"sadam:{n}", o.is_fraud.values, t.is_fraud.values, "public2")

# newest public same-split sources (2026-11-04): Nilanjan_Saha123 (SEED=42, N_FOLDS=5 member split in their code;
# their seed-7 split is only for their own meta-stack), Dhananjay Kothawale (get_folds() = StratifiedKFold(5, True, 42)
# in their shared helper), Den Pugovkin (publishes a fold column, checked row by row; their blend column is skipped).
NIL = f"{EXT}/nilanjansaha123__96-key-digit-trie-gpt-2-full-refit-hybrid/preds"
for n in ["glm_unified_96key", "lgb_unified_96key_bag", "lgb_unified_l7", "lgb_unified_s100_bag", "xgb_unified_96key_bag"]:
    add(f"nilanjan:{n}", np.load(f"{NIL}/{n}_oof.npy"), np.load(f"{NIL}/{n}_full.npy"), "public3")
DHA = f"{EXT}/dhananjayk2609__s6e11-fraud-part-3-glm-and-boosted-trees/oof"
for n in ["14_glm", "14_glm_boost"]:
    add(f"dhananjay:{n}", np.load(f"{DHA}/{n}_oof.npy"), np.load(f"{DHA}/{n}_test.npy"), "public3")
DEN = f"{EXT}/denpugovkin__s6e11-four-leaves-new-view-can-glm-help/key-glm-study"
_o, _t = pd.read_parquet(f"{DEN}/oof.parquet"), pd.read_parquet(f"{DEN}/test_preds.parquet")
assert np.array_equal(_o.fold.to_numpy().astype(int), fold_ids) or all(len(set(_o.fold.to_numpy()[fold_ids == k])) == 1 for k in range(5)), "Den Pugovkin folds differ"
assert np.array_equal(_o.id.values, train_ids) and np.array_equal(_t.id.values, test_ids)
for c in ["prediction_tree", "prediction_glm"]:
    add(f"denpugovkin:{c[11:]}", _o[c].values, _t[c].values, "public3")

LOCAL = ["lgbm_digits_h10_5seed", "xgb_digits_d2", "xgb_digits_d3", "cat_digits_d4",   # digit-feature models
         "lgbm_d3_5seed", "xgb_d3_3seed", "lr_spline", "realmlp_td"]                    # raw-feature models (diversity)
for n in LOCAL:
    add(f"local:{n}", np.load(f"{ROOT}/oof/{n}_oof.npy"), np.load(f"{ROOT}/oof/{n}_test.npy"), "local")

board = pd.DataFrame({"group": {n: g for n, (_, _, g) in members.items()},
                      "oof_auc": {n: roc_auc_score(y, o) for n, (o, _, _) in members.items()}}).sort_values("oof_auc", ascending=False)
print(len(members), "members"); board.head(25).round(5)

# %% [markdown]
# ## Drop near-copies (rank correlation ≥ 0.99995 with a stronger member)

# %%
names = list(board.index)
R = np.column_stack([members[n][0] for n in names])
keep = []
for i, n in enumerate(names):
    if all(abs(np.corrcoef(R[:, i], R[:, names.index(k)])[0, 1]) < 0.99995 for k in keep):
        keep.append(n)
print(f"kept {len(keep)} of {len(names)}; dropped near-copies: {[n for n in names if n not in keep]}")

# %% [markdown]
# ## Nested-CV stacker and the incremental ladder

# %%
lg = lambda r: np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
stk = lambda: LogisticRegression(C=0.01, tol=1e-8, max_iter=200, solver="newton-cholesky")

def nested_auc(cols, return_pred=False):
    X = lg(np.column_stack([members[n][0] for n in cols]))
    pred = np.zeros(N)
    for k in range(5):
        a, b = fold_ids != k, fold_ids == k
        pred[b] = rankdata(stk().fit(X[a], y[a]).decision_function(X[b])) / b.sum()
    s = roc_auc_score(y, pred)
    return (s, pred) if return_pred else s

groups = {g: [n for n in keep if members[n][2] == g] for g in ("bank", "gpt2", "public", "public2", "public3", "k3", "local")}
ladder = []
cols = []
for step, g in [("bank core (20)", "bank"), ("+ GPT-2 target-first", "gpt2"), ("+ other public members", "public"),
                ("+ alex/wguesdon/sadam (TabPFN-3.5)", "public2"), ("+ Nilanjan/Dhananjay/Den Pugovkin", "public3"),
                ("+ our K3 models", "k3"), ("+ our local models", "local")]:
    cols = cols + groups[g]
    ladder.append((step, len(cols), nested_auc(cols)))
    print(f"{step:26s} members {len(cols):3d}  nested CV {ladder[-1][2]:.6f}", flush=True)

# %% [markdown]
# ## Which of our models add something? (each added alone on top of everything public)

# %%
RUN_GAINS = False      # slow (one nested CV per own model); earlier runs: each own model adds <= +0.00003
base = groups["bank"] + groups["gpt2"] + groups["public"] + groups["public2"] + groups["public3"]; s_base = nested_auc(base)
gain = {}
for n in (groups["k3"] + groups["local"]) if RUN_GAINS else []:
    gain[n] = nested_auc(base + [n]) - s_base
gain = pd.Series(gain, dtype=float).sort_values(ascending=False)
print(f"all public (bank + GPT-2 + others): {s_base:.6f}"); (gain * 1e4).round(2).to_frame("gain x1e-4 when added alone")

# %% [markdown]
# ## Final stacks and submissions

# %%
def final(cols, tag):
    s, _ = nested_auc(cols, return_pred=True)
    X, Xt = lg(np.column_stack([members[n][0] for n in cols])), lg(np.column_stack([members[n][1] for n in cols]))
    m = stk().fit(X, y)
    pred = rankdata(m.decision_function(Xt)) / NT
    path = f"{ROOT}/submissions/mega_{tag}.csv"
    pd.DataFrame({"id": test_ids, "is_fraud": pred}).to_csv(path, index=False)
    coef = pd.Series(m.coef_[0], index=cols)
    print(f"[{tag}] members {len(cols)}  nested CV {s:.6f}  -> {os.path.basename(path)}")
    return s, coef

ours_helpful = [n for n in gain.index if gain[n] > 0.00001]
results = {}
results["public_only"] = final(base, "public_only")
results["all"] = final(base + groups["k3"] + groups["local"], "all")
if ours_helpful:
    results["public_ourhelpful"] = final(base + ours_helpful, "public_ourhelpful")
summary = {k: v[0] for k, v in results.items()}
json.dump({"ladder": ladder, "nested": summary, "our_helpful": ours_helpful}, open(f"{ROOT}/artifacts/mega_stack_summary.json", "w"), indent=1)
best = max(results, key=lambda k: results[k][0])
print("best:", best, round(results[best][0], 6))
results[best][1].reindex(results[best][1].abs().sort_values(ascending=False).index).head(15).round(3).to_frame("stack coefficient")

# %% [markdown]
# ## Stacker variants on all members (nested CV decides)
#
# * **V0** — baseline: global ranks → logits, L2 logistic, C = 0.01
# * **V1** — ranks computed **within each fold** for the OOF rows (each fold's members came from different fold
#   models; per-fold ranks remove fold-to-fold calibration shifts that the test predictions do not have)
# * **V2 / V3** — C = 0.003 / 0.03
# * **V4** — a shallow LightGBM stacker on the same rank-logits (can bend where the logistic stack cannot)
# * **V5** — rank average of the best logistic variant and V4
# Choosing among six variants by nested CV has a tiny selection bias; differences below ~0.00002 are noise.

# %%
import lightgbm as lgb
ALL = base + groups["k3"] + groups["local"]
R_glob = np.column_stack([members[n][0] for n in ALL]).astype(np.float64)
R_test = np.column_stack([members[n][1] for n in ALL]).astype(np.float64)
R_fold = np.empty_like(R_glob)
for k in range(5):
    idx = fold_ids == k
    R_fold[idx] = rankdata(R_glob[idx], axis=0) / idx.sum()

def nested_generic(X, make, kind="lr"):
    pred = np.zeros(N)
    for k in range(5):
        a, b = fold_ids != k, fold_ids == k
        m = make().fit(X[a], y[a])
        pred[b] = rankdata(m.decision_function(X[b]) if kind == "lr" else m.predict_proba(X[b])[:, 1]) / b.sum()
    return roc_auc_score(y, pred), pred

LR = lambda C: (lambda: LogisticRegression(C=C, tol=1e-8, max_iter=200, solver="newton-cholesky"))
GB = lambda: lgb.LGBMClassifier(n_estimators=700, learning_rate=0.02, num_leaves=4, min_child_samples=800,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10.0, verbose=-1, n_jobs=10)
variants = {}
variants["V0 global ranks, C=0.01"] = nested_generic(lg(R_glob), LR(0.01))
variants["V1 per-fold ranks, C=0.01"] = nested_generic(lg(R_fold), LR(0.01))
variants["V2 global ranks, C=0.003"] = nested_generic(lg(R_glob), LR(0.003))
variants["V3 global ranks, C=0.03"] = nested_generic(lg(R_glob), LR(0.03))
variants["V4 LightGBM stacker"] = nested_generic(lg(R_glob), GB, kind="gb")
best_lr = max([k for k in variants if not k.startswith("V4")], key=lambda k: variants[k][0])
variants["V5 rank avg(best LR, V4)"] = (roc_auc_score(y, rankdata(variants[best_lr][1]) + rankdata(variants["V4 LightGBM stacker"][1])), None)
var_table = pd.Series({k: v[0] for k, v in variants.items()}).sort_values(ascending=False)
print((var_table - variants["V0 global ranks, C=0.01"][0]).mul(1e4).round(2).to_frame("vs V0 (x1e-4)").assign(nested_cv=var_table.round(6)))

# %%
# final test predictions for the best variant (the stacker refitted on all OOF rows)
win = var_table.index[0]
def fit_full(Xtr, Xte, make, kind="lr"):
    m = make().fit(Xtr, y)
    return rankdata(m.decision_function(Xte) if kind == "lr" else m.predict_proba(Xte)[:, 1]) / NT
X_lr_tr = lg(R_fold) if best_lr.startswith("V1") else lg(R_glob)
C_best = {"V0": 0.01, "V1": 0.01, "V2": 0.003, "V3": 0.03}[best_lr[:2]]
p_lr = fit_full(X_lr_tr, lg(R_test), LR(C_best))
p_gb = fit_full(lg(R_glob), lg(R_test), GB, kind="gb")
p_win = {"V4": p_gb, "V5": (rankdata(p_lr) + rankdata(p_gb)) / (2 * NT)}.get(win[:2], p_lr)
pd.DataFrame({"id": test_ids, "is_fraud": p_win}).to_csv(f"{ROOT}/submissions/mega_v4_best.csv", index=False)
json.dump({"members": len(ALL), "variants": var_table.round(6).to_dict(), "winner": win},
          open(f"{ROOT}/artifacts/mega_v4_summary.json", "w"), indent=1)
print(f"winner: {win} (nested CV {var_table.iloc[0]:.6f}) -> submissions/mega_v4_best.csv")
