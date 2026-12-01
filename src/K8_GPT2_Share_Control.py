# %% [markdown]
# # S6E11 | Two-Stack + GPT-2 Share | LB 0.95257
#
# **Playground Series S6E11 — Predicting Credit Card Fraud** · metric: ROC AUC · author: Mohammed Majeed
#
# 103 published models from ten community sources, all trained on the *same* five folds, pooled in two converged
# logistic stacks: one **with** masayakawamata's GPT-2 target-first classifier and one **without** it. Their rank mean
# is `submission.csv`. **No public submission file goes into it.**
#
# | file | what it is | nested CV | public LB |
# |---|---|---|---|
# | **`submission.csv`** | rank mean of the 103-member stack with GPT-2 and the 102-member stack without it | 0.95227 * | **0.95257** |
# | `submission_gpt2share.csv` | 0.5 Sovereign + 0.5 Part 8 (two public files) with its GPT-2 share lowered from 0.151 to 0.116 | none | 0.95240 |
# | *reference* | Malyshev Danil's *Getting Started*: 0.5 Sovereign + 0.5 Part 8 | none | 0.95238 |
#
# \* Three of the members were trained with 10 folds, and goodpjw2008 measured that such members raise a 5-fold
# nested CV by about 0.0002 without making the test predictions better. Compare this file by its public score, not
# by its CV.
#
# The second half of the notebook measures **how much weight any submission file gives GPT-2**, and shows that the
# public board has consistently preferred less of it than the CV does. Every public submission made while building
# this notebook is listed in section 9, including the ones that lost.
#
# **How to run.** Attach the competition data and the inputs in section 2. CPU only, about 4 minutes.

# %% [markdown]
# ## 1. The idea
#
# 1. **Pool everything that shares the split.** The community has published out-of-fold and test predictions for
#    over a hundred models on `StratifiedKFold(5, shuffle=True, random_state=42)`. Stacked row by row, they beat any
#    single model by a wide margin. Folds are checked row by row wherever a source publishes them.
# 2. **GPT-2 is the member every stack leans on most.** It scores only 0.9500 alone, yet removing it costs the stack
#    0.00035 of nested CV: it reads rows as text, the way the generator wrote them, so its errors differ from every
#    encoding-based model.
# 3. **The public board wants less of it than the CV does.** goodpjw2008 (Part 8) blended their stacks with and without
#    GPT-2: the CV is flat from weight 0.75 to 1.0, but the public board peaked at 0.5 (0.95235 against 0.95222 for
#    the pure GPT-2 stack). Our pool agreed: our earlier pure stack scored 0.95210, the 0.5 mix 0.95223. So
#    `submission.csv` is the 0.5 mix, a weight fixed by their public check, not tuned on ours.
# 4. **New members.** On 5 November Sadam Torres published four more members (a GLM and three GLM-boost models trained
#    with 10 folds and refit on all rows). With them the same recipe scored **0.95257** (99 members before: 0.95223).
#
# Then, separately: the GPT-2 share of a file can be **measured**, by regressing its test rank-logits on the
# members' test rank-logits, and **set**, by subtracting a multiple of GPT-2's rank-logit. Applied to the best public
# fusion, that gave 0.95240 (section 8).

# %% [markdown]
# ## 2. Credits and inputs
#
# Everything below is built from other people's published work. Thank you all; please upvote the sources.
#
# | source | what we use | attach as input |
# |---|---|---|
# | **masayakawamata** — [GPT-2 target-first](https://www.kaggle.com/code/masayakawamata/s6e11-gpt-2-target-first-classifier-cv-0-9500), [LogReg + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-logreg-te-features-cv-0-9502), [XGB + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504) | GPT-2 (the member this notebook is about) and two singles | the three notebooks' outputs |
# | **Chris Deotte** — [S6E10 1st place](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683) | the target-first GPT-2 recipe | — |
# | **goodpjw2008** — [S6E11 OOF Bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) (CC0), [series artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts), [the notebook series](https://www.kaggle.com/code/goodpjw2008/s6e11-part-10-test-bag-fusion-lb-0-95239) | 20 core members; Part 9's test-side bags; the converged stacker; the with/without-GPT-2 mix and its public curve; the 10-fold caveat; the Part 6, 7 and 8 files | both datasets and the notebook's output |
# | **Sadam Torres** — [TabPFN-3.5 + GBDT OOF/test pairs](https://www.kaggle.com/datasets/sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs) | 13 members: TabPFN-3.5, tuned GBDTs, a GLM and the 10-fold GLM-boost models | the dataset |
# | **megayak** — [Per-Value + Digit TE, Shallow-Tree Stack](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) | 7 members incl. the original GLM-boost | the notebook's output |
# | **lazyyeou** — [Digit-Trie TE, Joint GLM & Nested Stack](https://www.kaggle.com/code/lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack) | 6 members | the notebook's output |
# | **Nilanjan_Saha123** — [96-Key Digit-Trie + GPT-2](https://www.kaggle.com/code/nilanjansaha123/96-key-digit-trie-gpt-2-full-refit-hybrid) | 5 members | the notebook's output |
# | **Dhananjay Kothawale** — [Part 3: GLM and Boosted Trees](https://www.kaggle.com/code/dhananjayk2609/s6e11-fraud-part-3-glm-and-boosted-trees) | 2 members | the notebook's output |
# | **Den Pugovkin** — [Four Leaves, New View](https://www.kaggle.com/code/denpugovkin/s6e11-four-leaves-new-view-can-glm-help) | 2 members | the notebook's output |
# | **alex chilton** — [S6E11 OOF + test predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions) | 38 members | the dataset |
# | **Will (wguesdon)** — [Tree Ensemble Predictions](https://www.kaggle.com/datasets/wguesdon/s6e11-tree-ensemble-predictions) | 7 members (their stack output left out) | the dataset |
# | **Aman Atar** — [Sovereign Fusion](https://www.kaggle.com/code/amanatar/s6e11-sovereign-fusion-solution) | their public file (0.95237), in section 8 only | the notebook's output |
# | **Malyshev Danil** — [Getting Started](https://www.kaggle.com/code/malyshevdanil/predicting-credit-card-fraud-getting-started) | the 0.5 Sovereign + 0.5 Part 8 fusion (0.95238) that section 8 adjusts | — |

# %% [markdown]
# ## 3. Setup and source discovery
#
# Kaggle mounts inputs at different depths depending on the input type, so every source is found by a file that only
# it has. Missing sources are skipped.

# %%
import glob, hashlib, json, os, re, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORK", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
T0 = time.time()
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def dirs_with(filename):
    """Every directory under INPUT that contains `filename` (symlinked inputs included)."""
    return sorted({os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/{filename}", recursive=True)})


DATA = [d for d in dirs_with("train.csv") if "playground-series-s6e11" in d][0]
train = pd.read_csv(f"{DATA}/train.csv", usecols=["id", "is_fraud"])
test_ids = pd.read_csv(f"{DATA}/test.csv", usecols=["id"]).id.values
y = train.is_fraud.astype(int).values
N, NT = len(y), len(test_ids)
fold_ids = np.zeros(N, dtype=int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
    fold_ids[va] = k
print(f"train {N:,} rows ({y.mean():.3%} fraud) | test {NT:,} rows | folds {np.bincount(fold_ids)}")

# %% [markdown]
# ## 4. Load and verify every member
#
# `add()` checks shapes and finiteness and stores each member as ranks. `same_folds()` compares a published fold file
# with our split row by row; a source that fails is skipped rather than allowed to leak. Sources without a fold file
# build `StratifiedKFold(5, shuffle=True, random_state=42)` on the train file order in their published code.

# %%
members, report = {}, []


def add(name, oof, test, source):
    oof, test = np.asarray(oof, float).ravel(), np.asarray(test, float).ravel()
    if len(oof) != N or len(test) != NT or not (np.isfinite(oof).all() and np.isfinite(test).all()) or np.std(oof) == 0:
        print(f"  skipped {name}: wrong shape / non-finite / constant"); return
    if name in members:
        return
    members[name] = ((rankdata(oof) / N).astype(np.float32), (rankdata(test) / NT).astype(np.float32), source)


def same_folds(fold_array, source):
    ok = np.array_equal(np.asarray(fold_array).astype(int), fold_ids)
    if not ok:
        print(f"  !! {source}: published folds differ from ours -> source skipped")
    return ok


def load(source, fn):
    before = len(members)
    try:
        fn()
    except Exception as e:
        print(f"  !! {source}: {type(e).__name__}: {str(e)[:120]}")
    report.append((source, len(members) - before))
    print(f"{source:30s} +{len(members) - before} members")


def src_bank():
    for d in [d for d in dirs_with("manifest.csv") if os.path.exists(f"{d}/oof_gb_bag10.npy")][:1]:
        if not same_folds(pd.read_csv(f"{d}/folds.csv").fold.values, "goodpjw2008 bank"): return
        man = pd.read_csv(f"{d}/manifest.csv")
        for n in man.name[man.core]:
            add(f"bank:{n}", np.load(f"{d}/oof_{n}.npy"), np.load(f"{d}/test_{n}.npy"), "goodpjw2008")


def src_masa():
    # masayakawamata's format: oof.npy, test.npy, fold_ids.npy, manifest.json (GPT-2 and the two singles)
    for d in dirs_with("fold_ids.npy"):
        if not all(os.path.exists(f"{d}/{f}") for f in ("oof.npy", "test.npy", "manifest.json")): continue
        name = json.load(open(f"{d}/manifest.json")).get("name") or os.path.basename(d)
        if not same_folds(np.load(f"{d}/fold_ids.npy"), f"masayakawamata {name}"): continue
        tag = "gpt2_target_first" if "gpt2" in name.lower() else f"masa:{name}"
        add(tag, np.load(f"{d}/oof.npy"), np.load(f"{d}/test.npy"), "masayakawamata")


def src_megayak():
    for d in [d for d in dirs_with("oof_glm_boost.npy") if os.path.exists(f"{d}/test_glm_boost.npy")][:1]:
        for n in ["glm_boost", "glm_boost_xgb", "glm_boost_raw", "glm_gen", "lgb_te20", "xgb_te20", "lgb_raw"]:
            add(f"megayak:{n}", np.load(f"{d}/oof_{n}.npy"), np.load(f"{d}/test_{n}.npy"), "megayak")


def src_lazyyeou():
    for d in dirs_with("glm_joint_96key_oof.npy")[:1]:
        root = os.path.dirname(d) if os.path.basename(d) == "preds" else d
        if not same_folds(pd.read_csv(f"{root}/folds.csv").fold.values, "lazyyeou"): return
        for n in ["glm_joint_96key", "lgb_l4_bag", "lgb_s100_bag", "xgb_d2_bag", "xgb_l4_bag", "lgb_rawview"]:
            add(f"lazyyeou:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_full.npy"), "lazyyeou")


def src_nilanjan():
    # member split in their code: SEED = 42, N_FOLDS = 5 (their seed-7 split is only for their own meta-stack)
    for d in dirs_with("glm_unified_96key_oof.npy")[:1]:
        for n in ["glm_unified_96key", "lgb_unified_96key_bag", "lgb_unified_l7", "lgb_unified_s100_bag", "xgb_unified_96key_bag"]:
            add(f"nilanjan:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_full.npy"), "Nilanjan_Saha123")


def src_dhananjay():
    # get_folds() in their shared helper is StratifiedKFold(5, shuffle=True, random_state=42)
    for d in dirs_with("14_glm_boost_oof.npy")[:1]:
        for n in ["14_glm", "14_glm_boost"]:
            add(f"dhananjay:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_test.npy"), "Dhananjay Kothawale")


def src_denpugovkin():
    # publishes a fold column; checked as a relabelling of our folds (each of our folds maps to one of theirs)
    for d in dirs_with("test_preds.parquet")[:1]:
        o, t = pd.read_parquet(f"{d}/oof.parquet"), pd.read_parquet(f"{d}/test_preds.parquet")
        f = o.fold.to_numpy().astype(int)
        if not all(len(set(f[fold_ids == k])) == 1 for k in range(5)) or len(set(f)) != 5:
            print("  !! Den Pugovkin: folds differ -> skipped"); return
        if not (np.array_equal(o.id.values, train.id.values) and np.array_equal(t.id.values, test_ids)): return
        for c in ["prediction_tree", "prediction_glm"]:
            add(f"denpugovkin:{c[11:]}", o[c].values, t[c].values, "Den Pugovkin")


def src_alex():
    hexname = re.compile(r"^oof_[0-9a-f]{16}\.npy$")
    found = [d for d in dirs_with("oof_manifest.json") if glob.glob(f"{d}/oof_*.npy")] or sorted(
        {os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/oof_*.npy", recursive=True) if hexname.match(os.path.basename(p))})
    for d in found[:1]:
        man = json.load(open(f"{d}/oof_manifest.json")) if os.path.exists(f"{d}/oof_manifest.json") else {}
        keys = list(man) or [os.path.basename(f)[4:-4] for f in glob.glob(f"{d}/oof_*.npy") if hexname.match(os.path.basename(f))]
        for h in sorted(keys):
            if os.path.exists(f"{d}/oof_{h}.npy") and os.path.exists(f"{d}/test_{h}.npy"):
                label = re.sub(r"[^A-Za-z0-9]+", "_", man.get(h, {}).get("name", h)).strip("_")
                add(f"alex:{label}_{h[:6]}", np.load(f"{d}/oof_{h}.npy"), np.load(f"{d}/test_{h}.npy"), "alex chilton")


def src_wguesdon():
    for d in dirs_with("encoded_lightgbm.npz")[:1]:
        if not same_folds(pd.read_csv(f"{d}/folds.csv").fold.values, "wguesdon"): return
        for f in sorted(glob.glob(f"{d}/*.npz")):
            n = os.path.basename(f)[:-4]
            if n == "oof_stack_reference":            # their stack's own output: never stack a stack
                continue
            z = np.load(f)
            if not np.array_equal(z["train_id"], train.id.values): continue
            oof = z["oof"] if "oof" in z else z["seed_oof"].mean(1)
            add(f"wguesdon:{n}", oof, z["fold_test"].mean(0), "Will (wguesdon)")


def src_sadam():
    for d in dirs_with("pair_oof_tabpfn_100k.csv")[:1]:
        for f in sorted(glob.glob(f"{d}/pair_oof_*.csv")):
            n = os.path.basename(f)[9:-4]
            o, t = pd.read_csv(f), pd.read_csv(f"{d}/pair_test_{n}.csv")
            if np.array_equal(o.id.values, train.id.values) and np.array_equal(t.id.values, test_ids):
                add(f"sadam:{n}", o.is_fraud.values, t.is_fraud.values, "Sadam Torres")


for source, fn in [("goodpjw2008 OOF bank", src_bank), ("masayakawamata (GPT-2 +2)", src_masa), ("megayak", src_megayak),
                   ("lazyyeou", src_lazyyeou), ("Nilanjan_Saha123", src_nilanjan), ("Dhananjay Kothawale", src_dhananjay),
                   ("Den Pugovkin", src_denpugovkin), ("alex chilton", src_alex), ("Will (wguesdon)", src_wguesdon),
                   ("Sadam Torres", src_sadam)]:
    load(source, fn)
print(f"\n{len(members)} members loaded ({time.time() - T0:.0f}s)")

# %% [markdown]
# ### Part 9's test-side bags
#
# goodpjw2008 refit the GLM booster 14 times and each residual MLP 8 times on all training rows; the bank's test
# columns use fewer of those refits. Part 9 replaced the three test columns by rank means of every refit
# (public +0.00001). We do the same. The OOF columns do not change, so neither does any CV number; the swap is
# applied only if the bagged column agrees with the bank's (rank correlation > 0.995), i.e. it is the same model.

# %%
TESTBAG = {"bank:gb_bag10": "gb_testbag_full.npy", "bank:gbn_bag5_w512": "gbn_w512_testbag_full.npy",
           "bank:gbn_bag5_w128": "gbn_w128_testbag_full.npy"}
for name, fn in TESTBAG.items():
    hits = dirs_with(fn)
    if not hits or name not in members:
        print(f"{name}: test bag not attached, bank column kept"); continue
    t = np.asarray(np.load(f"{hits[0]}/{fn}"), float).ravel()
    if len(t) != NT or not np.isfinite(t).all():
        print(f"{name}: test bag has the wrong shape, kept"); continue
    r = spearmanr(members[name][1], t).correlation
    if r > 0.995:
        o, _, s = members[name]
        members[name] = (o, (rankdata(t) / NT).astype(np.float32), s)
    print(f"{name:22s} <- {fn:28s} rank corr {r:.5f} {'swapped' if r > 0.995 else 'NOT swapped'}")

# %% [markdown]
# ## 5. The members
#
# Single-model OOF AUC by source. The strongest singles are the GLM-boost trees (0.9514-0.9515); GPT-2 sits at 0.9500,
# yet it is the member every stack leans on most, because it is the most *different*.

# %%
board = pd.DataFrame({"source": {n: s for n, (_, _, s) in members.items()},
                      "oof_auc": {n: roc_auc_score(y, o) for n, (o, _, _) in members.items()}}).sort_values("oof_auc", ascending=False)
summary = board.groupby("source").oof_auc.agg(members="size", best="max", median="median").sort_values("best", ascending=False)
print(summary.round(5).to_string())

fig, ax = plt.subplots(figsize=(8.5, 4.4))
order = list(summary.index)
for i, s in enumerate(order):
    v = board.oof_auc[board.source == s].values
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=18, alpha=0.75)
if "gpt2_target_first" in board.index:
    ax.axvline(board.oof_auc["gpt2_target_first"], color="crimson", ls="--", lw=1, label="GPT-2 target-first")
    ax.legend(loc="lower left", frameon=False)
ax.set_yticks(range(len(order)), order); ax.set_xlabel("single-model OOF AUC")
ax.set_title(f"{len(members)} members, by source", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Two stacks and their mix, by nested CV
#
# **Stacker:** L2 logistic regression on rank-logits, `C = 0.01`, solved to convergence with `newton-cholesky` (the
# OOF bank's recipe; a converged solver gives the same weights on any machine). **Nested CV:** for each fold *k* the
# stacker is fitted on the other four folds' OOF rows and scores fold *k*; the pooled AUC is reported. Test
# predictions come from a stacker fitted on all OOF rows.
#
# Stack A has every member; stack B is the same pool without GPT-2. The mix is the rank mean `w * A + (1 - w) * B`.

# %%
lg = lambda r: np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
stacker = lambda: LogisticRegression(C=0.01, tol=1e-8, max_iter=200, solver="newton-cholesky")


def X_of(cols, part=0):
    return lg(np.column_stack([members[n][part] for n in cols]).astype(np.float64))


def stack(cols):
    """nested OOF ranks (per fold), nested AUC, test ranks from the full fit, full-fit coefficients"""
    X, pred = X_of(cols), np.zeros(N)
    for k in range(5):
        a, b = fold_ids != k, fold_ids == k
        pred[b] = rankdata(stacker().fit(X[a], y[a]).decision_function(X[b])) / b.sum()
    full = stacker().fit(X, y)
    test = rankdata(full.decision_function(X_of(cols, 1))) / NT
    return pred, roc_auc_score(y, pred), test, pd.Series(full.coef_[0], index=cols)


def fold_line(p):
    return " ".join(f"{roc_auc_score(y[fold_ids == k], p[fold_ids == k]):.5f}" for k in range(5))


cols_A = list(board.index)
cols_B = [c for c in cols_A if c != "gpt2_target_first"]
oof_A, auc_A, test_A, coef_A = stack(cols_A)
print(f"stack A, with GPT-2    : {len(cols_A)} members, nested CV {auc_A:.6f}  ({time.time() - T0:.0f}s)", flush=True)
oof_B, auc_B, test_B, coef_B = stack(cols_B)
print(f"stack B, without GPT-2 : {len(cols_B)} members, nested CV {auc_B:.6f}  ({time.time() - T0:.0f}s)")

curve = []
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    p = w * oof_A + (1 - w) * oof_B
    curve.append((w, roc_auc_score(y, p)))
    print(f"weight of stack A {w:.2f}: nested CV {curve[-1][1]:.6f} | folds {fold_line(p)}")

W_MIX = 0.5                     # the point goodpjw2008's public check picked; not tuned on our own public scores
twostack = rankdata(W_MIX * test_A + (1 - W_MIX) * test_B) / NT
pd.DataFrame({"id": test_ids, "is_fraud": twostack}).to_csv(f"{WORK}/submission.csv", index=False)
print(f"\nsubmission.csv: rank mean of stack A and stack B, nested CV {dict(curve)[W_MIX]:.6f} (public LB 0.95257 on 5 Nov)")
print("submission.csv SHA-256", hashlib.sha256(open(f"{WORK}/submission.csv", "rb").read()).hexdigest())
new = [c for c in cols_A if c.startswith("sadam:v5") or c.startswith("sadam:v6")]
if new:
    print("\nweights of Sadam Torres's newest members in stack A (rank of |weight| among", len(cols_A), "members):")
    rk = coef_A.abs().rank(ascending=False)
    for c in new:
        print(f"  {c:22s} OOF {roc_auc_score(y, members[c][0]):.5f}  weight {coef_A[c]:+.3f}  (#{int(rk[c])})")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
ws, vs = zip(*curve)
axes[0].plot(ws, vs, "o-", color="#2a78d6")
axes[0].axvline(W_MIX, color="#999", ls=":", lw=1)
for w, v in curve:
    axes[0].annotate(f"{v:.5f}", (w, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
axes[0].set_xlabel("weight of stack A (with GPT-2)"); axes[0].set_ylabel("nested CV AUC")
axes[0].set_title("The mix curve", loc="left", fontweight="bold")
top = coef_A.reindex(coef_A.abs().sort_values(ascending=False).index).head(12)
axes[1].barh(range(len(top)), top.values, color=["#2a78d6" if v > 0 else "#eb6834" for v in top.values])
axes[1].set_yticks(range(len(top)), top.index, fontsize=8.5); axes[1].invert_yaxis(); axes[1].axvline(0, color="#999", lw=0.8)
axes[1].set_title("Largest weights in stack A", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the curve.** Removing GPT-2 costs 0.00035 of nested CV, the largest single step in the pool. The curve is
# flat from 0.75 to 1.0 and falls slowly below that: the 0.5 mix gives up about 0.00005. On the public board the 0.5
# mix has won every time it was checked: goodpjw2008's pool (0.95235 vs 0.95222 for the pure GPT-2 stack) and ours
# (0.95223 vs 0.95210, with the 99 members we had before 5 November).
#
# **The four newest members.** Sadam Torres's GLM-boost models were trained with 10 folds, so their OOF predictions
# come from models that saw 90% of the rows, not 80%. The stacker sees them as stronger than they are and gives them
# large weights, and the nested CV rises (0.95204 → 0.95227, the same +0.0002 goodpjw2008 measured for their own
# 10-fold members). That rise is not real. Their test predictions, however, are refits on all 700k rows, so heavy
# weights on them need not hurt, and the public board moved from 0.95223 to 0.95257. A move of 0.00034 is about the size
# of the public noise (section 9), and goodpjw2008's 10-fold members went the other way on the public board, so part of
# it may be luck.

# %% [markdown]
# ## 7. Measuring the GPT-2 share of any file
#
# Every strong file here is, to a very good approximation, a linear function of the members' test rank-logits.
# So regress a file's rank-logits on the 99 members' test rank-logits (plus an intercept) and read the GPT-2
# coefficient. Dividing by the file's own standard deviation makes files with different logit scales comparable.
# R² tells how much of the file the basis explains; it is above 0.9994 for every file below.
#
# The public files are found by name or, where a version matters, by SHA-256, so a re-run of a source notebook
# cannot silently change this one.

# %%
P8_SHA = "f273087c3324d11ef6068e3fef8ee4a573064b7070eb4411f9eaa76a54e79a8a"     # goodpjw2008 Part 8, public 0.95235
SOV_SHA = "d00fc61a239fb7c4ba84585779282fbe5d663863ae4a992b6b40ec7497b85364"    # amanatar Sovereign Fusion, public 0.95237
_sha_cache = {}


def by_sha(sha):
    for p in sorted(glob.glob(f"{INPUT}/**/*.csv", recursive=True)):
        if os.path.getsize(p) < 6_000_000 or os.path.getsize(p) > 12_000_000:
            continue
        if p not in _sha_cache:
            _sha_cache[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if _sha_cache[p] == sha:
            return p
    return None


def by_name(fname, hint):
    hits = [p for p in glob.glob(f"{INPUT}/**/{fname}", recursive=True) if hint in p]
    return hits[0] if hits else None


def read_ranks(path):
    f = pd.read_csv(path)
    assert np.array_equal(f.id.values, test_ids) and np.isfinite(f.is_fraud).all(), path
    return rankdata(f.is_fraud.values) / NT


names_all = list(members)
GI = names_all.index("gpt2_target_first")
Z1 = np.column_stack([X_of(names_all, 1), np.ones(NT)])
z_gpt2 = lg(members["gpt2_target_first"][1].astype(np.float64))


def gpt2_share(ranks):
    t = lg(ranks)
    beta = np.linalg.lstsq(Z1, t, rcond=None)[0]
    r2 = 1 - np.var(t - Z1 @ beta) / np.var(t)
    return beta[GI] / np.std(t), r2


p_sov, p_p8 = by_sha(SOV_SHA), by_sha(P8_SHA)
assert p_sov and p_p8, "attach amanatar's Sovereign Fusion output and goodpjw2008's series notebook output (Part 8 file)"
files = {"stack A (with GPT-2)": (test_A, None), "stack B (without GPT-2)": (test_B, None),
         "two-stack 0.5 mix (ours, submission.csv)": (twostack, 0.95257)}
for label, fname, lb in [("Part 6 (no GPT-2)", "submission_part6.csv", 0.95215), ("Part 7 (with GPT-2)", "submission_part7.csv", 0.95222),
                         ("Part 8 mix 0.75", "submission_mix75.csv", 0.95232)]:
    p = by_name(fname, "s6e11-part")
    if p: files[label] = (read_ranks(p), lb)
sov, p8 = read_ranks(p_sov), read_ranks(p_p8)
files["Part 8 mix 0.5"] = (p8, 0.95235)
files["Sovereign Fusion"] = (sov, 0.95237)
base = rankdata(0.5 * sov + 0.5 * p8) / NT
files["0.5 Sovereign + 0.5 Part 8"] = (base, 0.95238)

share_tab = pd.DataFrame([(k, *gpt2_share(v), lb) for k, (v, lb) in files.items()],
                         columns=["file", "GPT-2 share", "R2", "public LB"]).set_index("file")
print(share_tab.round({"GPT-2 share": 4, "R2": 5}).to_string())

# %% [markdown]
# **What the table says.** The two pure GPT-2 stacks (ours and Part 7) sit at 0.23; the two no-GPT-2 stacks at 0.
# The two 0.5 mixes, built from different pools by different people, land at almost the same share (ours 0.112,
# Part 8 0.116), and that is where goodpjw2008's public curve peaked. The public fusions sit higher: Sovereign at
# 0.186, the 0.95238 file at 0.151.

# %% [markdown]
# ## 8. Setting the share of a public fusion: `submission_gpt2share.csv`
#
# The best public fusion, 0.5 Sovereign + 0.5 Part 8 (0.95238), sits at share 0.151. Lower it to 0.116 and change
# nothing else: `new = rank( logit(rank(base)) - alpha * logit(rank(GPT-2)) )`, with `alpha` found by bisection.
# The `alpha` of the scored file is frozen below; the notebook recomputes it and checks that the two agree.
#
# This file is half public files without OOF predictions, so it has no CV. It scored 0.95240: +0.00002 over its base,
# far inside the noise, and below `submission.csv`. It is kept because the measurement is reusable.

# %%
SHARE_TARGET = 0.116            # both 0.5 mixes; the peak of goodpjw2008's public curve
ALPHA = 0.08012304017320272     # the bisection result below, frozen when the file was scored


def adjust(alpha):
    return rankdata(lg(base) - alpha * z_gpt2) / NT


lo, hi = 0.0, 0.3
for _ in range(30):
    mid = (lo + hi) / 2
    if gpt2_share(adjust(mid))[0] > SHARE_TARGET: lo = mid
    else: hi = mid
print(f"bisection alpha {lo:.6f} | frozen alpha {ALPHA:.6f}")
assert abs(lo - ALPHA) < 1e-3, "the share estimate moved: check that the attached inputs are the pinned versions"

final = adjust(ALPHA)
s, r2 = gpt2_share(final)
print(f"GPT-2 share {gpt2_share(base)[0]:.4f} -> {s:.4f} | 1 - rank correlation with the 0.95238 base "
      f"{(1 - spearmanr(final, base).correlation) * 1e4:.2f}e-4")
pd.DataFrame({"id": test_ids, "is_fraud": final}).to_csv(f"{WORK}/submission_gpt2share.csv", index=False)
print("submission_gpt2share.csv written (public LB 0.95240)")

fig, ax = plt.subplots(figsize=(8.5, 4.2))
pts = share_tab.dropna(subset=["public LB"])
pts = pd.concat([pts, pd.DataFrame({"GPT-2 share": [s], "public LB": [0.95240]}, index=["submission_gpt2share.csv"])])
color = {k: ("#eb6834" if "ours" in k or "gpt2share" in k else "#1baf7a" if ("Sovereign" in k) else "#2a78d6" if "Part" in k else "#898781") for k in pts.index}
for k, row in pts.iterrows():
    ax.scatter(row["GPT-2 share"], row["public LB"], s=60, color=color[k], zorder=3)
    ax.annotate(k, (row["GPT-2 share"], row["public LB"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
gp = pts.loc[[k for k in pts.index if k.startswith("Part")]].sort_values("GPT-2 share")
ax.plot(gp["GPT-2 share"], gp["public LB"], color="#2a78d6", lw=1, alpha=0.6)
ax.axvline(SHARE_TARGET, color="#999", ls=":", lw=1)
ax.set_xlabel("GPT-2 share (coefficient / sd of the file's rank-logit)"); ax.set_ylabel("public LB")
ax.set_title("Public score against GPT-2 share", loc="left", fontweight="bold")
ax.set_xlim(-0.02, 0.33)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. Every public submission made for this notebook
#
# Six file submissions on 5 November, in order. Rows 1-4 used the 99 members available that morning; Sadam Torres's
# four new members arrived before row 6. Rows 2-4 added one of our files to the 0.95238 fusion at a third of the
# weight, and all three lost.
#
# | # | file | public LB |
# |---|---|---|
# | 1 | two-stack, 99 members | 0.95223 |
# | 2 | 1/3 two-stack + 1/3 Sovereign + 1/3 Part 8 | 0.95235 |
# | 3 | 1/3 stack B (no GPT-2) + 1/3 Sovereign + 1/3 Part 8 | 0.95236 |
# | 4 | 1/3 two-stack of a 45-member core pool + 1/3 Sovereign + 1/3 Part 8 | 0.95233 |
# | 5 | 0.5 Sovereign + 0.5 Part 8, GPT-2 share 0.151 → 0.116 (`submission_gpt2share.csv`) | 0.95240 |
# | 6 | **two-stack, 103 members (`submission.csv`)** | **0.95257** |
#
# How much can one public score say? Draw 60,000 rows (the public share) from the nested OOF predictions and compare
# two of our files on each draw:

# %%
def public_draws(pred_a, pred_b, draws=300, rows=60000, seed=0):
    rng, d = np.random.default_rng(seed), []
    for _ in range(draws):
        i = rng.choice(N, rows, replace=False)
        d.append(roc_auc_score(y[i], pred_a[i]) - roc_auc_score(y[i], pred_b[i]))
    return np.array(d)


mix_oof = W_MIX * oof_A + (1 - W_MIX) * oof_B
fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
for ax, (label, pa, pb) in zip(axes, [("stack A vs stack B", oof_A, oof_B), ("stack A vs the 0.5 mix", oof_A, mix_oof)]):
    d = public_draws(pa, pb)
    true = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    print(f"{label:24s}: all rows {true * 1e4:+.2f}e-4 | 60k-row draws {d.mean() * 1e4:+.2f} ± {d.std() * 1e4:.2f} "
          f"(x1e-4) | opposite sign in {np.mean(np.sign(d) != np.sign(true)):.0%} of draws")
    ax.hist(d * 1e4, bins=40, color="#9ec5f4"); ax.axvline(true * 1e4, color="crimson", lw=1.5)
    ax.axvline(0, color="#555", lw=0.8); ax.set_title(label, fontsize=10); ax.set_xlabel("AUC difference on a draw (x1e-4)")
plt.tight_layout(); plt.show()
print(f"total run time {time.time() - T0:.0f}s")

# %% [markdown]
# Even the 0.00035 that GPT-2 is worth comes out with the wrong sign on a fair share of public-sized draws. The +0.00002
# of row 5 is far below that, and the +0.00034 of row 6 is about one standard deviation. The one thing that is *not* a
# single draw is the direction of the GPT-2 effect: three pairs of files (goodpjw2008's mix against their pure stack,
# ours against ours, and row 5 against its base) all moved the same way when the GPT-2 share went down towards
# 0.116. That is still three comparisons on the same 20% of rows, and they may not hold on the private board.

# %% [markdown]
# ## 10. Limitations and how to reuse this
#
# * **`submission.csv`'s nested CV is optimistic.** Three members were trained with 10 folds (section 6). Without the
#   four newest members the same recipe has nested CV 0.95204 and public 0.95223.
# * **`submission_gpt2share.csv` has no CV.** Half of it is public files without OOF predictions.
# * **Inputs change.** Sadam Torres's dataset grew from 9 to 13 members on 5 November and moved this file by 4.7e-4.
#   A newer version of any source will change the members; the notebook prints the SHA-256 of `submission.csv`
#   so you can tell whether you reproduced the scored file.
# * **Why the public board prefers less GPT-2 is not known.** It may be the public 20% of rows; the nested CV does
#   not see it (section 6). A second GPT-2 seed, which goodpjw2008 is training, would tell whether it is that model's
#   test-side noise.
# * **The share is a projection.** It assumes a file is close to linear in the members' rank-logits; R² above 0.9994
#   says that holds for every file here, but check it before applying `gpt2_share()` to a file built differently.
# * **Reuse.** `gpt2_share(ranks)` works on any submission file once the members are loaded, and `adjust(alpha)`
#   works on any base. Attach the pinned inputs: a re-run of a source notebook changes its files, and the SHA-256
#   checks will stop rather than score something else.
