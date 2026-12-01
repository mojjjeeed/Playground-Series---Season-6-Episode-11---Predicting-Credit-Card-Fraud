# %% [markdown]
# # S6E11 | 98-Member Two-Stack Mix + Public Fusion
#
# **Playground Series S6E11 — Predicting Credit Card Fraud** · metric: ROC AUC · author: Mohammed Majeed
#
# Two parts, kept apart on purpose:
#
# 1. **A stack we can score honestly.** 98 published models from eleven community sources, every one trained on the
#    *same* five folds, pooled in two converged logistic stacks: one **with** the GPT-2 target-first classifier and
#    one **without** it. Their rank mean is our own file, `submission_twostack.csv`, and every number about it is
#    nested cross-validation.
# 2. **A public fusion.** That file, rank-averaged with the two strongest public files (amanatar's Sovereign Fusion and
#    goodpjw2008's Part 9 stack). This is `submission.csv`. Half of it is public submission files, so it has **no
#    out-of-fold score**; its weights are fixed, not tuned, and only the public board checks it.
#
# RESULTS_TABLE
#
# **How to run.** Attach the competition data and the inputs listed in section 2. A source that is not attached is
# skipped with a message. CPU only, about 15 minutes.

# %% [markdown]
# ## 1. Why two stacks, and why fuse
#
# The rows of this competition were written by a language model (GReaT-style: *"column is value"* text, label
# first). Two consequences shape every strong solution:
#
# * **Every exact value and every digit key carries its own fraud rate**, so per-value and digit target encodings,
#   shallow trees and GLMs, and trees started from a GLM's logit (megayak's GLM-boost) do most of the work.
# * **A model that reads rows as text adds what nothing else does.** masayakawamata's GPT-2 target-first classifier
#   (Chris Deotte's S6E10 recipe) scores only 0.9500 alone but gets the largest weight in every stack.
#
# goodpjw2008's Part 8 found something odd about that second point: the stack with GPT-2 has the better CV, but the
# **rank mean of the stack with GPT-2 and the stack without it** scored better on the public board (0.95235 vs
# 0.95222), at a CV cost of only 0.00007. We apply the same idea to a larger, different pool (98 members against
# their 65; GPT-2 is the only member we share by construction), and measure the whole mix curve by nested CV.
#
# The top of the public board (0.9523-0.9524) is a family of public files blended with each other. The 0.95238
# *Getting Started* file is `0.5 Sovereign Fusion + 0.5 Part 8`. Our two-stack file is built from a different pool
# by a different person, so it carries errors those files do not share, and section 7 adds it to them.

# %% [markdown]
# ## 2. Credits and inputs
#
# Everything below is built from other people's published work. Thank you all; please upvote the sources.
#
# | source | what we use | attach as input |
# |---|---|---|
# | **goodpjw2008** — [S6E11 OOF Bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) (CC0), [series artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts), [Part 10 notebook](https://www.kaggle.com/code/goodpjw2008/s6e11-part-10-test-bag-fusion-lb-0-95239) | 20 core members; Part 9's test-side bags of the GLM booster and the two residual MLPs; the converged-stacker recipe; the with/without-GPT-2 mix idea; Part 9's file for the fusion | the two datasets and the notebook's output |
# | **masayakawamata** — [GPT-2 target-first](https://www.kaggle.com/code/masayakawamata/s6e11-gpt-2-target-first-classifier-cv-0-9500), [LogReg + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-logreg-te-features-cv-0-9502), [XGB + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504) | GPT-2 and two singles | the three notebooks' outputs |
# | **Chris Deotte** — [S6E10 1st place](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683) | the target-first GPT-2 recipe | — |
# | **megayak** — [Per-Value + Digit TE, Shallow-Tree Stack](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) | 7 members incl. the original GLM-boost | the notebook's output |
# | **lazyyeou** — [Digit-Trie TE, Joint GLM & Nested Stack](https://www.kaggle.com/code/lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack) | 6 seed bags and the joint GLM | the notebook's output |
# | **Nilanjan_Saha123** — [96-Key Digit-Trie + GPT-2](https://www.kaggle.com/code/nilanjansaha123/96-key-digit-trie-gpt-2-full-refit-hybrid) | 5 members (96-key GLM, shallow-tree bags) | the notebook's output |
# | **Dhananjay Kothawale** — [Part 3: GLM and Boosted Trees](https://www.kaggle.com/code/dhananjayk2609/s6e11-fraud-part-3-glm-and-boosted-trees) | 2 members (GLM, GLM-boost) | the notebook's output |
# | **Den Pugovkin** — [Four Leaves, New View](https://www.kaggle.com/code/denpugovkin/s6e11-four-leaves-new-view-can-glm-help) | 2 members (tree, key GLM) | the notebook's output |
# | **alex chilton** — [S6E11 OOF + test predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions) | 38 members | the dataset |
# | **Will (wguesdon)** — [Tree Ensemble Predictions](https://www.kaggle.com/datasets/wguesdon/s6e11-tree-ensemble-predictions) | 7 tree members (their stack output left out) | the dataset |
# | **Sadam Torres** — [TabPFN-3.5 + GBDT OOF/test pairs](https://www.kaggle.com/datasets/sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs) | TabPFN-3.5 and tuned GBDTs | the dataset |
# | **Aman Atar** — [Sovereign Fusion](https://www.kaggle.com/code/amanatar/s6e11-sovereign-fusion-solution) | their public file (0.95237), in the fusion only | the notebook's output |
# | **Malyshev Danil** — [Getting Started](https://www.kaggle.com/code/malyshevdanil/predicting-credit-card-fraud-getting-started) | the idea of rank-blending the Sovereign file with goodpjw2008's series (their 0.95238) | — |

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
# stacker is fitted on the other four folds' OOF rows and scores fold *k*; the pooled AUC is reported. The test
# predictions come from a stacker fitted on all OOF rows.
#
# Stack A has every member. Stack B is the same pool without GPT-2. The mix is a rank mean `w * A + (1 - w) * B`,
# scored on the nested predictions for five values of `w`.

# %%
lg = lambda r: np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
stacker = lambda: LogisticRegression(C=0.01, tol=1e-8, max_iter=200, solver="newton-cholesky")


def X_of(cols, part=0):
    return lg(np.column_stack([members[n][part] for n in cols]).astype(np.float64))


def stack(cols):
    """nested OOF ranks (per fold), nested AUC, test ranks from the full fit, and the full-fit coefficients"""
    X, pred = X_of(cols), np.zeros(N)
    for k in range(5):
        a, b = fold_ids != k, fold_ids == k
        pred[b] = rankdata(stacker().fit(X[a], y[a]).decision_function(X[b])) / b.sum()
    full = stacker().fit(X, y)
    test = rankdata(full.decision_function(X_of(cols, 1))) / NT
    return pred, roc_auc_score(y, pred), test, pd.Series(full.coef_[0], index=cols)


cols_A = list(board.index)
cols_B = [c for c in cols_A if c != "gpt2_target_first"]
oof_A, auc_A, test_A, coef_A = stack(cols_A)
print(f"stack A, with GPT-2    : {len(cols_A)} members, nested CV {auc_A:.6f}  ({time.time() - T0:.0f}s)", flush=True)
oof_B, auc_B, test_B, coef_B = stack(cols_B)
print(f"stack B, without GPT-2 : {len(cols_B)} members, nested CV {auc_B:.6f}  ({time.time() - T0:.0f}s)")
print(f"rank correlation of the two test files: {spearmanr(test_A, test_B).correlation:.6f}")


def fold_line(p):
    return " ".join(f"{roc_auc_score(y[fold_ids == k], p[fold_ids == k]):.5f}" for k in range(5))


curve = []
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    p = w * oof_A + (1 - w) * oof_B
    curve.append((w, roc_auc_score(y, p)))
    print(f"weight of stack A {w:.2f}: nested CV {curve[-1][1]:.6f} | folds {fold_line(p)}")

# %% [markdown]
# **Reading the curve.** Without GPT-2 the stack loses about 0.0004 of nested CV; that is the largest single step in
# the pool. The curve is flat near `w = 1` and falls slowly towards 0.5, so the mix at 0.5 gives up a few 1e-5 of CV
# for a file that leans less on one model. goodpjw2008 measured the same shape on their pool, and the public board
# preferred the 0.5 point there (0.95235 against 0.95222 for the pure GPT-2 stack). We use 0.5, the point their
# public check picked, not one chosen on our own public scores.

# %%
W_MIX = 0.5
twostack = rankdata(W_MIX * test_A + (1 - W_MIX) * test_B) / NT
auc_mix = dict(curve)[W_MIX]
pd.DataFrame({"id": test_ids, "is_fraud": twostack}).to_csv(f"{WORK}/submission_twostack.csv", index=False)
pd.DataFrame({"id": test_ids, "is_fraud": test_A}).to_csv(f"{WORK}/submission_stackA.csv", index=False)
print(f"submission_twostack.csv: rank mean of stack A and stack B, nested CV {auc_mix:.6f}")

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
# ## 7. Public fusion
#
# The fusion is a fixed rank mean of three files: our two-stack file, amanatar's Sovereign Fusion (public 0.95237) and
# goodpjw2008's Part 9 stack (public 0.95236, nested CV 0.95199). The two public files are pinned by SHA-256, so a
# re-run of their notebooks cannot silently change this one.
#
# **What this file is, plainly:** two thirds of it are public submission files with no out-of-fold predictions, so
# it has no CV score. Equal weights were fixed before the fusion was submitted. Its public score is the only check,
# and the public board scores about 20% of the test rows: two files closer than about ±0.0003 cannot be told apart by
# it. If you want a file you can defend out of fold, use `submission_twostack.csv`.

# %%
PUBLIC_FILES = {   # name: (file name, SHA-256 of the scored version, public LB)
    "sovereign": ("submission.csv", "d00fc61a239fb7c4ba84585779282fbe5d663863ae4a992b6b40ec7497b85364", 0.95237),
    "part9": ("submission_part9.csv", "PART9_SHA", 0.95236),
}
FUSION_W = {"twostack": 1 / 3, "sovereign": 1 / 3, "part9": 1 / 3}


def find_pinned(fname, sha):
    for p in glob.glob(f"{INPUT}/**/{fname}", recursive=True):
        if hashlib.sha256(open(p, "rb").read()).hexdigest() == sha:
            return p
    return None


ranks = {"twostack": twostack}
for name, (fname, sha, lb) in PUBLIC_FILES.items():
    p = find_pinned(fname, sha)
    assert p is not None, f"{name}: no attached {fname} with SHA-256 {sha[:12]}..; attach the pinned version"
    f = pd.read_csv(p)
    assert np.array_equal(f.id.values, test_ids) and np.isfinite(f.is_fraud).all(), name
    ranks[name] = rankdata(f.is_fraud.values) / NT
    print(f"{name:10s} {p.replace(INPUT, '')}  public {lb}")

names = list(ranks)
dist = pd.DataFrame([[(1 - spearmanr(ranks[a], ranks[b]).correlation) * 1e4 for b in names] for a in names], index=names, columns=names)
print("\n1 - rank correlation (x 1e-4):"); print(dist.round(2).to_string())

fusion = rankdata(sum(FUSION_W[n] * ranks[n] for n in names)) / NT
sub = pd.DataFrame({"id": test_ids, "is_fraud": fusion})
sub.to_csv(f"{WORK}/submission.csv", index=False)
print(f"\nsubmission.csv written {sub.shape} | weights {FUSION_W}")
print("SHA-256", hashlib.sha256(open(f"{WORK}/submission.csv", "rb").read()).hexdigest(), f"| {time.time() - T0:.0f}s")

# %% [markdown]
# ## 8. What the public board can tell
#
# Draw 60,000 rows (the public share) from the nested OOF predictions many times and compare two of our files on each
# draw. The spread is how much one public score can say about a difference of that size.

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

# %% [markdown]
# ## 9. Limitations
#
# * **The fusion has no CV.** It is two thirds public files whose OOF predictions are not published. Its public score
#   is one draw of about 60,000 rows; section 8 shows how wide such a draw is. The private board may rank it
#   differently.
# * **The 0.5 mix weight comes from someone else's public check**, not from our CV (which prefers 0.75-1.0 by a few
#   1e-5). We did not tune it on our own public scores.
# * **Shared members.** The pools overlap: the Part 9 stack and ours both contain GPT-2 and goodpjw2008's bank
#   members, and the Sovereign file contains parts of both. The fusion works only to the extent that the
#   remaining differences are noise that averages out.
# * **Inputs are pinned.** If a source notebook is re-run, re-attach the version that has the pinned file.
