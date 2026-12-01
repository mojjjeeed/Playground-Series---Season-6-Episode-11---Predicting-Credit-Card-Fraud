# %% [markdown]
# # S6E11 Fraud | 112-Member Same-Split Stack | Nested CV 0.95212 · LB 0.95204
#
# **Playground Series S6E11 — Predicting Credit Card Fraud** · metric: ROC AUC · author: Mohammed Majeed
#
# This notebook pools **112 models from nine sources**, every one of them trained on the *same* five folds, into one
# L2-regularised logistic stack. Every number in it is **nested cross-validation** (the stacker is fitted on four
# folds and scored on the fifth), so the stack's own fitting cannot flatter it. Most of the members are the
# community's published out-of-fold (OOF) predictions; the write-up credits each source and says, with numbers, how
# much each one adds.
#
# | stack | members | nested CV AUC | public LB |
# |---|---|---|---|
# | public OOF bank (goodpjw2008, 20 core members) | 20 | 0.951560 | |
# | + GPT-2 target-first classifier (masayakawamata) | 21 | 0.951935 | |
# | + megayak · lazyyeou · masayakawamata singles | 36 | 0.952027 | |
# | + alex chilton · Will · Sadam Torres (incl. TabPFN-3.5) | 90 | 0.952103 | |
# | + our own 22 models (this notebook's `submission.csv`) | **112** | **0.952116** | **0.95204** |
#
# **Contents**
# 1. [What the data is](#s1) · 2. [How the stack is built](#s2) · 3. [Credits](#s3) · 4. [Setup and discovery](#s4) ·
# 5. [Load and verify every source](#s5) · 6. [The members](#s6) · 7. [Nested CV ladder](#s7) ·
# 8. [The final stack](#s8) · 9. [What the public board can tell](#s9) · 10. [Our path, and what did not work](#s10) ·
# 11. [Limitations](#s11)
#
# **How to run.** Add the competition data, then any of the inputs listed in section 3 (each source that is not
# attached is skipped with a message; the stack is built from whatever is there). CPU is enough: about 5 minutes,
# or about 20 with `RUN_MEMBER_GAINS = True`.

# %% [markdown]
# <a id="s1"></a>
# ## 1. What the data is
#
# The rows were written by a **language model**. Playground data is synthetic; the S6E9 and S6E10 winners showed it is
# produced by a GPT-2 fine-tuned on an original dataset (GReaT), writing *"column is value"* text with **the label
# first**. This competition shows the same fingerprints, measured against the 20k-row original
# ([Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)):
#
# | fingerprint | original → competition | what it means |
# |---|---|---|
# | rare values get rarer | `is_foreign_transaction` 6.2% → 1.7%; `cvv_retry_count = 3` 0.08% → 0%; the most common category of every categorical gains share | sampling at temperature < 1 |
# | the label rate does **not** move | fraud 1.70% → 1.67% (while every flag shrank 2-6×) | the label was drawn first, from its prior |
# | invented numbers are token splices | 99.8% of `account_balance_usd` values absent from the original can be built from GPT-2 token pieces of original values (random numbers: 81%) | numbers were written token by token |
#
# Three consequences drive everything below:
# * **Every exact value carries its own fraud rate.** Target-encoding each value (and each digit key: cents, integer
#   part, leading digits) lifts a 4-leaf LightGBM from 0.9476 to 0.9503 CV
#   ([Georgy Mamarin's recipe](https://www.kaggle.com/code/georgymamarin/s6e11-fraud-lb-0-95095-shallow-digit-models)).
# * **Most of the signal is additive.** Trees *started from a GLM's logit* (megayak's GLM-boost) reach 0.9515.
# * **A model that reads rows the way they were written adds what nothing else does.** The GPT-2 target-first
#   classifier (Chris Deotte's S6E10 recipe, run here by masayakawamata) scores 0.9500 from text alone and gets the
#   largest weight in every stack.

# %% [markdown]
# <a id="s2"></a>
# ## 2. How the stack is built
#
# 1. **Same split everywhere.** Every member's OOF value for a row must come from a model that never saw that row,
#    *under the stacker's folds*. All members here use
#    `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train.csv` in file order. Sources that publish a
#    fold file are checked **row by row** (a mismatching source is skipped); the others build exactly that split in
#    their published code.
# 2. **Ranks, then logits.** AUC only depends on order, so each member is converted to ranks in (0, 1], then to
#    log-odds. This puts probabilities, margins and log-likelihood ratios on one scale.
# 3. **L2 logistic stacker solved to convergence** (`C = 0.01`, `newton-cholesky`, as recommended in the OOF bank's
#    README). The members are nearly collinear; strong shrinkage keeps the weights small and stable, and a converged
#    solver gives the same answer on any machine.
# 4. **Nested CV.** For each fold *k*, the stacker is fitted on the other four folds' OOF rows and scores fold *k*.
#    The pooled AUC of those scores is the number reported. The submission uses a stacker fitted on all OOF rows,
#    applied to the members' test predictions.
# 5. **No public-board tuning.** No weight or member was chosen by public score.

# %% [markdown]
# <a id="s3"></a>
# ## 3. Credits — and the inputs to attach
#
# This stack stands on other people's published work. Thank you all; please upvote the sources.
#
# | source | what we use | attach as input |
# |---|---|---|
# | **goodpjw2008** — [S6E11 OOF Bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) (CC0) and the [notebook series](https://www.kaggle.com/code/goodpjw2008/s6e11-part-7-gpt-2-mlp-stack-lb-0-95222) | 20 core members incl. GLM-boost bags, EBMs, GLMs; the converged-stacker recipe and the public-noise analysis idea | dataset `goodpjw2008/s6e11-oof-bank` |
# | **masayakawamata** — [GPT-2 target-first classifier](https://www.kaggle.com/code/masayakawamata/s6e11-gpt-2-target-first-classifier-cv-0-9500), [LogReg + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-logreg-te-features-cv-0-9502), [XGB + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504) | GPT-2 (largest stack weight) and two singles | dataset `masayakawamata/s6e11-gpt2-target-first-oof` (or that notebook's output) + the two notebooks' outputs |
# | **Chris Deotte** — [S6E10 1st place](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683) | the target-first GPT-2 recipe | — |
# | **megayak** — [Per-Value + Digit TE, Shallow-Tree Stack](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) | 7 members incl. the original GLM-boost | that notebook's output |
# | **lazyyeou** — [Digit-Trie TE, Joint GLM & Nested Stack](https://www.kaggle.com/code/lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack) | 6 seed bags and the joint GLM | that notebook's output |
# | **alex chilton** — [S6E11 OOF + test predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions) | 38 members | dataset `alexchilton/s6e11-oof-predictions` |
# | **Will (wguesdon)** — [S6E11 Tree Ensemble Predictions](https://www.kaggle.com/datasets/wguesdon/s6e11-tree-ensemble-predictions) | 7 tree members (their own stack output is left out) | dataset `wguesdon/s6e11-tree-ensemble-predictions` |
# | **Sadam Torres** — [TabPFN-3.5 + GBDT OOF/test pairs](https://www.kaggle.com/datasets/sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs) | TabPFN-3.5 (50k/100k contexts) and tuned GBDTs | dataset `sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs` |
# | **Georgy Mamarin** — [Shallow Digit Models](https://www.kaggle.com/code/georgymamarin/s6e11-fraud-lb-0-95095-shallow-digit-models) | the digit-key + per-value TE features behind our own models | — |
# | **Udit Jain** — [Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026) | the original data, for the generator analysis | — |
# | **Ours** | 22 members: GPU zoo (TabM, RealMLP, TabPFN v3, TabICL, XGBoost/CatBoost, LightGBM, GLM) and CPU digit/raw models | our notebook output + our OOF dataset (optional) |
#
# Tools: LightGBM, XGBoost, CatBoost, [pytabkit](https://github.com/dholzmueller/pytabkit) (RealMLP, TabM),
# [TabPFN](https://github.com/PriorLabs/TabPFN), [TabICL](https://github.com/soda-inria/tabicl), scikit-learn.

# %% [markdown]
# <a id="s4"></a>
# ## 4. Setup and source discovery
#
# Kaggle mounts inputs at different depths depending on the input type, so every source is found by a file that only
# it has. Missing sources are skipped.

# %%
import glob, json, os, re, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
RUN_MEMBER_GAINS = False       # True: measure what each of our models adds on top of all public members (~15 min)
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
# <a id="s5"></a>
# ## 5. Load and verify every source
#
# `add()` checks shapes and finiteness and stores each member as ranks. `same_folds()` compares a published fold file
# with our split row by row; a source that fails is skipped rather than allowed to leak.

# %%
members, report = {}, []


def add(name, oof, test, source):
    oof, test = np.asarray(oof, float).ravel(), np.asarray(test, float).ravel()
    if len(oof) != N or len(test) != NT or not (np.isfinite(oof).all() and np.isfinite(test).all()) or np.std(oof) == 0:
        print(f"  skipped {name}: wrong shape / non-finite / constant"); return
    if name in members:
        return                                             # the same member attached twice (dataset and notebook)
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
    print(f"{source:28s} +{len(members) - before} members")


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
    # split checked in megayak's code: StratifiedKFold(5, shuffle=True, random_state=42) on the train file order
    for d in [d for d in dirs_with("oof_glm_boost.npy") if os.path.exists(f"{d}/test_glm_boost.npy")][:1]:
        for n in ["glm_boost", "glm_boost_xgb", "glm_boost_raw", "glm_gen", "lgb_te20", "xgb_te20", "lgb_raw"]:
            add(f"megayak:{n}", np.load(f"{d}/oof_{n}.npy"), np.load(f"{d}/test_{n}.npy"), "megayak")


def src_lazyyeou():
    for d in dirs_with("glm_joint_96key_oof.npy")[:1]:
        root = os.path.dirname(d) if os.path.basename(d) == "preds" else d
        if not same_folds(pd.read_csv(f"{root}/folds.csv").fold.values, "lazyyeou"): return
        for n in ["glm_joint_96key", "lgb_l4_bag", "lgb_s100_bag", "xgb_d2_bag", "xgb_l4_bag", "lgb_rawview"]:
            add(f"lazyyeou:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_full.npy"), "lazyyeou")


def src_alex():
    # split checked in alex chilton's code: StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)
    # oof_manifest.json maps each file key to a readable model name; fall back to the hex file names without it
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
    # README of the dataset states StratifiedKFold(n_splits=5, shuffle=True, random_state=42); row order is checked
    for d in dirs_with("pair_oof_tabpfn_100k.csv")[:1]:
        for f in sorted(glob.glob(f"{d}/pair_oof_*.csv")):
            n = os.path.basename(f)[9:-4]
            o, t = pd.read_csv(f), pd.read_csv(f"{d}/pair_test_{n}.csv")
            if np.array_equal(o.id.values, train.id.values) and np.array_equal(t.id.values, test_ids):
                add(f"sadam:{n}", o.is_fraud.values, t.is_fraud.values, "Sadam Torres")


OURS_K3 = ["xgb_d2", "xgb_d3", "xgb_d4", "lgbm_h10_3seed", "lgbm_8leaf", "lgbm_extratrees", "cat_d4_gpu", "cat_d6_gpu",
           "logreg_te", "mlp_te", "realmlp", "tabm", "tabpfn3", "tabicl"]
OURS_LOCAL = ["lgbm_digits_h10_5seed", "xgb_digits_d2", "xgb_digits_d3", "cat_digits_d4",
              "lgbm_d3_5seed", "xgb_d3_3seed", "lr_spline", "realmlp_td"]


def src_ours():
    # our own members, built on the same split (StratifiedKFold(5, shuffle=True, random_state=42))
    for d in dirs_with("tabm_oof.npy")[:1]:
        for n in OURS_K3:
            if os.path.exists(f"{d}/{n}_oof.npy"):
                add(f"ours:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_test.npy"), "ours")
    for d in dirs_with("lgbm_digits_h10_5seed_oof.npy")[:1]:
        for n in OURS_LOCAL:
            if os.path.exists(f"{d}/{n}_oof.npy"):
                add(f"ours:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_test.npy"), "ours")


for source, fn in [("goodpjw2008 OOF bank", src_bank), ("masayakawamata (GPT-2 +2)", src_masa), ("megayak", src_megayak),
                   ("lazyyeou", src_lazyyeou), ("alex chilton", src_alex), ("Will (wguesdon)", src_wguesdon),
                   ("Sadam Torres", src_sadam), ("ours", src_ours)]:
    load(source, fn)
print(f"\n{len(members)} members loaded ({time.time() - T0:.0f}s)")

# %% [markdown]
# <a id="s6"></a>
# ## 6. The members
#
# Single-model OOF AUC by source. The strongest singles are the GLM-boost trees (0.9514-0.9515); GPT-2 sits at 0.9500
# but, as section 8 shows, it is the member the stack leans on most, because it is the most *different*.

# %%
board = pd.DataFrame({"source": {n: s for n, (_, _, s) in members.items()},
                      "oof_auc": {n: roc_auc_score(y, o) for n, (o, _, _) in members.items()}}).sort_values("oof_auc", ascending=False)
summary = board.groupby("source").oof_auc.agg(members="size", best="max", median="median").sort_values("best", ascending=False)
display(summary.round(5))

fig, ax = plt.subplots(figsize=(8.5, 4.2))
order = list(summary.index)
for i, s in enumerate(order):
    v = board.oof_auc[board.source == s].values
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=18, alpha=0.75)
ax.axvline(board.oof_auc[board.index == "gpt2_target_first"].max() if "gpt2_target_first" in board.index else np.nan,
           color="crimson", ls="--", lw=1, label="GPT-2 target-first")
ax.set_yticks(range(len(order)), order); ax.set_xlabel("single-model OOF AUC"); ax.legend(loc="lower left", frameon=False)
ax.set_title("Every member, by source", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# <a id="s7"></a>
# ## 7. Nested CV ladder
#
# Sources are added one group at a time; each step is the nested CV AUC of the converged stacker on all members so far.

# %%
lg = lambda r: np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
stacker = lambda: LogisticRegression(C=0.01, tol=1e-8, max_iter=200, solver="newton-cholesky")


def X_of(cols, part=0):
    return lg(np.column_stack([members[n][part] for n in cols]).astype(np.float64))


def nested_auc(cols):
    X, pred = X_of(cols), np.zeros(N)
    for k in range(5):
        a, b = fold_ids != k, fold_ids == k
        pred[b] = rankdata(stacker().fit(X[a], y[a]).decision_function(X[b])) / b.sum()
    return roc_auc_score(y, pred), pred


by_src = lambda *srcs: [n for n in board.index if members[n][2] in srcs]
steps = [("OOF bank (goodpjw2008)", ["goodpjw2008"]),
         ("+ GPT-2 target-first", None),
         ("+ megayak, lazyyeou, masa singles", ["megayak", "lazyyeou", "masayakawamata"]),
         ("+ alex chilton, Will, Sadam Torres", ["alex chilton", "Will (wguesdon)", "Sadam Torres"]),
         ("+ ours", ["ours"])]
cols, ladder = [], []
for label, srcs in steps:
    new = ["gpt2_target_first"] if srcs is None else [n for n in by_src(*srcs) if n != "gpt2_target_first" and n not in cols]
    new = [n for n in new if n in members and n not in cols]
    if not new:
        continue
    cols += new
    s, _ = nested_auc(cols)
    ladder.append((label, len(cols), s))
    print(f"{label:38s} members {len(cols):3d}  nested CV {s:.6f}", flush=True)

fig, ax = plt.subplots(figsize=(8.5, 3.6))
labels, vals = [l for l, _, _ in ladder], [v for _, _, v in ladder]
ax.barh(range(len(vals)), vals, color="#2a78d6"); ax.set_yticks(range(len(vals)), labels); ax.invert_yaxis()
ax.set_xlim(min(vals) - 0.0003, max(vals) + 0.00015); ax.set_xlabel("nested CV AUC")
for i, v in enumerate(vals):
    ax.text(v + 0.00001, i, f"{v:.5f}", va="center", fontsize=9)
ax.set_title("What each source adds (nested CV)", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the ladder.** The public bank alone is already 0.95156. **GPT-2 is the biggest single step (+0.00038)**:
# it reads rows as text the way they were written, so its errors differ from every encoding-based model. The other
# public sources add +0.00017 together. Our own 22 models add about +0.00001 — honest, small, positive: the public pool
# already covers what our GBDTs learn; what survives of ours are the most different members (TabM above all).

# %% [markdown]
# ### Optional: what each of our models adds on its own
# With `RUN_MEMBER_GAINS = True`, each of our models is added alone on top of every public member. Recorded run
# (× 1e-4): TabM **+0.13**, RealMLP +0.05, raw-feature 5-seed LightGBM +0.04, 3-seed digit LightGBM +0.03,
# MLP on encodings +0.02; the rest within ±0.02.

# %%
public_cols = [n for n in cols if members[n][2] != "ours"]
if RUN_MEMBER_GAINS and any(members[n][2] == "ours" for n in cols):
    s_pub, _ = nested_auc(public_cols)
    gains = {n: nested_auc(public_cols + [n])[0] - s_pub for n in cols if members[n][2] == "ours"}
    display((pd.Series(gains).sort_values(ascending=False) * 1e4).round(2).to_frame("gain x1e-4"))
else:
    print("skipped (set RUN_MEMBER_GAINS = True to measure)")

# %% [markdown]
# <a id="s8"></a>
# ## 8. The final stack
#
# The stacker is refitted on every OOF row and applied to the members' test predictions. Its largest coefficients
# show what it relies on: GPT-2 first, then the GLM-boost trees and EBMs, TabPFN-3.5 and our TabM. Negative weights
# are normal in a stack of near-collinear members: the stacker uses a member's errors to correct the others.

# %%
s_all, nested_all = nested_auc(cols)
final = stacker().fit(X_of(cols, 0), y)
test_pred = rankdata(final.decision_function(X_of(cols, 1))) / NT
pd.DataFrame({"id": test_ids, "is_fraud": test_pred}).to_csv(f"{WORK}/submission.csv", index=False)
print(f"submission.csv: {len(cols)} members, nested CV {s_all:.6f}, folds " +
      " ".join(f"{roc_auc_score(y[fold_ids == k], nested_all[fold_ids == k]):.5f}" for k in range(5)))

nested_pub = None
if public_cols and len(public_cols) < len(cols):        # a public-only variant, for anyone without our members
    s_pub, nested_pub = nested_auc(public_cols)
    m_pub = stacker().fit(X_of(public_cols, 0), y)
    pd.DataFrame({"id": test_ids, "is_fraud": rankdata(m_pub.decision_function(X_of(public_cols, 1))) / NT}).to_csv(
        f"{WORK}/submission_public_only.csv", index=False)
    print(f"submission_public_only.csv: {len(public_cols)} members, nested CV {s_pub:.6f}")

coef = pd.Series(final.coef_[0], index=cols)
top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(15)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.barh(range(len(top)), top.values, color=["#2a78d6" if v > 0 else "#eb6834" for v in top.values])
ax.set_yticks(range(len(top)), top.index); ax.invert_yaxis(); ax.axvline(0, color="#999", lw=0.8)
ax.set_xlabel("stack coefficient (standardised rank-logit inputs)")
ax.set_title("Largest stack weights", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# <a id="s9"></a>
# ## 9. What the public board can tell — and what it cannot
#
# The public board scores about 20% of the test rows (~60,000 rows, ~1,000 frauds). Draw that many rows from the OOF
# predictions many times and score two stacks on each draw: the spread is how much a single public score can say.

# %%
if nested_pub is not None:                               # computed in section 8
    rng, d = np.random.default_rng(0), []
    for _ in range(300):
        i = rng.choice(N, 60000, replace=False)
        d.append(roc_auc_score(y[i], nested_all[i]) - roc_auc_score(y[i], nested_pub[i]))
    d = np.array(d)
    true = roc_auc_score(y, nested_all) - roc_auc_score(y, nested_pub)
    print(f"all 700k rows: +{true * 1e4:.2f}e-4 | 60k-row draws: {d.mean() * 1e4:+.2f} ± {d.std() * 1e4:.2f} (x1e-4), "
          f"wrong sign in {np.mean(d < 0):.0%} of draws")
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.hist(d * 1e4, bins=40, color="#9ec5f4"); ax.axvline(true * 1e4, color="crimson", lw=1.5, label="true difference")
    ax.axvline(0, color="#555", lw=0.8); ax.legend(frameon=False)
    ax.set_xlabel("difference on a 60k-row 'public board' (x1e-4)")
    ax.set_title("A public board this size cannot rank stacks this close", loc="left", fontweight="bold")
    plt.tight_layout(); plt.show()

# %% [markdown]
# In our own experiment earlier in the competition, a real gain of +0.00017 (700k rows) showed up anywhere between
# −0.00044 and +0.00069 on 60k-row draws and **with the wrong sign 20% of the time**; one model's absolute AUC moved
# between 0.940 and 0.958 across draws. That is why this notebook selects everything by nested CV, and why the
# 0.9519-0.9521 public blends built only from other public *submission files* (no OOF, weights tuned on the public
# board) are not used here: there is no way to tell their gains from public-sample luck.

# %% [markdown]
# <a id="s10"></a>
# ## 10. Our path, and what did not work
#
# | step | CV AUC | public LB |
# |---|---|---|
# | LightGBM, 31 leaves, raw features | 0.94677 | |
# | LightGBM, depth 3, raw features | 0.94763 | 0.94814 |
# | stack of raw-feature GBDTs, RealMLP, splines | 0.94784 | 0.94825 |
# | digit keys + per-value TE, 4-leaf LightGBM (Mamarin's recipe) | 0.95028 | 0.95083 |
# | hill climb of digit-feature LightGBM / XGBoost / CatBoost | 0.95050 | 0.95112 |
# | GPU zoo on digit features (TabM, RealMLP, TabPFN v3, TabICL, GBDTs, GLM) | 0.95066 | 0.95086 |
# | **this stack** (112 members, nested) | **0.952116** | **0.95204** |
#
# **What did not help** (CV change against the model it was added to):
#
# | idea | result |
# |---|---|
# | appending the 20k original rows to each training fold | −0.0002 |
# | a "teacher" model trained on the original data, as a feature | −0.0001 |
# | matching a row's exact values back to original rows (single-value label lookup, rarity-weighted kNN) | AUC 0.50 alone; −0.0001 in LightGBM |
# | target-encoded *pairs* of columns | −0.0008 |
# | GPT-2 token keys / "value copied vs invented" flags / integer-digit keys | +0.0001 / +0.0001 / −0.0001 (noise) |
# | frozen GPT-2 sentence embeddings (PCA) next to the raw features | −0.0008 |
# | a 2M-parameter label-first transformer trained from scratch on a laptop (4 epochs) | 0.947 alone, +0.00005 in a blend: too small to learn what GPT-2 learns |
# | TabPFN v3 and TabICL on the digit features | 0.9494 / 0.9488 alone, ≤ 0 in the final stack |
# | hill climbing on a large pool | picks one or two members; the logistic stack uses them all |
#
# **What did help, in order of size:** per-value and digit target encodings (+0.0025); pooling published same-split
# members (+0.0010 over our best own stack); the GPT-2 target-first member (+0.0004 inside the pool); trees started
# from a GLM (megayak); our TabM as the most different of our own models.

# %% [markdown]
# <a id="s11"></a>
# ## 11. Limitations
#
# * **Most of this stack is other people's work.** Our own 22 models add ~+0.00001 nested CV on top of the public pool.
# * **Folds are verified row by row where a fold file is published** (goodpjw2008, lazyyeou, masayakawamata, Will).
#   For megayak and alex chilton the split was checked in their code; for Sadam Torres in the dataset's README. A
#   source on different folds would make the nested score slightly optimistic.
# * **Test predictions mix full-data refits and fold averages**, as each source publishes them. Ranks make them
#   comparable; refits have no held-out score of their own.
# * **GPT-2 carries the largest weight.** If its test predictions behave differently from its OOF ones, the stack
#   inherits that. Its rank correlation with the GLM-boost trees is about 0.96 on both OOF and test rows.
# * The public LB of this file is one draw of ~60k rows; the private board (the other 80%) decides.
#
# If this helped, please upvote it — and, above all, the sources in section 3, whose published predictions made it possible.
