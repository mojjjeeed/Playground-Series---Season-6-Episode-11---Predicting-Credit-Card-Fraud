# %% [markdown]
# # S6E11 Fraud | How Far Public Same-Split OOFs Go | Nested CV 0.95210
#
# **Playground Series S6E11 — Predicting Credit Card Fraud** · metric: ROC AUC · author: Mohammed Majeed
#
# This is a **write-up and an evaluation**, not a submission notebook. It pools **90 published out-of-fold (OOF)
# predictions from eight community sources** — every one trained on the *same* five folds — and measures, with
# **nested cross-validation**, how much each source adds to a single L2-regularised logistic stack. It reads only OOF
# predictions, never test predictions, and writes no files.
#
# | stack of published members | members | nested CV AUC |
# |---|---|---|
# | public OOF bank (goodpjw2008, 20 core members) | 20 | 0.951560 |
# | + GPT-2 target-first classifier (masayakawamata) | 21 | 0.951935 |
# | + megayak · lazyyeou · masayakawamata singles | 36 | 0.952027 |
# | + alex chilton · Will · Sadam Torres (incl. TabPFN-3.5) | **90** | **0.952103** |
#
# A stack of exactly these 90 members scored **0.95210** on the public leaderboard; adding our own 22 unpublished
# models moved the nested CV by only +0.00001. The headline result: **the community's published predictions,
# pooled on one split, already reach the top of the board — and one language-model member is worth more than
# fifty tree members.**
#
# **Contents**
# 1. [What the data is](#s1) · 2. [How the evaluation works](#s2) · 3. [Credits and inputs](#s3) ·
# 4. [Setup](#s4) · 5. [Load and verify every source](#s5) · 6. [The members](#s6) · 7. [Nested CV ladder](#s7) ·
# 8. [The full stack, fold by fold](#s8) · 9. [What the public board can tell](#s9) · 10. [Our path, and what did not
# work](#s10) · 11. [Limitations](#s11) · 12. [Evaluate your own models](#s12)
#
# **How to run.** Add the competition data and the inputs listed in section 3; a source that is not attached is
# skipped with a message. CPU only, a few minutes.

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
#   classifier (Chris Deotte's S6E10 recipe, run here by masayakawamata) scores 0.9500 from text alone and is the
#   single largest step in the ladder below.

# %% [markdown]
# <a id="s2"></a>
# ## 2. How the evaluation works
#
# 1. **Same split everywhere.** Every member's OOF value for a row must come from a model that never saw that row,
#    *under the stacker's folds*. All members here use
#    `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train.csv` in file order. Sources that publish a
#    fold file are checked **row by row** (a mismatching source is skipped); the others build exactly that split in
#    their published code.
# 2. **Ranks, then logits.** AUC only depends on order, so each member is converted to ranks in (0, 1], then to
#    log-odds — one scale for probabilities, margins and log-likelihood ratios alike.
# 3. **L2 logistic stacker solved to convergence** (`C = 0.01`, `newton-cholesky`, as recommended in the OOF bank's
#    README). The members are nearly collinear; strong shrinkage keeps the stack stable, and a converged solver gives
#    the same answer on any machine.
# 4. **Nested CV.** For each fold *k*, the stacker is fitted on the other four folds' OOF rows and scores fold *k*;
#    the pooled AUC of those scores is the number reported. The stack's own fitting therefore cannot flatter it.
# 5. **Evaluation only.** Nothing here was tuned on the public board, and this notebook produces no test predictions.

# %% [markdown]
# <a id="s3"></a>
# ## 3. Credits — and the inputs to attach
#
# Every number below is built from other people's published work. Thank you all; please upvote the sources.
#
# | source | what it contributes | attach as input |
# |---|---|---|
# | **goodpjw2008** — [S6E11 OOF Bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) (CC0) and the [notebook series](https://www.kaggle.com/code/goodpjw2008/s6e11-part-7-gpt-2-mlp-stack-lb-0-95222) | 20 core members incl. GLM-boost bags, EBMs, GLMs; the converged-stacker recipe and the public-noise analysis idea | dataset `goodpjw2008/s6e11-oof-bank` |
# | **masayakawamata** — [GPT-2 target-first classifier](https://www.kaggle.com/code/masayakawamata/s6e11-gpt-2-target-first-classifier-cv-0-9500), [LogReg + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-logreg-te-features-cv-0-9502), [XGB + TE](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504) | GPT-2 and two singles | the three notebooks' outputs |
# | **Chris Deotte** — [S6E10 1st place](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683) | the target-first GPT-2 recipe | — |
# | **megayak** — [Per-Value + Digit TE, Shallow-Tree Stack](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) | 7 members incl. the original GLM-boost | that notebook's output |
# | **lazyyeou** — [Digit-Trie TE, Joint GLM & Nested Stack](https://www.kaggle.com/code/lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack) | 6 seed bags and the joint GLM | that notebook's output |
# | **alex chilton** — [S6E11 OOF + test predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions) | 38 members | dataset `alexchilton/s6e11-oof-predictions` |
# | **Will (wguesdon)** — [S6E11 Tree Ensemble Predictions](https://www.kaggle.com/datasets/wguesdon/s6e11-tree-ensemble-predictions) | 7 tree members (their own stack output is left out) | dataset `wguesdon/s6e11-tree-ensemble-predictions` |
# | **Sadam Torres** — [TabPFN-3.5 + GBDT OOF/test pairs](https://www.kaggle.com/datasets/sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs) | TabPFN-3.5 (50k/100k contexts) and tuned GBDTs | dataset `sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs` |
# | **Georgy Mamarin** — [Shallow Digit Models](https://www.kaggle.com/code/georgymamarin/s6e11-fraud-lb-0-95095-shallow-digit-models) | the digit-key + per-value TE idea | — |
# | **Udit Jain** — [Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026) | the original data, for the generator analysis | — |

# %% [markdown]
# <a id="s4"></a>
# ## 4. Setup
#
# Kaggle mounts inputs at different depths depending on the input type, so every source is found by a file that only
# it has.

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
T0 = time.time()
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def dirs_with(filename):
    """Every directory under INPUT that contains `filename` (symlinked inputs included)."""
    return sorted({os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/{filename}", recursive=True)})


DATA = [d for d in dirs_with("train.csv") if "playground-series-s6e11" in d][0]
train = pd.read_csv(f"{DATA}/train.csv", usecols=["id", "is_fraud"])
y = train.is_fraud.astype(int).values
N = len(y)
fold_ids = np.zeros(N, dtype=int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
    fold_ids[va] = k
print(f"train {N:,} rows ({y.mean():.3%} fraud) | folds {np.bincount(fold_ids)}")

# %% [markdown]
# <a id="s5"></a>
# ## 5. Load and verify every source
#
# Only out-of-fold predictions are read. `add()` checks shape and finiteness and stores each member as ranks;
# `same_folds()` compares a published fold file with our split row by row, and a source that fails is skipped.

# %%
members = {}


def add(name, oof, source):
    oof = np.asarray(oof, float).ravel()
    if len(oof) != N or not np.isfinite(oof).all() or np.std(oof) == 0:
        print(f"  skipped {name}: wrong shape / non-finite / constant"); return
    if name not in members:                               # the same member attached twice (dataset and notebook)
        members[name] = ((rankdata(oof) / N).astype(np.float32), source)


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
    print(f"{source:28s} +{len(members) - before} members")


def src_bank():
    for d in [d for d in dirs_with("manifest.csv") if os.path.exists(f"{d}/oof_gb_bag10.npy")][:1]:
        if not same_folds(pd.read_csv(f"{d}/folds.csv").fold.values, "goodpjw2008 bank"): return
        man = pd.read_csv(f"{d}/manifest.csv")
        for n in man.name[man.core]:
            add(f"bank:{n}", np.load(f"{d}/oof_{n}.npy"), "goodpjw2008")


def src_masa():
    # masayakawamata's format: oof.npy, fold_ids.npy, manifest.json (GPT-2 and the two singles)
    for d in dirs_with("fold_ids.npy"):
        if not all(os.path.exists(f"{d}/{f}") for f in ("oof.npy", "manifest.json")): continue
        name = json.load(open(f"{d}/manifest.json")).get("name") or os.path.basename(d)
        if not same_folds(np.load(f"{d}/fold_ids.npy"), f"masayakawamata {name}"): continue
        add("gpt2_target_first" if "gpt2" in name.lower() else f"masa:{name}", np.load(f"{d}/oof.npy"), "masayakawamata")


def src_megayak():
    # split checked in megayak's code: StratifiedKFold(5, shuffle=True, random_state=42) on the train file order
    for d in dirs_with("oof_glm_boost.npy")[:1]:
        for n in ["glm_boost", "glm_boost_xgb", "glm_boost_raw", "glm_gen", "lgb_te20", "xgb_te20", "lgb_raw"]:
            add(f"megayak:{n}", np.load(f"{d}/oof_{n}.npy"), "megayak")


def src_lazyyeou():
    for d in dirs_with("glm_joint_96key_oof.npy")[:1]:
        root = os.path.dirname(d) if os.path.basename(d) == "preds" else d
        if not same_folds(pd.read_csv(f"{root}/folds.csv").fold.values, "lazyyeou"): return
        for n in ["glm_joint_96key", "lgb_l4_bag", "lgb_s100_bag", "xgb_d2_bag", "xgb_l4_bag", "lgb_rawview"]:
            add(f"lazyyeou:{n}", np.load(f"{d}/{n}_oof.npy"), "lazyyeou")


def src_alex():
    # split checked in alex chilton's code: StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)
    hexname = re.compile(r"^oof_[0-9a-f]{16}\.npy$")
    found = [d for d in dirs_with("oof_manifest.json") if glob.glob(f"{d}/oof_*.npy")] or sorted(
        {os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/oof_*.npy", recursive=True) if hexname.match(os.path.basename(p))})
    for d in found[:1]:
        man = json.load(open(f"{d}/oof_manifest.json")) if os.path.exists(f"{d}/oof_manifest.json") else {}
        keys = list(man) or [os.path.basename(f)[4:-4] for f in glob.glob(f"{d}/oof_*.npy") if hexname.match(os.path.basename(f))]
        for h in sorted(keys):
            if os.path.exists(f"{d}/oof_{h}.npy"):
                label = re.sub(r"[^A-Za-z0-9]+", "_", man.get(h, {}).get("name", h)).strip("_")
                add(f"alex:{label}_{h[:6]}", np.load(f"{d}/oof_{h}.npy"), "alex chilton")


def src_wguesdon():
    for d in dirs_with("encoded_lightgbm.npz")[:1]:
        if not same_folds(pd.read_csv(f"{d}/folds.csv").fold.values, "wguesdon"): return
        for f in sorted(glob.glob(f"{d}/*.npz")):
            n = os.path.basename(f)[:-4]
            if n == "oof_stack_reference":            # their stack's own output: never stack a stack
                continue
            z = np.load(f)
            if np.array_equal(z["train_id"], train.id.values):
                add(f"wguesdon:{n}", z["oof"] if "oof" in z else z["seed_oof"].mean(1), "Will (wguesdon)")


def src_sadam():
    # the dataset's README states StratifiedKFold(n_splits=5, shuffle=True, random_state=42); row order is checked
    for d in dirs_with("pair_oof_tabpfn_100k.csv")[:1]:
        for f in sorted(glob.glob(f"{d}/pair_oof_*.csv")):
            o = pd.read_csv(f)
            if np.array_equal(o.id.values, train.id.values):
                add(f"sadam:{os.path.basename(f)[9:-4]}", o.is_fraud.values, "Sadam Torres")


for source, fn in [("goodpjw2008 OOF bank", src_bank), ("masayakawamata (GPT-2 +2)", src_masa), ("megayak", src_megayak),
                   ("lazyyeou", src_lazyyeou), ("alex chilton", src_alex), ("Will (wguesdon)", src_wguesdon),
                   ("Sadam Torres", src_sadam)]:
    load(source, fn)
print(f"\n{len(members)} members loaded ({time.time() - T0:.0f}s)")

# %% [markdown]
# <a id="s6"></a>
# ## 6. The members
#
# Single-model OOF AUC by source. The strongest singles are the GLM-boost trees (0.9514-0.9515); the GPT-2 member sits
# at 0.9500 — below dozens of tree members on its own, yet it adds more to the stack than any of them (section 7),
# because its errors are the most different.

# %%
board = pd.DataFrame({"source": {n: s for n, (_, s) in members.items()},
                      "oof_auc": {n: roc_auc_score(y, o) for n, (o, _) in members.items()}}).sort_values("oof_auc", ascending=False)
summary = board.groupby("source").oof_auc.agg(members="size", best="max", median="median").sort_values("best", ascending=False)
display(summary.round(5))

fig, ax = plt.subplots(figsize=(8.5, 4.0))
order = list(summary.index)
for i, s in enumerate(order):
    v = board.oof_auc[board.source == s].values
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=18, alpha=0.75)
if "gpt2_target_first" in board.index:
    ax.axvline(board.oof_auc["gpt2_target_first"], color="crimson", ls="--", lw=1, label="GPT-2 target-first")
    ax.legend(loc="lower left", frameon=False)
ax.set_yticks(range(len(order)), order); ax.set_xlabel("single-model OOF AUC")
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


def nested_auc(cols):
    X, pred = lg(np.column_stack([members[n][0] for n in cols]).astype(np.float64)), np.zeros(N)
    for k in range(5):
        a, b = fold_ids != k, fold_ids == k
        pred[b] = rankdata(stacker().fit(X[a], y[a]).decision_function(X[b])) / b.sum()
    return roc_auc_score(y, pred), pred


by_src = lambda *srcs: [n for n in board.index if members[n][1] in srcs]
steps = [("OOF bank (goodpjw2008)", ["goodpjw2008"]),
         ("+ GPT-2 target-first", None),
         ("+ megayak, lazyyeou, masa singles", ["megayak", "lazyyeou", "masayakawamata"]),
         ("+ alex chilton, Will, Sadam Torres", ["alex chilton", "Will (wguesdon)", "Sadam Torres"])]
cols, ladder, ladder_cols = [], [], []
for label, srcs in steps:
    new = ["gpt2_target_first"] if srcs is None else [n for n in by_src(*srcs) if n != "gpt2_target_first"]
    new = [n for n in new if n in members and n not in cols]
    if not new:
        continue
    cols += new
    s, _ = nested_auc(cols)
    ladder.append((label, len(cols), s)); ladder_cols.append(list(cols))
    print(f"{label:38s} members {len(cols):3d}  nested CV {s:.6f}", flush=True)

fig, ax = plt.subplots(figsize=(8.5, 3.2))
labels, vals = [l for l, _, _ in ladder], [v for _, _, v in ladder]
ax.barh(range(len(vals)), vals, color="#2a78d6"); ax.set_yticks(range(len(vals)), labels); ax.invert_yaxis()
ax.set_xlim(min(vals) - 0.0003, max(vals) + 0.00015); ax.set_xlabel("nested CV AUC")
for i, v in enumerate(vals):
    ax.text(v + 0.00001, i, f"{v:.5f}", va="center", fontsize=9)
ax.set_title("What each source adds (nested CV)", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the ladder.** The public bank alone is already 0.95156. **GPT-2 is the biggest single step (+0.00038)**:
# it reads rows as text the way they were written, so its errors differ from every encoding-based model. megayak's,
# lazyyeou's and masayakawamata's members add +0.00009, and the 54 members of alex chilton, Will and Sadam Torres
# another +0.00008. One member that sees the data differently is worth more than dozens that see it the same way.

# %% [markdown]
# <a id="s8"></a>
# ## 8. The full stack, fold by fold
#
# A gain is only believable if it shows up on most folds, not just in the pooled number. Per-fold AUC of the best
# single member and of the full nested stack:

# %%
best_single = board.index[0]
s_all, nested_all = nested_auc(cols)
rows = []
for k in range(5):
    b = fold_ids == k
    rows.append({"fold": k, f"best single ({best_single})": roc_auc_score(y[b], members[best_single][0][b]),
                 "full nested stack": roc_auc_score(y[b], nested_all[b])})
per_fold = pd.DataFrame(rows).set_index("fold")
per_fold["gain"] = per_fold.iloc[:, 1] - per_fold.iloc[:, 0]
display(per_fold.round(5))
print(f"pooled: best single {roc_auc_score(y, members[best_single][0]):.6f} -> nested stack {s_all:.6f} "
      f"(+{(s_all - roc_auc_score(y, members[best_single][0])) * 1e4:.1f}e-4, positive on "
      f"{int((per_fold.gain > 0).sum())}/5 folds)")

# %% [markdown]
# <a id="s9"></a>
# ## 9. What the public board can tell — and what it cannot
#
# The public board scores about 20% of the test rows (~60,000 rows, ~1,000 frauds). Draw that many rows from the
# nested OOF predictions many times and compare two stacks on each draw: the spread is how much one public score can
# say. Two comparisons: the full stack against the same stack **without GPT-2** (a large gain), and against the stack
# **before the last group of sources** (a small one).

# %%
def public_draws(pred_a, pred_b, draws=300, rows=60000, seed=0):
    rng, d = np.random.default_rng(seed), []
    for _ in range(draws):
        i = rng.choice(N, rows, replace=False)
        d.append(roc_auc_score(y[i], pred_a[i]) - roc_auc_score(y[i], pred_b[i]))
    return np.array(d)

comparisons = []
if "gpt2_target_first" in cols:
    comparisons.append(("without GPT-2", nested_auc([c for c in cols if c != "gpt2_target_first"])[1]))
if len(ladder_cols) >= 2:
    comparisons.append(("before the last sources", nested_auc(ladder_cols[-2])[1]))
fig, axes = plt.subplots(1, len(comparisons), figsize=(8.5, 3.0), squeeze=False)
for ax, (label, pred_b) in zip(axes[0], comparisons):
    d = public_draws(nested_all, pred_b)
    true = roc_auc_score(y, nested_all) - roc_auc_score(y, pred_b)
    print(f"full vs {label:24s}: all 700k rows {true * 1e4:+.2f}e-4 | 60k-row draws {d.mean() * 1e4:+.2f} ± "
          f"{d.std() * 1e4:.2f} (x1e-4) | wrong sign in {np.mean(d < 0):.0%} of draws")
    ax.hist(d * 1e4, bins=40, color="#9ec5f4"); ax.axvline(true * 1e4, color="crimson", lw=1.5)
    ax.axvline(0, color="#555", lw=0.8); ax.set_title(f"full vs {label}", fontsize=10)
    ax.set_xlabel("difference on a 60k-row draw (x1e-4)")
plt.tight_layout(); plt.show()

# %% [markdown]
# Recorded run: even GPT-2's +0.00041 — the largest gain in the whole stack — comes out **negative on 14% of
# public-sized draws** (+0.00039 ± 0.00034); the last group's +0.00008 has the wrong sign on 29% of them
# (+0.00008 ± 0.00016). In our own earlier runs, a real +0.00017 improvement showed up between −0.00044 and +0.00069 on
# 60k-row draws, and one model's absolute AUC moved between 0.940 and 0.958 from draw to draw. That is why everything
# here is judged by nested CV, and why the 0.9519-0.9521 public blends built only from other public *submission
# files* (no OOF, weights tuned on the public board) cannot be evaluated this way: there is no way to tell their gains
# from luck.

# %% [markdown]
# <a id="s10"></a>
# ## 10. Our path, and what did not work
#
# How we got here with our own models before pooling, then with the public members (CV / public LB):
#
# | step | CV AUC | public LB |
# |---|---|---|
# | LightGBM, 31 leaves, raw features | 0.94677 | |
# | LightGBM, depth 3, raw features | 0.94763 | 0.94814 |
# | stack of raw-feature GBDTs, RealMLP, splines | 0.94784 | 0.94825 |
# | digit keys + per-value TE, 4-leaf LightGBM (Mamarin's recipe) | 0.95028 | 0.95083 |
# | hill climb of digit-feature LightGBM / XGBoost / CatBoost | 0.95050 | 0.95112 |
# | GPU zoo on digit features (TabM, RealMLP, TabPFN v3, TabICL, GBDTs, GLM) | 0.95066 | 0.95086 |
# | the 90 published members of this notebook, stacked | 0.952103 | 0.95210 |
# | + our own 22 models (not published) | 0.952116 | 0.95204 |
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
# | TabPFN v3 and TabICL on the digit features | 0.9494 / 0.9488 alone, ≤ 0 in the full stack |
# | hill climbing on a large pool | picks one or two members; the logistic stack uses them all |
#
# **What did help, in order of size:** per-value and digit target encodings (+0.0025); pooling published same-split
# members (+0.0010 over our best own stack); the GPT-2 target-first member (+0.0004 inside the pool); trees started
# from a GLM (megayak).

# %% [markdown]
# <a id="s11"></a>
# ## 11. Limitations
#
# * **The members are the community's work.** This notebook only verifies, pools and measures them.
# * **Folds are verified row by row where a fold file is published** (goodpjw2008, lazyyeou, masayakawamata, Will).
#   For megayak and alex chilton the split was checked in their code; for Sadam Torres in the dataset's README. A
#   source on different folds would make the nested score slightly optimistic.
# * **Nested CV measures the OOF rows only.** How a stack transfers to the test rows also depends on each source's
#   test predictions (full-data refits for some, fold averages for others), which this notebook does not read.
# * The public LB is one draw of ~60k rows; the private board (the other 80%) decides.

# %% [markdown]
# <a id="s12"></a>
# ## 12. Evaluate your own models
#
# Train on `StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)` over `train.csv` in file
# order, save one OOF value per training row, and add it before section 7:
#
# ```python
# add("mine:my_model", np.load("my_oof.npy"), "mine")
# steps.append(("+ my models", ["mine"]))
# ```
#
# A member is worth keeping when the nested CV rises on most folds — not when one public score does.
#
# If this helped, please upvote it — and, above all, the sources in section 3, whose published predictions made it possible.
