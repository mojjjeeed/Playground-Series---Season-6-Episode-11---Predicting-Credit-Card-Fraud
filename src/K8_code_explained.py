# =====================================================================================================================
# K8 notebook — CODE ONLY, explained line by line.
# Same code as src/K8_GPT2_Share_Control.py (the private Kaggle notebook), with a comment on (almost) every line.
# Words used in the comments:
#   "member"     = one already-trained model that someone published (we do NOT train models here, we only load
#                  their predictions).
#   "OOF"        = out-of-fold predictions: one prediction for every TRAIN row, made by a model that did not see
#                  that row while training. We can score these, because we know the true labels of train rows.
#   "test preds" = the same model's predictions for the TEST rows (the rows we must submit).
#   "rank"       = position of a value after sorting (smallest = 1). AUC only cares about order, so we work with ranks.
# =====================================================================================================================


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 1 — imports, paths, the training labels, and the 5 folds
# ---------------------------------------------------------------------------------------------------------------------
import glob, hashlib, json, os, re, time, warnings    # glob = find files by pattern, hashlib = file fingerprints (SHA-256),
                                                       # json = read .json files, os = paths, re = text patterns,
                                                       # time = timing, warnings = to silence warnings
warnings.filterwarnings("ignore")                      # hide all warning messages so the output stays clean
import numpy as np                                     # numpy: fast arrays and math
import pandas as pd                                    # pandas: tables (read/write CSV files)
import matplotlib.pyplot as plt                        # matplotlib: charts
from scipy.stats import rankdata, spearmanr            # rankdata: turn values into ranks; spearmanr: rank correlation
from sklearn.linear_model import LogisticRegression    # the model that combines all members ("the stacker")
from sklearn.metrics import roc_auc_score              # the competition metric (AUC)
from sklearn.model_selection import StratifiedKFold    # splits the train rows into 5 folds

INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")    # folder where Kaggle puts all attached inputs
                                                           # (an environment variable can override it, so the same
                                                           # code also runs on my laptop)
WORK = os.environ.get("KAGGLE_WORK", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
                                                           # folder where we write our output files: Kaggle's
                                                           # /kaggle/working if it exists, else the current folder
T0 = time.time()                                           # remember the start time, to print how long things take
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
                                                           # chart style: sharper images, no top/right border lines


def dirs_with(filename):                                   # helper: find every folder (under INPUT) that has this file
    """Every directory under INPUT that contains `filename` (symlinked inputs included)."""
    return sorted({os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/{filename}", recursive=True)})
    # glob(... "**" ..., recursive=True) searches all sub-folders for the file name,
    # os.path.dirname keeps only the folder part, the {...} set removes duplicates, sorted() gives a stable order


DATA = [d for d in dirs_with("train.csv") if "playground-series-s6e11" in d][0]
                                                           # the folder of the competition data: the folder that has
                                                           # train.csv AND has the competition name in its path
train = pd.read_csv(f"{DATA}/train.csv", usecols=["id", "is_fraud"])   # read only 2 columns of train: id and the label
test_ids = pd.read_csv(f"{DATA}/test.csv", usecols=["id"]).id.values   # read only the id column of test, as an array
y = train.is_fraud.astype(int).values                      # the labels as an array of 0/1 (1 = fraud)
N, NT = len(y), len(test_ids)                              # N = number of train rows (699,960), NT = test rows (299,984)
fold_ids = np.zeros(N, dtype=int)                          # an empty array: will hold the fold number (0-4) of each row
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), y)):
    # StratifiedKFold(5, shuffle=True, random_state=42) = the exact same 5-fold split every member used.
    # .split() gives, for each fold k, the row numbers of its training part (_ = ignored) and its validation part (va)
    fold_ids[va] = k                                       # mark the validation rows of fold k with the number k
print(f"train {N:,} rows ({y.mean():.3%} fraud) | test {NT:,} rows | folds {np.bincount(fold_ids)}")
                                                           # print sizes, the fraud rate, and how many rows per fold


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 2 — load every member (OOF + test predictions) from every source
# ---------------------------------------------------------------------------------------------------------------------
members, report = {}, []          # members: dict name -> (OOF ranks, test ranks, source name)
                                  # report: list of (source, how many members it added)


def add(name, oof, test, source):                          # helper: check one member and store it
    oof, test = np.asarray(oof, float).ravel(), np.asarray(test, float).ravel()
                                                           # make both 1-D arrays of floats (some files are 2-D)
    if len(oof) != N or len(test) != NT or not (np.isfinite(oof).all() and np.isfinite(test).all()) or np.std(oof) == 0:
        # reject the member if: wrong number of rows, any NaN/inf value, or all values identical (useless)
        print(f"  skipped {name}: wrong shape / non-finite / constant"); return
    if name in members:                                    # same member loaded twice (attached two ways) -> keep the first
        return
    members[name] = ((rankdata(oof) / N).astype(np.float32), (rankdata(test) / NT).astype(np.float32), source)
    # store ranks divided by the row count, so every member becomes numbers between 0 and 1 (same scale for all);
    # float32 halves the memory use


def same_folds(fold_array, source):                        # helper: does a source use exactly OUR 5 folds?
    ok = np.array_equal(np.asarray(fold_array).astype(int), fold_ids)   # compare its fold list with ours, row by row
    if not ok:
        print(f"  !! {source}: published folds differ from ours -> source skipped")   # warn if not identical
    return ok                                              # True = safe to use, False = skip this source


def load(source, fn):                                      # helper: run one loader function safely
    before = len(members)                                  # how many members we had before
    try:
        fn()                                               # run the loader (one of the src_... functions below)
    except Exception as e:                                 # if anything fails (file missing, wrong format...)
        print(f"  !! {source}: {type(e).__name__}: {str(e)[:120]}")   # print the error and continue with other sources
    report.append((source, len(members) - before))         # remember how many members this source added
    print(f"{source:30s} +{len(members) - before} members")


# ---- one loader per source. Each one: find the source's folder, (check folds), call add() for every member ----

def src_bank():                                            # goodpjw2008's OOF bank (dataset)
    for d in [d for d in dirs_with("manifest.csv") if os.path.exists(f"{d}/oof_gb_bag10.npy")][:1]:
        # the bank's folder = a folder with manifest.csv that also has oof_gb_bag10.npy; [:1] = take only the first
        if not same_folds(pd.read_csv(f"{d}/folds.csv").fold.values, "goodpjw2008 bank"): return
                                                           # the bank publishes folds.csv -> check it, stop if different
        man = pd.read_csv(f"{d}/manifest.csv")             # the bank's list of models
        for n in man.name[man.core]:                       # only the 20 "core" models (no near-duplicates)
            add(f"bank:{n}", np.load(f"{d}/oof_{n}.npy"), np.load(f"{d}/test_{n}.npy"), "goodpjw2008")
            # load oof_<name>.npy and test_<name>.npy and store them as member "bank:<name>"


def src_masa():                                            # masayakawamata's notebooks (GPT-2 + 2 single models)
    # masayakawamata's format: oof.npy, test.npy, fold_ids.npy, manifest.json (GPT-2 and the two singles)
    for d in dirs_with("fold_ids.npy"):                    # every folder that has fold_ids.npy (one per notebook)
        if not all(os.path.exists(f"{d}/{f}") for f in ("oof.npy", "test.npy", "manifest.json")): continue
                                                           # skip folders that don't have all 3 other files
        name = json.load(open(f"{d}/manifest.json")).get("name") or os.path.basename(d)
                                                           # model name from manifest.json (or the folder name)
        if not same_folds(np.load(f"{d}/fold_ids.npy"), f"masayakawamata {name}"): continue   # check the folds
        tag = "gpt2_target_first" if "gpt2" in name.lower() else f"masa:{name}"
                                                           # give the GPT-2 model a fixed name, we need it later
        add(tag, np.load(f"{d}/oof.npy"), np.load(f"{d}/test.npy"), "masayakawamata")


def src_megayak():                                         # megayak's notebook output
    for d in [d for d in dirs_with("oof_glm_boost.npy") if os.path.exists(f"{d}/test_glm_boost.npy")][:1]:
        # their folder = the one with oof_glm_boost.npy and test_glm_boost.npy (no fold file published;
        # their code uses the same split)
        for n in ["glm_boost", "glm_boost_xgb", "glm_boost_raw", "glm_gen", "lgb_te20", "xgb_te20", "lgb_raw"]:
            add(f"megayak:{n}", np.load(f"{d}/oof_{n}.npy"), np.load(f"{d}/test_{n}.npy"), "megayak")   # 7 members


def src_lazyyeou():                                        # lazyyeou's notebook output
    for d in dirs_with("glm_joint_96key_oof.npy")[:1]:     # their predictions folder
        root = os.path.dirname(d) if os.path.basename(d) == "preds" else d
                                                           # files sit in a "preds" sub-folder; folds.csv is one level up
        if not same_folds(pd.read_csv(f"{root}/folds.csv").fold.values, "lazyyeou"): return   # check the folds
        for n in ["glm_joint_96key", "lgb_l4_bag", "lgb_s100_bag", "xgb_d2_bag", "xgb_l4_bag", "lgb_rawview"]:
            add(f"lazyyeou:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_full.npy"), "lazyyeou")
            # "_full" = their test predictions from a model refit on all train rows


def src_nilanjan():                                        # Nilanjan_Saha123's notebook output
    # member split in their code: SEED = 42, N_FOLDS = 5 (their seed-7 split is only for their own meta-stack)
    for d in dirs_with("glm_unified_96key_oof.npy")[:1]:
        for n in ["glm_unified_96key", "lgb_unified_96key_bag", "lgb_unified_l7", "lgb_unified_s100_bag", "xgb_unified_96key_bag"]:
            add(f"nilanjan:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_full.npy"), "Nilanjan_Saha123")   # 5 members


def src_dhananjay():                                       # Dhananjay Kothawale's notebook output
    # get_folds() in their shared helper is StratifiedKFold(5, shuffle=True, random_state=42)
    for d in dirs_with("14_glm_boost_oof.npy")[:1]:
        for n in ["14_glm", "14_glm_boost"]:
            add(f"dhananjay:{n}", np.load(f"{d}/{n}_oof.npy"), np.load(f"{d}/{n}_test.npy"), "Dhananjay Kothawale")   # 2 members


def src_denpugovkin():                                     # Den Pugovkin's notebook output (parquet tables)
    # publishes a fold column; checked as a relabelling of our folds (each of our folds maps to one of theirs)
    for d in dirs_with("test_preds.parquet")[:1]:
        o, t = pd.read_parquet(f"{d}/oof.parquet"), pd.read_parquet(f"{d}/test_preds.parquet")   # OOF table, test table
        f = o.fold.to_numpy().astype(int)                  # their fold number for every train row
        if not all(len(set(f[fold_ids == k])) == 1 for k in range(5)) or len(set(f)) != 5:
            # their folds may be numbered differently (their 3 = our 0...), so we check that every one of our folds
            # contains exactly ONE of their fold numbers, and that there are 5 folds in total
            print("  !! Den Pugovkin: folds differ -> skipped"); return
        if not (np.array_equal(o.id.values, train.id.values) and np.array_equal(t.id.values, test_ids)): return
                                                           # the rows must be in the same order as train.csv / test.csv
        for c in ["prediction_tree", "prediction_glm"]:    # 2 prediction columns -> 2 members
            add(f"denpugovkin:{c[11:]}", o[c].values, t[c].values, "Den Pugovkin")   # c[11:] cuts "prediction_"


def src_alex():                                            # alex chilton's dataset (38 models, files named by a hex code)
    hexname = re.compile(r"^oof_[0-9a-f]{16}\.npy$")       # pattern for file names like oof_00107284da228571.npy
    found = [d for d in dirs_with("oof_manifest.json") if glob.glob(f"{d}/oof_*.npy")] or sorted(
        {os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/oof_*.npy", recursive=True) if hexname.match(os.path.basename(p))})
    # their folder = the one with oof_manifest.json and oof_*.npy files; if there is no manifest,
    # fall back to any folder holding files that match the hex-name pattern
    for d in found[:1]:
        man = json.load(open(f"{d}/oof_manifest.json")) if os.path.exists(f"{d}/oof_manifest.json") else {}
                                                           # the manifest maps hex code -> readable model name
        keys = list(man) or [os.path.basename(f)[4:-4] for f in glob.glob(f"{d}/oof_*.npy") if hexname.match(os.path.basename(f))]
                                                           # the list of hex codes (from the manifest, or from file names;
                                                           # [4:-4] cuts "oof_" and ".npy")
        for h in sorted(keys):
            if os.path.exists(f"{d}/oof_{h}.npy") and os.path.exists(f"{d}/test_{h}.npy"):   # need both files
                label = re.sub(r"[^A-Za-z0-9]+", "_", man.get(h, {}).get("name", h)).strip("_")
                                                           # readable name, with odd characters replaced by "_"
                add(f"alex:{label}_{h[:6]}", np.load(f"{d}/oof_{h}.npy"), np.load(f"{d}/test_{h}.npy"), "alex chilton")


def src_wguesdon():                                        # Will's dataset (.npz files = several arrays in one file)
    for d in dirs_with("encoded_lightgbm.npz")[:1]:
        if not same_folds(pd.read_csv(f"{d}/folds.csv").fold.values, "wguesdon"): return   # check the folds
        for f in sorted(glob.glob(f"{d}/*.npz")):           # every .npz file = one model
            n = os.path.basename(f)[:-4]                   # model name = file name without ".npz"
            if n == "oof_stack_reference":            # their stack's own output: never stack a stack
                continue
            z = np.load(f)                                 # open the .npz (works like a dict of arrays)
            if not np.array_equal(z["train_id"], train.id.values): continue   # rows must be in train.csv order
            oof = z["oof"] if "oof" in z else z["seed_oof"].mean(1)
                                                           # OOF array; one file stores one OOF column per seed ->
                                                           # average the seeds (.mean(1) = average across columns)
            add(f"wguesdon:{n}", oof, z["fold_test"].mean(0), "Will (wguesdon)")
                                                           # test preds = average of the 5 fold models (.mean(0))


def src_sadam():                                           # Sadam Torres's dataset (CSV pairs)
    for d in dirs_with("pair_oof_tabpfn_100k.csv")[:1]:
        for f in sorted(glob.glob(f"{d}/pair_oof_*.csv")):  # every pair_oof_<name>.csv = one model
            n = os.path.basename(f)[9:-4]                  # model name ([9:-4] cuts "pair_oof_" and ".csv")
            o, t = pd.read_csv(f), pd.read_csv(f"{d}/pair_test_{n}.csv")   # the OOF file and the matching test file
            if np.array_equal(o.id.values, train.id.values) and np.array_equal(t.id.values, test_ids):   # row order check
                add(f"sadam:{n}", o.is_fraud.values, t.is_fraud.values, "Sadam Torres")


for source, fn in [("goodpjw2008 OOF bank", src_bank), ("masayakawamata (GPT-2 +2)", src_masa), ("megayak", src_megayak),
                   ("lazyyeou", src_lazyyeou), ("Nilanjan_Saha123", src_nilanjan), ("Dhananjay Kothawale", src_dhananjay),
                   ("Den Pugovkin", src_denpugovkin), ("alex chilton", src_alex), ("Will (wguesdon)", src_wguesdon),
                   ("Sadam Torres", src_sadam)]:
    load(source, fn)                                       # run every loader, one after another
print(f"\n{len(members)} members loaded ({time.time() - T0:.0f}s)")   # total members (103 on 5 Nov) and seconds taken


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 3 — replace the test predictions of 3 bank members by better-averaged versions
# ---------------------------------------------------------------------------------------------------------------------
TESTBAG = {"bank:gb_bag10": "gb_testbag_full.npy", "bank:gbn_bag5_w512": "gbn_w512_testbag_full.npy",
           "bank:gbn_bag5_w128": "gbn_w128_testbag_full.npy"}
                                                           # member name -> file with its averaged test predictions
                                                           # (from goodpjw2008's "series artifacts" dataset)
for name, fn in TESTBAG.items():                           # for each of the 3 members
    hits = dirs_with(fn)                                   # find the file
    if not hits or name not in members:                    # file not attached, or member not loaded -> do nothing
        print(f"{name}: test bag not attached, bank column kept"); continue
    t = np.asarray(np.load(f"{hits[0]}/{fn}"), float).ravel()   # load the new test predictions as a 1-D float array
    if len(t) != NT or not np.isfinite(t).all():           # wrong length or NaN -> do nothing
        print(f"{name}: test bag has the wrong shape, kept"); continue
    r = spearmanr(members[name][1], t).correlation         # how similar are old and new test preds? (rank correlation)
    if r > 0.995:                                          # only swap if they are almost the same model (safety check)
        o, _, s = members[name]                            # keep the member's OOF (o) and source (s)
        members[name] = (o, (rankdata(t) / NT).astype(np.float32), s)   # put the new test ranks in place of the old
    print(f"{name:22s} <- {fn:28s} rank corr {r:.5f} {'swapped' if r > 0.995 else 'NOT swapped'}")


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 4 — score every member alone, print a summary per source, and plot it
# ---------------------------------------------------------------------------------------------------------------------
board = pd.DataFrame({"source": {n: s for n, (_, _, s) in members.items()},
                      "oof_auc": {n: roc_auc_score(y, o) for n, (o, _, _) in members.items()}}).sort_values("oof_auc", ascending=False)
# a table with one row per member: its source and its AUC on the train rows (from its OOF), best member first
summary = board.groupby("source").oof_auc.agg(members="size", best="max", median="median").sort_values("best", ascending=False)
# group the table by source: how many members, best AUC, median AUC; sources with the best member first
print(summary.round(5).to_string())                        # print that summary

fig, ax = plt.subplots(figsize=(8.5, 4.4))                 # start a chart
order = list(summary.index)                                # list of source names, in the summary's order
for i, s in enumerate(order):                              # one row of dots per source
    v = board.oof_auc[board.source == s].values            # the AUCs of this source's members
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=18, alpha=0.75)
    # x = AUC, y = the source's row number plus a little random up/down shift so dots don't sit on top of each other
if "gpt2_target_first" in board.index:                     # if GPT-2 was loaded
    ax.axvline(board.oof_auc["gpt2_target_first"], color="crimson", ls="--", lw=1, label="GPT-2 target-first")
                                                           # draw a red dashed vertical line at GPT-2's AUC
    ax.legend(loc="lower left", frameon=False)             # show the label of that line
ax.set_yticks(range(len(order)), order); ax.set_xlabel("single-model OOF AUC")   # source names on the y axis
ax.set_title(f"{len(members)} members, by source", loc="left", fontweight="bold")   # chart title
plt.tight_layout(); plt.show()                             # fit the layout and draw the chart


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 5 — build stack A (all members) and stack B (all except GPT-2), mix them, write submission.csv
# ---------------------------------------------------------------------------------------------------------------------
lg = lambda r: np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
# lg = "logit": turns a number between 0 and 1 into a number from about -14 to +14 (log(r / (1 - r))).
# np.clip keeps r away from exactly 0 and 1, where the log would be infinite.
stacker = lambda: LogisticRegression(C=0.01, tol=1e-8, max_iter=200, solver="newton-cholesky")
# stacker() creates a NEW logistic regression each time it is called.
# C=0.01 = strong regularisation (keeps the weights small), tol=1e-8 + newton-cholesky = solve it fully,
# so the result is the same on any computer.


def X_of(cols, part=0):                                    # build the input table for the stacker
    return lg(np.column_stack([members[n][part] for n in cols]).astype(np.float64))
    # part=0 -> the OOF ranks, part=1 -> the test ranks; one column per member in `cols`;
    # converted to float64 (more precise), then passed through lg()


def stack(cols):                                           # fit the stacker on the members in `cols`
    """nested OOF ranks (per fold), nested AUC, test ranks from the full fit, full-fit coefficients"""
    X, pred = X_of(cols), np.zeros(N)                      # X = OOF inputs (N rows x members), pred = empty result array
    for k in range(5):                                     # "nested CV": for each fold k...
        a, b = fold_ids != k, fold_ids == k                # a = rows NOT in fold k (to train), b = rows in fold k (to score)
        pred[b] = rankdata(stacker().fit(X[a], y[a]).decision_function(X[b])) / b.sum()
        # train a fresh stacker on rows a, predict rows b (decision_function = the model's score before the
        # sigmoid), turn those scores into ranks / row count, and put them in pred at rows b
    full = stacker().fit(X, y)                             # now train one stacker on ALL train rows...
    test = rankdata(full.decision_function(X_of(cols, 1))) / NT
                                                           # ...and use it on the test inputs -> test ranks (0-1)
    return pred, roc_auc_score(y, pred), test, pd.Series(full.coef_[0], index=cols)
    # return: the nested OOF predictions, their AUC (the "nested CV" score), the test predictions,
    # and the weight the full stacker gave each member (as a table: member name -> weight)


def fold_line(p):                                          # helper: AUC of predictions p inside each fold, as text
    return " ".join(f"{roc_auc_score(y[fold_ids == k], p[fold_ids == k]):.5f}" for k in range(5))


cols_A = list(board.index)                                 # stack A uses every member
cols_B = [c for c in cols_A if c != "gpt2_target_first"]   # stack B uses every member except GPT-2
oof_A, auc_A, test_A, coef_A = stack(cols_A)               # fit stack A
print(f"stack A, with GPT-2    : {len(cols_A)} members, nested CV {auc_A:.6f}  ({time.time() - T0:.0f}s)", flush=True)
oof_B, auc_B, test_B, coef_B = stack(cols_B)               # fit stack B
print(f"stack B, without GPT-2 : {len(cols_B)} members, nested CV {auc_B:.6f}  ({time.time() - T0:.0f}s)")

curve = []                                                 # list of (weight, AUC)
for w in (0.0, 0.25, 0.5, 0.75, 1.0):                      # try 5 mixing weights
    p = w * oof_A + (1 - w) * oof_B                        # mix: w parts stack A + (1 - w) parts stack B
    curve.append((w, roc_auc_score(y, p)))                 # score the mix on the train rows
    print(f"weight of stack A {w:.2f}: nested CV {curve[-1][1]:.6f} | folds {fold_line(p)}")

W_MIX = 0.5                     # the point goodpjw2008's public check picked; not tuned on our own public scores
twostack = rankdata(W_MIX * test_A + (1 - W_MIX) * test_B) / NT
                                                           # THE FINAL PREDICTION: half stack A + half stack B on the
                                                           # test rows, turned into ranks / NT (numbers from 0 to 1)
pd.DataFrame({"id": test_ids, "is_fraud": twostack}).to_csv(f"{WORK}/submission.csv", index=False)
                                                           # write submission.csv: columns id and is_fraud
print(f"\nsubmission.csv: rank mean of stack A and stack B, nested CV {dict(curve)[W_MIX]:.6f} (public LB 0.95257 on 5 Nov)")
print("submission.csv SHA-256", hashlib.sha256(open(f"{WORK}/submission.csv", "rb").read()).hexdigest())
                                                           # print the file's fingerprint; same fingerprint = same file
new = [c for c in cols_A if c.startswith("sadam:v5") or c.startswith("sadam:v6")]   # Sadam's 4 newest members
if new:
    print("\nweights of Sadam Torres's newest members in stack A (rank of |weight| among", len(cols_A), "members):")
    rk = coef_A.abs().rank(ascending=False)                # rank members by the size of their weight (1 = biggest)
    for c in new:                                          # print each new member's AUC, weight and weight rank
        print(f"  {c:22s} OOF {roc_auc_score(y, members[c][0]):.5f}  weight {coef_A[c]:+.3f}  (#{int(rk[c])})")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})   # 2 charts side by side
ws, vs = zip(*curve)                                       # split the curve into weights (ws) and AUCs (vs)
axes[0].plot(ws, vs, "o-", color="#2a78d6")                # left chart: AUC against mixing weight, dots + line
axes[0].axvline(W_MIX, color="#999", ls=":", lw=1)         # dotted vertical line at the chosen weight 0.5
for w, v in curve:
    axes[0].annotate(f"{v:.5f}", (w, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
                                                           # write each AUC value just above its dot
axes[0].set_xlabel("weight of stack A (with GPT-2)"); axes[0].set_ylabel("nested CV AUC")
axes[0].set_title("The mix curve", loc="left", fontweight="bold")
top = coef_A.reindex(coef_A.abs().sort_values(ascending=False).index).head(12)
                                                           # the 12 members with the biggest weights (by size) in stack A
axes[1].barh(range(len(top)), top.values, color=["#2a78d6" if v > 0 else "#eb6834" for v in top.values])
                                                           # right chart: horizontal bars, blue = positive, orange = negative
axes[1].set_yticks(range(len(top)), top.index, fontsize=8.5); axes[1].invert_yaxis(); axes[1].axvline(0, color="#999", lw=0.8)
                                                           # member names on the y axis, biggest on top, a line at 0
axes[1].set_title("Largest weights in stack A", loc="left", fontweight="bold")
plt.tight_layout(); plt.show()


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 6 — measure how much GPT-2 is inside any submission file
# ---------------------------------------------------------------------------------------------------------------------
P8_SHA = "f273087c3324d11ef6068e3fef8ee4a573064b7070eb4411f9eaa76a54e79a8a"     # goodpjw2008 Part 8, public 0.95235
SOV_SHA = "d00fc61a239fb7c4ba84585779282fbe5d663863ae4a992b6b40ec7497b85364"    # amanatar Sovereign Fusion, public 0.95237
# fingerprints of the 2 exact public files we want; if their notebooks re-run and the files change, we will notice
_sha_cache = {}                                            # remembers fingerprints already computed (saves time)


def by_sha(sha):                                           # find the attached CSV whose fingerprint equals `sha`
    for p in sorted(glob.glob(f"{INPUT}/**/*.csv", recursive=True)):   # every CSV under the input folder
        if os.path.getsize(p) < 6_000_000 or os.path.getsize(p) > 12_000_000:
            continue                                       # submission files are ~8 MB: skip files far from that size
        if p not in _sha_cache:
            _sha_cache[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()   # compute the file's fingerprint once
        if _sha_cache[p] == sha:
            return p                                       # found it: return its path
    return None                                            # not found


def by_name(fname, hint):                                  # find a file by name whose path contains `hint`
    hits = [p for p in glob.glob(f"{INPUT}/**/{fname}", recursive=True) if hint in p]
    return hits[0] if hits else None                       # first match, or None


def read_ranks(path):                                      # read a submission CSV and return its ranks (0-1)
    f = pd.read_csv(path)
    assert np.array_equal(f.id.values, test_ids) and np.isfinite(f.is_fraud).all(), path
                                                           # stop with an error if ids are in a different order or NaN
    return rankdata(f.is_fraud.values) / NT


names_all = list(members)                                  # all member names, in loading order
GI = names_all.index("gpt2_target_first")                  # the column number of GPT-2 in that list
Z1 = np.column_stack([X_of(names_all, 1), np.ones(NT)])    # table of every member's test logits + a column of 1s
                                                           # (the 1s let the regression have an intercept)
z_gpt2 = lg(members["gpt2_target_first"][1].astype(np.float64))   # GPT-2's test logits alone (used in cell 7)


def gpt2_share(ranks):                                     # how much GPT-2 is inside a file?
    t = lg(ranks)                                          # the file's ranks -> logits
    beta = np.linalg.lstsq(Z1, t, rcond=None)[0]           # linear regression: write the file as a weighted sum of the
                                                           # members' test logits; beta = one weight per member (+ intercept)
    r2 = 1 - np.var(t - Z1 @ beta) / np.var(t)             # R²: how well that weighted sum explains the file (1 = perfect)
    return beta[GI] / np.std(t), r2                        # GPT-2's weight divided by the file's spread (so files with
                                                           # different scales are comparable), and R²


p_sov, p_p8 = by_sha(SOV_SHA), by_sha(P8_SHA)              # find the 2 public files by fingerprint
assert p_sov and p_p8, "attach amanatar's Sovereign Fusion output and goodpjw2008's series notebook output (Part 8 file)"
                                                           # stop with this message if either one is missing
files = {"stack A (with GPT-2)": (test_A, None), "stack B (without GPT-2)": (test_B, None),
         "two-stack 0.5 mix (ours, submission.csv)": (twostack, 0.95257)}
# the files to measure: name -> (test ranks, known public score or None)
for label, fname, lb in [("Part 6 (no GPT-2)", "submission_part6.csv", 0.95215), ("Part 7 (with GPT-2)", "submission_part7.csv", 0.95222),
                         ("Part 8 mix 0.75", "submission_mix75.csv", 0.95232)]:
    p = by_name(fname, "s6e11-part")                       # goodpjw2008's other files, found by name
    if p: files[label] = (read_ranks(p), lb)               # add them if they are attached
sov, p8 = read_ranks(p_sov), read_ranks(p_p8)              # ranks of the 2 pinned public files
files["Part 8 mix 0.5"] = (p8, 0.95235)
files["Sovereign Fusion"] = (sov, 0.95237)
base = rankdata(0.5 * sov + 0.5 * p8) / NT                 # rebuild the 0.95238 "Getting Started" file: half + half, ranked
files["0.5 Sovereign + 0.5 Part 8"] = (base, 0.95238)

share_tab = pd.DataFrame([(k, *gpt2_share(v), lb) for k, (v, lb) in files.items()],
                         columns=["file", "GPT-2 share", "R2", "public LB"]).set_index("file")
# one row per file: GPT-2 share, R², public score
print(share_tab.round({"GPT-2 share": 4, "R2": 5}).to_string())


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 7 — lower the GPT-2 share of the 0.95238 file to 0.116 -> submission_gpt2share.csv (the second file)
# ---------------------------------------------------------------------------------------------------------------------
SHARE_TARGET = 0.116            # both 0.5 mixes; the peak of goodpjw2008's public curve
ALPHA = 0.08012304017320272     # the bisection result below, frozen when the file was scored


def adjust(alpha):                                         # remove `alpha` times GPT-2 from the base file
    return rankdata(lg(base) - alpha * z_gpt2) / NT        # base logits minus alpha x GPT-2 logits, then ranks / NT


lo, hi = 0.0, 0.3                                          # search alpha between 0 and 0.3
for _ in range(30):                                        # bisection: 30 rounds of "try the middle, keep the right half"
    mid = (lo + hi) / 2                                    # the middle of the current range
    if gpt2_share(adjust(mid))[0] > SHARE_TARGET: lo = mid  # still too much GPT-2 -> alpha must be bigger
    else: hi = mid                                         # too little GPT-2 -> alpha must be smaller
print(f"bisection alpha {lo:.6f} | frozen alpha {ALPHA:.6f}")
assert abs(lo - ALPHA) < 1e-3, "the share estimate moved: check that the attached inputs are the pinned versions"
# we use the FROZEN alpha (so the file is the same as the one that was scored); this check stops the notebook if the
# freshly computed alpha is far from it, which would mean the inputs changed

final = adjust(ALPHA)                                      # the adjusted file
s, r2 = gpt2_share(final)                                  # measure its GPT-2 share again (should be ~0.116)
print(f"GPT-2 share {gpt2_share(base)[0]:.4f} -> {s:.4f} | 1 - rank correlation with the 0.95238 base "
      f"{(1 - spearmanr(final, base).correlation) * 1e4:.2f}e-4")
                                                           # share before -> after, and how far the file moved
pd.DataFrame({"id": test_ids, "is_fraud": final}).to_csv(f"{WORK}/submission_gpt2share.csv", index=False)   # write it
print("submission_gpt2share.csv written (public LB 0.95240)")

fig, ax = plt.subplots(figsize=(8.5, 4.2))                 # chart: public score against GPT-2 share
pts = share_tab.dropna(subset=["public LB"])               # only files with a known public score
pts = pd.concat([pts, pd.DataFrame({"GPT-2 share": [s], "public LB": [0.95240]}, index=["submission_gpt2share.csv"])])
                                                           # add the adjusted file as one more point
color = {k: ("#eb6834" if "ours" in k or "gpt2share" in k else "#1baf7a" if ("Sovereign" in k) else "#2a78d6" if "Part" in k else "#898781") for k in pts.index}
                                                           # colours: orange = ours, green = Sovereign, blue = goodpjw2008
for k, row in pts.iterrows():                              # one dot + label per file
    ax.scatter(row["GPT-2 share"], row["public LB"], s=60, color=color[k], zorder=3)
    ax.annotate(k, (row["GPT-2 share"], row["public LB"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
gp = pts.loc[[k for k in pts.index if k.startswith("Part")]].sort_values("GPT-2 share")   # goodpjw2008's files only
ax.plot(gp["GPT-2 share"], gp["public LB"], color="#2a78d6", lw=1, alpha=0.6)   # connect them with a line
ax.axvline(SHARE_TARGET, color="#999", ls=":", lw=1)       # dotted line at the target share 0.116
ax.set_xlabel("GPT-2 share (coefficient / sd of the file's rank-logit)"); ax.set_ylabel("public LB")
ax.set_title("Public score against GPT-2 share", loc="left", fontweight="bold")
ax.set_xlim(-0.02, 0.33)                                   # x axis range
plt.tight_layout(); plt.show()


# %% ------------------------------------------------------------------------------------------------------------------
# CELL 8 — how noisy is a public score? (simulate many "public boards" from the train rows)
# ---------------------------------------------------------------------------------------------------------------------
def public_draws(pred_a, pred_b, draws=300, rows=60000, seed=0):
    rng, d = np.random.default_rng(seed), []               # random generator (fixed seed = same result every run), results
    for _ in range(draws):                                 # 300 times:
        i = rng.choice(N, rows, replace=False)             # pick 60,000 random train rows (about the public board's size)
        d.append(roc_auc_score(y[i], pred_a[i]) - roc_auc_score(y[i], pred_b[i]))
                                                           # AUC of file a minus AUC of file b on those rows
    return np.array(d)                                     # 300 differences


mix_oof = W_MIX * oof_A + (1 - W_MIX) * oof_B              # the nested OOF predictions of the 0.5 mix
fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))           # 2 charts side by side
for ax, (label, pa, pb) in zip(axes, [("stack A vs stack B", oof_A, oof_B), ("stack A vs the 0.5 mix", oof_A, mix_oof)]):
    d = public_draws(pa, pb)                               # 300 simulated differences
    true = roc_auc_score(y, pa) - roc_auc_score(y, pb)     # the difference on ALL train rows (the "real" difference)
    print(f"{label:24s}: all rows {true * 1e4:+.2f}e-4 | 60k-row draws {d.mean() * 1e4:+.2f} ± {d.std() * 1e4:.2f} "
          f"(x1e-4) | opposite sign in {np.mean(np.sign(d) != np.sign(true)):.0%} of draws")
                                                           # average and spread of the 300 differences, and how often a
                                                           # draw shows the wrong winner
    ax.hist(d * 1e4, bins=40, color="#9ec5f4"); ax.axvline(true * 1e4, color="crimson", lw=1.5)
                                                           # histogram of the 300 differences, red line = real difference
    ax.axvline(0, color="#555", lw=0.8); ax.set_title(label, fontsize=10); ax.set_xlabel("AUC difference on a draw (x1e-4)")
plt.tight_layout(); plt.show()
print(f"total run time {time.time() - T0:.0f}s")           # how long the whole notebook took
