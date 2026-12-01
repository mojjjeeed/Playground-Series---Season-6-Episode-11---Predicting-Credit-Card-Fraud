# %% [markdown]
# # K5 · TabPFN-3.5 on digit/value-TE features — both T4 GPUs, folds split across them
#
# Runs only TabPFN-3.5 (the K3 run skipped it because of a loading bug, fixed here: the official
# `create_default_for_version(ModelVersion.V3_5)` loader is used). Same 96 leak-free features and same folds as K3 and
# every local model, so its OOF/test files stack directly with them.
#
# Local fold-0 check (10k rows): TabPFN-3.5 0.9507 alone vs 4-leaf LightGBM 0.9509; rank-average of the two 0.9513.
#
# **Run:** inputs = competition + your `our_oofs` dataset (for `folds.npy`); GPU **T4 x2**; Internet **On**;
# secrets **HF_TOKEN** and **TABPFN_TOKEN**; Save & Run All (Commit). Output: `oof/tabpfn35_oof.npy`, `oof/tabpfn35_test.npy`.

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.2.0", "tabicl", "pytabkit"], check=False)

# %%
import os, time, glob, json, hashlib, threading, queue, warnings, gc
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import lightgbm as lgb                      # import before torch (two OpenMP runtimes otherwise clash on some builds)
import xgboost as xgb
from catboost import CatBoostClassifier
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

for secret in ("HF_TOKEN", "TABPFN_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ[secret] = UserSecretsClient().get_secret(secret)
        print(f"{secret}: loaded")
    except Exception:
        print(f"{secret}: not set")

N_GPU = torch.cuda.device_count()
print("GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)], "| CPUs:", os.cpu_count())

# %% [markdown]
# ## Settings

# %%
TIME_BUDGET_H = 11.0          # Kaggle kills at 12 h; no new model-fold starts after this
TFM_NEG = 15000               # legit rows per context (+ all ~9.4k frauds); fold-0 test at this size: AUC 0.9507
TFM_TEST_FOLDS = 2            # test predicted by fold-0 and fold-1 contexts (one per GPU), averaged
WORK = "/kaggle/working"; FE = f"{WORK}/fe"; OOF = f"{WORK}/oof"; CK = f"{WORK}/ckpt"
for d in (FE, OOF, CK): os.makedirs(d, exist_ok=True)
T0 = time.time()
def elapsed_h(): return (time.time() - T0) / 3600

# %% [markdown]
# ## Data and the exact local folds

# %%
DATA = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if "playground-series-s6e11" in p][0].rsplit("/", 1)[0]
train = pd.read_csv(f"{DATA}/train.csv"); test = pd.read_csv(f"{DATA}/test.csv")
TARGET = "is_fraud"
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
RAW = NUM + CAT + BOOL
for df in (train, test): df[BOOL] = df[BOOL].astype(int)
y = train[TARGET].astype(int).values

FOLDS_MD5 = "8d15125606b4d0558f5e1757e4443695"
up = glob.glob("/kaggle/input/**/folds.npy", recursive=True)
if up:
    fold_ids = np.load(up[0]).astype(int)
else:
    fold_ids = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        fold_ids[va] = k
assert hashlib.md5(fold_ids.astype(np.int64).tobytes()).hexdigest() == FOLDS_MD5, "fold mismatch: attach folds.npy"
print("folds OK", np.bincount(fold_ids))

# %% [markdown]
# ## Features: digit keys + per-value target encodings (built per fold, cached)

# %%
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]

def digit_keys(frame):
    out = {}
    for name in FLOATS:
        k = np.rint(100 * frame[name].to_numpy(dtype=np.float64)).astype(np.int64); integer = k // 100
        length = np.ones(len(k), dtype=np.int64); pos = integer > 0
        length[pos] = np.floor(np.log10(integer[pos])).astype(np.int64) + 1
        out["cent_" + name] = k % 100; out["integer_" + name] = integer; out["tens_" + name] = k // 1000
        out["tenths_" + name] = k // 10; out["leading1_" + name] = integer // np.power(10, length - 1)
        out["leading2_" + name] = integer // np.power(10, np.maximum(length - 2, 0)); out["length_" + name] = length
    return pd.DataFrame(out, index=frame.index)

def fold_features(fit_frame, fit_y, others):
    frames = [fit_frame[RAW].reset_index(drop=True)] + [f[RAW].reset_index(drop=True) for f in others]
    keys = [digit_keys(f) for f in frames]
    key_cols = [("value_" + c, [f[c] for f in frames]) for c in RAW] + [("digit_" + c, [k[c] for k in keys]) for c in keys[0].columns]
    te = [{} for _ in frames]
    for name, series in key_cols:
        arrs = [s.astype(str).to_numpy().reshape(-1, 1) if not pd.api.types.is_numeric_dtype(s) else s.to_numpy().reshape(-1, 1) for s in series]
        enc = TargetEncoder(target_type="binary", smooth=20.0, cv=5, shuffle=True, random_state=0)
        te[0]["te_" + name] = enc.fit_transform(arrs[0], fit_y).ravel().astype(np.float32)
        for j in range(1, len(frames)): te[j]["te_" + name] = enc.transform(arrs[j]).ravel().astype(np.float32)
    cats = {c: sorted(frames[0][c].astype(str).unique()) for c in CAT}
    out = []
    for j, f in enumerate(frames):
        X = f.copy()
        for c in CAT: X[c] = pd.Categorical(X[c].astype(str), categories=cats[c]).codes
        cents = {c: keys[j][c].to_numpy(dtype=np.float32) for c in keys[j] if c.startswith("cent_")}
        out.append(pd.concat([X, pd.DataFrame(cents), pd.DataFrame(te[j])], axis=1).astype(np.float32))
    return out

for k in range(5):
    if os.path.exists(f"{FE}/fold{k}_test.npy"): continue
    t = time.time(); tr, va = fold_ids != k, fold_ids == k
    Xf, Xv, Xt = fold_features(train[tr], y[tr], [train[va], test])
    for nm, X in (("fit", Xf), ("val", Xv), ("test", Xt)): np.save(f"{FE}/fold{k}_{nm}.npy", X.values)
    if k == 0: json.dump(list(Xf.columns), open(f"{FE}/columns.json", "w"))
    print(f"fold {k} features {Xf.shape} ({time.time()-t:.0f}s)", flush=True)
COLS = json.load(open(f"{FE}/columns.json")); CAT_IDX = [COLS.index(c) for c in CAT]
print(len(COLS), "features")

def fold_data(k):
    return [np.load(f"{FE}/fold{k}_{nm}.npy") for nm in ("fit", "val", "test")]

# %% [markdown]
# ## TabPFN-3.5 runner — GPU 0: folds 0, 2 (+ test with the fold-0 context); GPU 1: folds 1, 3, 4 (+ test with the fold-1 context)

# %%
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
LOG = open(f"{WORK}/run_log.txt", "a")
def log(msg):
    line = f"[{elapsed_h():5.2f}h] {msg}"; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()

def predict_chunked(m, Q, ch=4000):
    out, i = [], 0
    while i < len(Q):
        try:
            out.append(m.predict_proba(Q[i:i + ch])[:, 1]); i += ch
        except Exception as e:
            if "out of memory" not in str(e).lower() or ch <= 250: raise
            torch.cuda.empty_cache(); ch //= 2; log(f"OOM -> chunk {ch}")
    return np.concatenate(out)

def run_fold(k, dev):
    ck = f"{CK}/tabpfn35_f{k}.npz"
    if os.path.exists(ck): return
    if elapsed_h() > TIME_BUDGET_H: log(f"budget reached, fold {k} skipped"); return
    tr, va = fold_ids != k, fold_ids == k
    Xf, Xv, Xt = fold_data(k); yf = y[tr]; t = time.time()
    rng = np.random.default_rng(k)
    ci = np.r_[np.where(yf == 1)[0], rng.choice(np.where(yf == 0)[0], TFM_NEG, replace=False)]
    m = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, device=dev, n_estimators=2,
                                                    random_state=0, ignore_pretraining_limits=True)
    m.fit(Xf[ci], yf[ci])
    pv = predict_chunked(m, Xv)
    log(f"tabpfn35 @ {dev} fold {k}: AUC {roc_auc_score(y[va], pv):.5f} (val {time.time()-t:.0f}s)")
    pt = predict_chunked(m, Xt) if k < TFM_TEST_FOLDS else np.array([])
    if pt.size: log(f"tabpfn35 @ {dev} fold {k}: test done ({time.time()-t:.0f}s total)")
    np.savez(ck, va=pv, te=pt)
    del m, Xf, Xv, Xt; gc.collect(); torch.cuda.empty_cache()

PLAN = {0: [0, 2], 1: [1, 3, 4]} if N_GPU >= 2 else {0: [0, 1, 2, 3, 4]}
def worker(gpu):
    for k in PLAN[gpu]:
        try: run_fold(k, f"cuda:{gpu}")
        except Exception as e: log(f"!!! fold {k} on cuda:{gpu} failed: {type(e).__name__}: {str(e)[:300]}")
threads = [threading.Thread(target=worker, args=(g,)) for g in PLAN]
for th in threads: th.start()
for th in threads: th.join()

# %% [markdown]
# ## Assemble OOF/test (only if all 5 folds finished)

# %%
done = [k for k in range(5) if os.path.exists(f"{CK}/tabpfn35_f{k}.npz")]
log(f"finished folds: {done}")
if len(done) == 5:
    oof = np.zeros(len(y)); pt, n = np.zeros(len(test)), 0
    for k in range(5):
        d = np.load(f"{CK}/tabpfn35_f{k}.npz"); oof[fold_ids == k] = d["va"]
        if d["te"].size: pt += d["te"]; n += 1
    np.save(f"{OOF}/tabpfn35_oof.npy", oof); np.save(f"{OOF}/tabpfn35_test.npy", pt / n)
    log(f"=== tabpfn35: CV AUC {roc_auc_score(y, oof):.5f} | test from {n} fold contexts")
else:
    log("not all folds finished; per-fold checkpoints are in /kaggle/working/ckpt (download them and I can resume)")
