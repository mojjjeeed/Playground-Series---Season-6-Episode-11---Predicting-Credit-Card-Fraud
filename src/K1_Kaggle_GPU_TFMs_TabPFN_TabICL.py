# %% [markdown]
# # K1 · Tabular Foundation Models on Kaggle GPU — TabPFN v3, v2.6, v2.5 and TabICL-2
#
# **How to run on Kaggle**
# 1. New Notebook → *Add Input* → competition **playground-series-s6e11**.
# 2. Settings → Accelerator **GPU T4 x2** · Internet **On**.
# 3. Add-ons → Secrets → add **HF_TOKEN** (your HuggingFace token; TabPFN weights are gated) and attach it.
# 4. **Save Version → Save & Run All (Commit)** so it runs in the background (≤12 h) and keeps the outputs.
# 5. Download `/kaggle/working/oof/*.npy` from the Output tab → put them in the local `oof/` folder → re-run notebook 06.
#
# **Leak-free by construction.** Folds are the exact folds used by every local model (md5-checked below). For each fold,
# the in-context set is drawn *only* from that fold's training rows: all frauds + a random sample of legit rows
# (AUC is rank-based, so the shifted class prior does not hurt). The validation fold is never in the context.
# Each (model, fold) is checkpointed, so a re-run resumes instead of starting over.

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.2.0", "tabicl"], check=False)

# %%
import os, time, glob, hashlib, threading
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    print("HF_TOKEN secret not found — TabPFN downloads will fail:", e)

N_GPU = torch.cuda.device_count()
print("GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])

# %% [markdown]
# ## Settings

# %%
N_NEG = 20000            # legit rows in each fold's context (plus ALL frauds of the training folds, ~9.4k)
                         # local test (fold 0): 12k context 0.9438 -> 24k context 0.9456 AUC, so bigger is better;
                         # raise this if the per-fold timings below leave room in the 12 h session.
TEST_FOLDS = 2           # test is predicted by the first TEST_FOLDS fold contexts and averaged (time budget)
CHUNK = 4000             # query rows per predict call (auto-halved on GPU out-of-memory)
TIME_BUDGET_H = 11.0     # Kaggle kills sessions at 12 h (and may drop outputs): stop starting new folds after this
T_START = time.time()
OUT, CKPT = "/kaggle/working/oof", "/kaggle/working/ckpt"
os.makedirs(OUT, exist_ok=True); os.makedirs(CKPT, exist_ok=True)

# %% [markdown]
# ## Data + the exact local folds

# %%
DATA = glob.glob("/kaggle/input/**/train.csv", recursive=True)[0].rsplit("/", 1)[0]
train = pd.read_csv(f"{DATA}/train.csv"); test = pd.read_csv(f"{DATA}/test.csv")
TARGET = "is_fraud"
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
RAW = NUM + CAT + BOOL
y = train[TARGET].astype(int).values

FOLDS_MD5 = "8d15125606b4d0558f5e1757e4443695"
fold_ids = np.zeros(len(y), dtype=int)
uploaded = glob.glob("/kaggle/input/**/folds.npy", recursive=True)
if uploaded:
    fold_ids = np.load(uploaded[0]).astype(int)
else:
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        fold_ids[va] = k
md5 = hashlib.md5(fold_ids.astype(np.int64).tobytes()).hexdigest()
assert md5 == FOLDS_MD5, f"Fold mismatch ({md5}). Upload local artifacts/folds.npy as a Kaggle dataset and re-run."
print("folds OK", np.bincount(fold_ids))

def frame(df):
    X = df[RAW].copy()
    for c in CAT: X[c] = pd.Categorical(X[c], categories=sorted(train[c].unique())).codes
    for c in BOOL: X[c] = X[c].astype(int)
    return X.astype(np.float32).values

X, Xt = frame(train), frame(test)

def context_idx(train_mask, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(train_mask & (y == 1))[0]; neg = np.where(train_mask & (y == 0))[0]
    return np.r_[pos, rng.choice(neg, N_NEG, replace=False)]

# %% [markdown]
# ## Models

# %%
from huggingface_hub import hf_hub_download

def make_tabpfn(ckpt_repo, ckpt_file):
    def make(device):
        from tabpfn import TabPFNClassifier
        path = hf_hub_download(ckpt_repo, ckpt_file, token=os.environ.get("HF_TOKEN"))
        return TabPFNClassifier(model_path=path, device=device, n_estimators=2, random_state=0,
                                ignore_pretraining_limits=True)
    return make

def make_tabicl(device):
    from tabicl import TabICLClassifier
    try:
        return TabICLClassifier(device=device, n_estimators=2, kv_cache=True, random_state=0)
    except TypeError:
        return TabICLClassifier(device=device, n_estimators=2, random_state=0)

# priority order: with 2 GPUs, GPU0 runs tabpfn_v3 then tabpfn_v26; GPU1 runs tabicl_v2 then tabpfn_v25
MODELS = {
    "tabpfn_v3": make_tabpfn("Prior-Labs/tabpfn_3", "tabpfn-v3-classifier-v3_20260417_binary.ckpt"),
    "tabicl_v2": make_tabicl,
    "tabpfn_v26": make_tabpfn("Prior-Labs/tabpfn_2_6", "tabpfn-v2.6-classifier-v2.6_default.ckpt"),
    "tabpfn_v25": make_tabpfn("Prior-Labs/tabpfn_2_5", "tabpfn-v2.5-classifier-v2.5_default.ckpt"),
}

# %% [markdown]
# ## Runner (checkpointed per model × fold; models spread over the available GPUs)

# %%
def predict(m, Q, chunk=CHUNK):
    out, i = [], 0
    while i < len(Q):
        try:
            out.append(m.predict_proba(Q[i:i + chunk])[:, 1]); i += chunk
        except Exception as e:
            if "out of memory" not in str(e).lower() or chunk <= 250:
                raise
            torch.cuda.empty_cache(); chunk //= 2; print(f"   OOM -> chunk {chunk}", flush=True)
    return np.concatenate(out)

def run_model(name, device):
    t0 = time.time()
    for k in range(5):
        path = f"{CKPT}/{name}_fold{k}.npz"
        if os.path.exists(path):
            continue
        if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
            print(f"[{name}] time budget reached before fold {k}; skipping the rest of this model", flush=True)
            return
        tr, va = fold_ids != k, fold_ids == k
        ci = context_idx(tr, seed=k)
        m = MODELS[name](device); m.fit(X[ci], y[ci])
        p_va = predict(m, X[va])
        p_te = predict(m, Xt) if k < TEST_FOLDS else np.array([])
        np.savez(path, va=p_va, te=p_te)
        print(f"[{name} @ {device}] fold {k} AUC {roc_auc_score(y[va], p_va):.5f}  ({time.time()-t0:.0f}s)", flush=True)
        del m; torch.cuda.empty_cache()
    oof = np.zeros(len(y)); pt = np.zeros(len(Xt))
    for k in range(5):
        d = np.load(f"{CKPT}/{name}_fold{k}.npz"); oof[fold_ids == k] = d["va"]
        if k < TEST_FOLDS: pt += d["te"] / TEST_FOLDS
    np.save(f"{OUT}/{name}_oof.npy", oof); np.save(f"{OUT}/{name}_test.npy", pt)
    print(f"=== {name}: CV AUC {roc_auc_score(y, oof):.5f}  total {time.time()-t0:.0f}s", flush=True)

def worker(names, device):
    for n in names:
        try:
            run_model(n, device)
        except Exception as e:
            print(f"!!! {n} failed on {device}: {type(e).__name__}: {e}", flush=True)

devices = [f"cuda:{i}" for i in range(max(N_GPU, 1))] if N_GPU else ["cpu"]
names = list(MODELS)
threads = [threading.Thread(target=worker, args=(names[i::len(devices)], d)) for i, d in enumerate(devices)]
for th in threads: th.start()
for th in threads: th.join()

# %% [markdown]
# ## Summary + quick blend check

# %%
res = {}
for n in MODELS:
    p = f"{OUT}/{n}_oof.npy"
    if os.path.exists(p): res[n] = roc_auc_score(y, np.load(p))
print(pd.Series(res).sort_values(ascending=False))
if len(res) > 1:
    R = np.mean([pd.Series(np.load(f"{OUT}/{n}_oof.npy")).rank().values for n in res], axis=0)
    print("rank-average of TFMs:", round(roc_auc_score(y, R), 5))
print(sorted(os.listdir(OUT)))
