# %% [markdown]
# # K3 · Full GPU ensemble on digit/value-TE features — GBDTs + neural nets + TFMs → nested-CV stack
#
# **Features** (per fold, leak-free): raw 24 columns + 6 cent keys + target encodings of every exact raw value and of
# 42 digit keys (cent, integer, tens, tenths, first digit, first two digits, length) of the 6 float columns.
# Recipe from the public notebook "S6E11 Fraud | LB 0.95095 | Shallow Digit Models" (G. Mamarin): 4-leaf LightGBM on
# these features reaches OOF 0.95026. Here the same features feed a whole model zoo.
#
# **Models** (each one: same 5 folds, OOF + test saved, checkpointed per fold):
# | family | models | device |
# |---|---|---|
# | LightGBM | 4-leaf ×3 seeds, 8-leaf, extra-trees | CPU |
# | XGBoost | depth 2, depth 3, depth 4 | CUDA |
# | CatBoost | depth 4, depth 6 | CUDA |
# | Linear | L2 logistic regression | CPU |
# | Neural nets | RealMLP, TabM, plain MLP | CUDA |
# | TFMs | TabPFN-3.5 (needs TABPFN_TOKEN; dedicated GPU 0), TabICL-2 | CUDA |
#
# **How to run on Kaggle**
# 1. *Add Input*: competition **playground-series-s6e11**; your private dataset with `folds.npy` (and our `oof/` pairs).
# 2. Settings: **GPU T4 ×2**, Internet **On**.
# 3. Secrets: **HF_TOKEN** (HuggingFace). Optional **TABPFN_TOKEN** for TabPFN-3.5 (accept the license at
#    https://ux.priorlabs.ai → Licenses, then copy your API key from the account page).
# 4. **Save Version → Save & Run All (Commit)**. Stops starting new work after `TIME_BUDGET_H` and still stacks what finished.
# 5. Outputs: `oof/*.npy` (all members), `submission_*.csv`, `stack_summary.json`, `cv_leaderboard.csv`.
#
# **Leak control**: features and models see only each fold's training rows; TargetEncoder cross-fits training rows
# internally; the stacker's score is nested CV (fit on 4 folds of OOF, score the 5th).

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
TFM_NEG = 20000               # legit rows in each TFM context (+ all frauds of the training folds)
TFM_TEST_FOLDS = 2            # TFM test predictions from the first k fold contexts (time)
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
# ## Model zoo — each entry: fit(Xf, yf, Xv, yv, device) → (pred_val, pred_test_or_None)

# %%
def m_lgbm(params, seeds=(42,)):
    def fit(Xf, yf, Xv, yv, Xt, dev):
        pv, pt = 0, 0
        for s in seeds:
            m = lgb.LGBMClassifier(**params, random_state=s, n_jobs=os.cpu_count()).fit(Xf, yf, categorical_feature=CAT_IDX)
            pv = pv + m.predict_proba(Xv)[:, 1] / len(seeds); pt = pt + m.predict_proba(Xt)[:, 1] / len(seeds)
        return pv, pt
    return fit

def m_xgb(params, rounds=20000):
    def fit(Xf, yf, Xv, yv, Xt, dev):
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": dev, **params}
        dtr, dva, dte = xgb.DMatrix(Xf, yf), xgb.DMatrix(Xv, yv), xgb.DMatrix(Xt)
        b = xgb.train(p, dtr, rounds, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
        r = (0, b.best_iteration + 1)
        return b.predict(dva, iteration_range=r), b.predict(dte, iteration_range=r)
    return fit

def m_cat(params):
    def fit(Xf, yf, Xv, yv, Xt, dev):
        gpu = dev.startswith("cuda")
        m = CatBoostClassifier(**params, eval_metric="AUC", random_seed=0, verbose=False,
                               task_type="GPU" if gpu else "CPU", devices=dev.split(":")[-1] if gpu else None)
        m.fit(Xf, yf, eval_set=(Xv, yv), early_stopping_rounds=300)
        return m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
    return fit

def m_logreg():
    def fit(Xf, yf, Xv, yv, Xt, dev):
        te_idx = [i for i, c in enumerate(COLS) if c.startswith("te_")]
        L = lambda X: np.log(np.clip(X[:, te_idx], 1e-6, 1 - 1e-6) / (1 - np.clip(X[:, te_idx], 1e-6, 1 - 1e-6)))
        sc = StandardScaler().fit(L(Xf))
        m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(L(Xf)), yf)
        return m.predict_proba(sc.transform(L(Xv)))[:, 1], m.predict_proba(sc.transform(L(Xt)))[:, 1]
    return fit

def m_pytabkit(cls_name, **kw):
    def fit(Xf, yf, Xv, yv, Xt, dev):
        import pytabkit
        cls = getattr(pytabkit, cls_name)
        to_df = lambda X: pd.DataFrame(X, columns=COLS).astype({c: "int32" for c in CAT}).astype({c: "category" for c in CAT})
        m = cls(device=dev, random_state=0, val_metric_name="1-auc_ovr", verbosity=0, **kw)
        m.fit(to_df(Xf), yf, to_df(Xv), yv, cat_col_names=CAT)
        return m.predict_proba(to_df(Xv))[:, 1], m.predict_proba(to_df(Xt))[:, 1]
    return fit

def m_mlp(epochs=12, bs=2048):
    def fit(Xf, yf, Xv, yv, Xt, dev):
        torch.manual_seed(0)
        sc = StandardScaler().fit(Xf); f = lambda X: torch.tensor(sc.transform(X), dtype=torch.float32, device=dev)
        A, V, T = f(Xf), f(Xv), f(Xt); Y = torch.tensor(yf, dtype=torch.float32, device=dev)
        net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 512), torch.nn.SiLU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(512, 256), torch.nn.SiLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(A) + bs - 1) // bs))
        best, best_state = -1, None
        for ep in range(epochs):
            net.train(); perm = torch.randperm(len(A), device=dev)
            for i in range(0, len(A), bs):
                idx = perm[i:i + bs]; opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(net(A[idx]).squeeze(1), Y[idx]).backward(); opt.step(); sched.step()
            net.eval()
            with torch.no_grad(): pv = torch.cat([net(V[i:i + 65536]) for i in range(0, len(V), 65536)]).squeeze(1).cpu().numpy()
            s = roc_auc_score(yv, pv)
            if s > best: best, best_state = s, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            pr = lambda Z: torch.cat([net(Z[i:i + 65536]) for i in range(0, len(Z), 65536)]).squeeze(1).cpu().numpy()
            return pr(V), pr(T)
    return fit

def m_tfm(kind):
    def fit(Xf, yf, Xv, yv, Xt, dev, k=None):
        rng = np.random.default_rng(k or 0)
        pos, neg = np.where(yf == 1)[0], np.where(yf == 0)[0]
        ci = np.r_[pos, rng.choice(neg, min(TFM_NEG, len(neg)), replace=False)]
        from huggingface_hub import hf_hub_download
        if kind == "tabicl":
            from tabicl import TabICLClassifier
            m = TabICLClassifier(device=dev, n_estimators=2, random_state=0)
        elif kind == "tabpfn35":
            # official loader (passing the .safetensors path to model_path fails with an UnpicklingError)
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
            m = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, device=dev, n_estimators=2,
                                                            random_state=0, ignore_pretraining_limits=True)
        else:
            from tabpfn import TabPFNClassifier
            path = hf_hub_download("Prior-Labs/tabpfn_3", "tabpfn-v3-classifier-v3_20260417_binary.ckpt", token=os.environ.get("HF_TOKEN"))
            m = TabPFNClassifier(model_path=path, device=dev, n_estimators=2, random_state=0, ignore_pretraining_limits=True)
        m.fit(Xf[ci], yf[ci])
        def pr(Q, ch=4000):
            out, i = [], 0
            while i < len(Q):
                try: out.append(m.predict_proba(Q[i:i + ch])[:, 1]); i += ch
                except Exception as e:
                    if "out of memory" not in str(e).lower() or ch <= 250: raise
                    torch.cuda.empty_cache(); ch //= 2
            return np.concatenate(out)
        return pr(Xv), (pr(Xt) if (k is not None and k < TFM_TEST_FOLDS) else None)
    return fit

H10 = dict(n_estimators=1600, num_leaves=4, learning_rate=0.03, min_child_samples=100, reg_lambda=1.0,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbosity=-1)
JOBS = [  # (name, worker kind, fit function) — order = priority within each worker
    ("lgbm_h10_3seed", "cpu", m_lgbm(H10, seeds=(42, 7, 2026))),
    ("logreg_te", "cpu", m_logreg()),
    ("lgbm_8leaf", "cpu", m_lgbm({**H10, "num_leaves": 8, "learning_rate": 0.02, "n_estimators": 2500})),
    ("lgbm_extratrees", "cpu", m_lgbm({**H10, "extra_trees": True, "n_estimators": 2500})),
    ("xgb_d2", "gpu", m_xgb(dict(max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, reg_lambda=1.0))),
    ("xgb_d3", "gpu", m_xgb(dict(max_depth=3, learning_rate=0.02, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, reg_lambda=1.0))),
    ("cat_d4_gpu", "gpu", m_cat(dict(iterations=20000, learning_rate=0.05, depth=4, l2_leaf_reg=5, border_count=254))),
    ("mlp_te", "gpu", m_mlp()),
    ("tabpfn35", "gpu", m_tfm("tabpfn35")),
    ("realmlp", "gpu", m_pytabkit("RealMLP_TD_Classifier", n_epochs=48, batch_size=1024)),
    ("tabicl", "gpu", m_tfm("tabicl")),
    ("xgb_d4", "gpu", m_xgb(dict(max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.4, min_child_weight=10, reg_lambda=2.0))),
    ("cat_d6_gpu", "gpu", m_cat(dict(iterations=20000, learning_rate=0.04, depth=6, l2_leaf_reg=8, border_count=254))),
    ("tabm", "gpu", m_pytabkit("TabM_D_Classifier", n_epochs=16, batch_size=2048)),
]
if not os.environ.get("TABPFN_TOKEN"):
    print("TABPFN_TOKEN not set → skipping TabPFN-3.5"); JOBS = [j for j in JOBS if j[0] != "tabpfn35"]

# %% [markdown]
# ## Runner: one CPU worker + one worker per GPU, checkpoint per model × fold, time budget

# %%
LOG = open(f"{WORK}/run_log.txt", "a")
def log(msg):
    line = f"[{elapsed_h():5.2f}h] {msg}"; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()

def run_job(name, fit, dev):
    is_tfm = name.startswith(("tabpfn", "tabicl"))
    for k in range(5):
        ck = f"{CK}/{name}_f{k}.npz"
        if os.path.exists(ck): continue
        if elapsed_h() > TIME_BUDGET_H: log(f"{name}: budget reached before fold {k}, skipped"); return
        tr, va = fold_ids != k, fold_ids == k
        Xf, Xv, Xt = fold_data(k); t = time.time()
        pv, pt = fit(Xf, y[tr], Xv, y[va], Xt, dev, k) if is_tfm else fit(Xf, y[tr], Xv, y[va], Xt, dev)
        np.savez(ck, va=pv, te=pt if pt is not None else np.array([]))
        log(f"{name} @ {dev} fold {k}: AUC {roc_auc_score(y[va], pv):.5f} ({time.time()-t:.0f}s)")
        del Xf, Xv, Xt; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    oof = np.zeros(len(y)); pt, n = np.zeros(len(test)), 0
    for k in range(5):
        d = np.load(f"{CK}/{name}_f{k}.npz"); oof[fold_ids == k] = d["va"]
        if d["te"].size: pt += d["te"]; n += 1
    np.save(f"{OOF}/{name}_oof.npy", oof); np.save(f"{OOF}/{name}_test.npy", pt / max(n, 1))
    log(f"=== {name}: CV AUC {roc_auc_score(y, oof):.5f}")

gpu_jobs = [j for j in JOBS if j[1] == "gpu"]
# TabPFN-3.5 is the slowest and most valuable member (fold-0 test: 0.9507 alone, +0.00045 blended with 4-leaf LGBM),
# so it gets GPU 0 to itself (then TabICL); every other GPU model runs on GPU 1.
DEDICATED = ["tabpfn35", "tabicl"]
assign = {j[0]: (0 if j[0] in DEDICATED or N_GPU < 2 else 1) for j in gpu_jobs}

def worker(kind, dev):
    for name, k, fit in JOBS:
        if k != kind or (kind == "gpu" and assign[name] != int(dev.split(":")[-1])): continue
        try: run_job(name, fit, dev)
        except Exception as e: log(f"!!! {name} on {dev} failed: {type(e).__name__}: {str(e)[:300]}")

threads = [threading.Thread(target=worker, args=("cpu", "cpu"))]
threads += [threading.Thread(target=worker, args=("gpu", f"cuda:{i}")) for i in range(N_GPU)] if N_GPU else []
for th in threads: th.start()
for th in threads: th.join()
log("all workers finished")

# %% [markdown]
# ## Stack: every OOF pair in /kaggle/working/oof and attached datasets (nested CV)

# %%
from scipy.special import logit
from scipy.stats import rankdata
pairs = {}
for f in glob.glob(f"{OOF}/*_oof.npy") + glob.glob("/kaggle/input/**/*_oof.npy", recursive=True):
    t = f.replace("_oof.npy", "_test.npy")
    if not os.path.exists(t): continue
    o, te_ = np.load(f).ravel(), np.load(t).ravel()
    if len(o) != len(y) or len(te_) != len(test) or np.std(o) == 0: continue
    name = ("k3_" if f.startswith(OOF) else "in_") + os.path.basename(f)[:-8]
    pairs[name] = (o, te_)
board = pd.Series({n: roc_auc_score(y, o) for n, (o, _) in pairs.items()}).sort_values(ascending=False)
board.to_csv(f"{WORK}/cv_leaderboard.csv"); print(board.round(5).to_string())
keep = [n for n in board.index if 0.90 <= board[n] <= 0.956]

L = lambda v: np.clip(logit(np.clip(v, 1e-15, 1 - 1e-15)), -30, 30)
Xo = np.column_stack([L(pairs[n][0]) for n in keep]); Xt_ = np.column_stack([L(pairs[n][1]) for n in keep])
mu, sd = Xo.mean(0), Xo.std(0) + 1e-9; Xo, Xt_ = (Xo - mu) / sd, (Xt_ - mu) / sd
nested, test_lr = np.zeros(len(y)), np.zeros(len(test))
for k in range(5):
    tr, va = fold_ids != k, fold_ids == k
    m = LogisticRegression(C=0.05, max_iter=5000).fit(Xo[tr], y[tr])
    nested[va] = m.decision_function(Xo[va]); test_lr += m.decision_function(Xt_) / 5
R = np.column_stack([rankdata(pairs[n][0]) / len(y) for n in keep]); Rt = np.column_stack([rankdata(pairs[n][1]) / len(test) for n in keep])
def hill(Rm, yv, iters=80):
    c = np.zeros(Rm.shape[1]); j = int(np.argmax([roc_auc_score(yv, Rm[:, i]) for i in range(Rm.shape[1])])); c[j] = 1
    cur, best = Rm[:, j].copy(), roc_auc_score(yv, Rm[:, j])
    for _ in range(iters):
        n = c.sum(); sc = [roc_auc_score(yv, (cur * n + Rm[:, i]) / (n + 1)) for i in range(Rm.shape[1])]; j = int(np.argmax(sc))
        if sc[j] - best < 1e-6: break
        cur = (cur * n + Rm[:, j]) / (n + 1); c[j] += 1; best = sc[j]
    return c / c.sum()
nested_hc = np.zeros(len(y))
for k in range(5):
    tr, va = fold_ids != k, fold_ids == k; nested_hc[va] = R[va] @ hill(R[tr], y[tr])
w = hill(R, y)
summary = {"members": len(keep), "best_single": [board.index[0], float(board.iloc[0])],
           "lr_stack_nested": roc_auc_score(y, nested), "hillclimb_nested": roc_auc_score(y, nested_hc),
           "blend_nested": roc_auc_score(y, rankdata(nested) + rankdata(nested_hc)),
           "hc_weights": {n: round(float(x), 4) for n, x in zip(keep, w) if x > 0}}
json.dump(summary, open(f"{WORK}/stack_summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))
ids = test.id.values; N = len(test)
pd.DataFrame({"id": ids, "is_fraud": rankdata(test_lr) / N}).to_csv(f"{WORK}/submission_lr_stack.csv", index=False)
pd.DataFrame({"id": ids, "is_fraud": Rt @ w}).to_csv(f"{WORK}/submission_hillclimb.csv", index=False)
pd.DataFrame({"id": ids, "is_fraud": (rankdata(test_lr) + rankdata(Rt @ w)) / (2 * N)}).to_csv(f"{WORK}/submission_blend.csv", index=False)
best = board.index[0]
pd.DataFrame({"id": ids, "is_fraud": pairs[best][1]}).to_csv(f"{WORK}/submission_best_single.csv", index=False)
print("written:", sorted(f for f in os.listdir(WORK) if f.startswith("submission")))
