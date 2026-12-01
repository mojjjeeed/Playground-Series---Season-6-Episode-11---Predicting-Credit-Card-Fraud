# %% [markdown]
# # S6E11 · K11 · Feature Lab + Model Zoo + Stack (own models only)
#
# **Goal:** the best *cross-validated* fraud ranking we can build ourselves. No public prediction files, no public OOF banks.
#
# **What the EDA says (and what this notebook does about it)**
#
# | finding | consequence here |
# |---|---|
# | Rows were written by a GPT-2: label first, then every field token by token given the label (T≈0.7) | every value, digit and BPE token is a category with its own fraud rate → **92 target-encoded keys** |
# | The log-odds are close to additive over fields, plus a few interactions | an additive **GLM** first, then trees / nets that **start from the GLM's logit** and fit only its residual |
# | Train and test are the same distribution (adversarial AUC 0.500), no duplicates, row order is noise | plain stratified 5-fold CV is trustworthy; every model uses the same `StratifiedKFold(5, shuffle=True, random_state=42)` |
# | 60% of the AUC loss comes from the 10% hardest frauds: "quiet" rows with no flag, no CVV retry, authenticated | the remaining signal is in weak per-token evidence → many small, different readers of the same row, stacked |
# | One public score (60k rows) has sd ≈ 0.003; the gap between two near-identical files has sd ≈ 0.0001 | decisions are made on the 700k out-of-fold rows, never on the public board |
#
# **Model zoo** (each member: 5 folds out of fold + test; cheap members are also refitted on all rows for the test side)
#
# | family | members | device |
# |---|---|---|
# | additive GLM on encoding logits + token rates pooled across fields | 3 encoding seeds | CPU |
# | trees boosted from the GLM's logit | LightGBM 4 leaves ×3 seeds, XGBoost depth 2 ×3, CatBoost depth 3 ×2, raw-view LightGBM | CPU / GPU |
# | plain shallow trees | LightGBM / XGBoost on encodings, LightGBM / XGBoost on the raw view | CPU / GPU |
# | residual MLPs (output added to the GLM's logit) | 512-512 ×5 seeds, 128-128 ×5 seeds | GPU |
# | tabular deep learning | RealMLP, TabM (pytabkit) | GPU |
# | tabular foundation models | TabICL, TabPFN (in-context, on the top-20% risk region with every fraud in the context) | GPU |
# | language model (optional input) | our own GPT-2 "Storyteller" fold models from the TPU notebook | attached output |
#
# **Stack:** one L2 logistic regression on the members' rank-logits, scored by nested CV (fitted on 4 folds of the OOF
# matrix, scored on the 5th).
#
# Settings: GPU T4 ×2, Internet on. Attach the competition data, `uditjain13/credit-card-fraud-detection-2026`, and (optional) the output
# of our GPT-2 TPU notebook. `CFG["SMOKE"] = True` runs every code path on a small sample in a few minutes.

# %%
import importlib.util, subprocess, sys

def ensure(mod, pip_name):
    # find_spec does not import the package: torch must not be loaded before lightgbm (two OpenMP runtimes clash on some builds)
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=False)

for mod, pkg in (("tokenizers", "tokenizers"), ("pytabkit", "pytabkit"), ("tabicl", "tabicl")):
    ensure(mod, pkg)

# %%
import os, json, time, glob, gc, hashlib, threading, warnings, traceback, urllib.request
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import lightgbm as lgb                       # before torch: two OpenMP runtimes otherwise clash on some builds
import xgboost as xgb
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

CFG = dict(
    SMOKE=False,                 # small sample, few trees / epochs: tests every code path in minutes
    BUDGET_H=10.0,               # no new model fold starts after this many hours (Kaggle kills the session at 12 h)
    TE_SEEDS=[0, 1, 2],          # inner-split seeds of the target encodings = the bag of every GLM-based member
    MLP_SEEDS=[0, 1, 2, 3, 4],
    ONLY=[], SKIP=[],            # member-name prefixes to run exclusively / to leave out
    TFM_REGION=0.20,             # foundation models read only the top 20% of rows by GLM risk (92% of all frauds)
    TFM_LEGIT=30000,             # legit rows in their context (+ every fraud of the region)
    TFM_EST=2,
    STACK_C=[0.01, 0.1, 1.0],
    EDA=True,
)
if os.environ.get("K11_CFG"):
    CFG.update(json.loads(os.environ["K11_CFG"]))
IN = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
TMP = os.environ.get("K11_TMP", "/tmp/k11")
OOF, EXTRA, CK = f"{WORK}/oof", f"{WORK}/extra", f"{WORK}/ckpt"
for d in (OOF, EXTRA, CK, TMP):
    os.makedirs(d, exist_ok=True)
T0 = time.time()
N_GPU = torch.cuda.device_count()
N_CPU = os.cpu_count()
if N_GPU == 0:
    torch.set_num_threads(1)     # CPU-only test machines: torch's OpenMP pool next to lightgbm's can crash (macOS)
_LOG = open(f"{WORK}/zoo_log.txt", "a")
_LOG_LOCK = threading.Lock()


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    line = f"[{hours():5.2f}h] " + " ".join(str(x) for x in a)
    with _LOG_LOCK:
        print(line, flush=True)
        _LOG.write(line + "\n")
        _LOG.flush()


for secret in ("HF_TOKEN", "TABPFN_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ[secret] = UserSecretsClient().get_secret(secret)
    except Exception:
        pass
log("config", CFG)
log(f"GPUs {N_GPU} {[torch.cuda.get_device_name(i) for i in range(N_GPU)]} | CPUs {N_CPU} | HF_TOKEN {'set' if os.environ.get('HF_TOKEN') else 'not set'}"
    f" | lightgbm {lgb.__version__} xgboost {xgb.__version__} torch {torch.__version__}")

# %% [markdown]
# ## 1. Feature lab (library)
# Keys, cross-fitted target encodings, token rates pooled across fields, the additive GLM, and the model inputs.

# %%
# @@ZOO_LIB@@ (tools/make_k11.py pastes src/zoo_lib.py here)
from zoo_lib import *  # noqa: F401,F403

# %% [markdown]
# ## 2. Data, folds, keys

# %%
def find_competition():
    for p in sorted(glob.glob(f"{IN}/**/train.csv", recursive=True)):
        d = os.path.dirname(p)
        if os.path.exists(f"{d}/test.csv") and os.path.exists(f"{d}/sample_submission.csv"):
            return d
    raise FileNotFoundError("competition data not attached")


def find_original():
    for p in sorted(glob.glob(f"{IN}/**/*.csv", recursive=True)):
        with open(p) as fh:
            if "transaction_id" in fh.readline():
                return p
    return None


def load_tokenizer():
    """GPT-2's BPE vocabulary (the generator's tokenizer); the token keys are skipped if it cannot be fetched."""
    from tokenizers import Tokenizer
    for p in sorted(glob.glob(f"{IN}/**/*tokenizer.json", recursive=True)) + sorted(glob.glob(f"{TMP}/tokenizer.json")):
        try:
            return Tokenizer.from_file(p)
        except Exception:
            pass
    try:
        urllib.request.urlretrieve("https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json", f"{TMP}/tokenizer.json")
        return Tokenizer.from_file(f"{TMP}/tokenizer.json")
    except Exception as e:
        log(f"GPT-2 tokenizer unavailable ({type(e).__name__}): token keys skipped")
        return None


DATA = find_competition()
train = pd.read_csv(f"{DATA}/train.csv")
test = pd.read_csv(f"{DATA}/test.csv")
orig_path = find_original()
orig = pd.read_csv(orig_path) if orig_path else None
if CFG["SMOKE"]:
    keep = np.sort(np.random.default_rng(0).choice(len(train), 30000, replace=False))
    train, test = train.iloc[keep].reset_index(drop=True), test.iloc[:8000].reset_index(drop=True)
    CFG.update(TE_SEEDS=CFG["TE_SEEDS"][:1], MLP_SEEDS=CFG["MLP_SEEDS"][:1], TFM_LEGIT=1500, TFM_REGION=0.3)
N_TREES, ES = (300, 40) if CFG["SMOKE"] else (20000, 300)
lab = Lab(train, test, load_tokenizer(), log=log)
y, NTR, NTE, NF = lab.y, lab.ntr, lab.nte, len(lab.FOLDS)
if not CFG["SMOKE"]:      # the exact split of every other own model (K3 / K9 / K10)
    assert hashlib.md5(lab.fold_id.astype(np.int64).tobytes()).hexdigest() == "8d15125606b4d0558f5e1757e4443695", "fold mismatch"
log(f"train {train.shape} test {test.shape} | fraud rate {y.mean():.4%} ({y.sum()} frauds) | folds {np.bincount(lab.fold_id)}"
    f" | keys {len(lab.KNAMES)} ({lab.NBASE} per-field + {len(lab.KNAMES) - lab.NBASE} joint)")
lab.joint_table.round(1)

# %% [markdown]
# ## 3. EDA digest: the four facts the pipeline is built on

# %%
if CFG["EDA"]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (a) integrity
    h_tr = pd.util.hash_pandas_object(train[FEATS].astype(str), index=False).to_numpy()
    h_te = pd.util.hash_pandas_object(test[FEATS].astype(str), index=False).to_numpy()
    print(f"(a) missing values: {int(train[FEATS].isna().sum().sum() + test[FEATS].isna().sum().sum())} | duplicate feature rows in train:"
          f" {int(pd.Series(h_tr).duplicated().sum())} | test rows identical to a train row: {int(np.isin(h_te, h_tr).sum())}"
          f" | AUC of the row id alone: {roc_auc_score(y, train['id']):.4f}")
    print(f"    expected frauds in the public 20% of test: ~{0.2 * NTE * y.mean():.0f}, in the private 80%: ~{0.8 * NTE * y.mean():.0f}")

    # (b) the generator's handwriting: the first decimal digit carries the label, the same way in every 2-decimal column
    fd = pd.DataFrame({c: 100 * pd.Series(y).groupby((np.rint(train[c].to_numpy() * 100).astype(np.int64) % 100) // 10).mean() for c in POOL2})
    print("\n(b) fraud rate (%) by FIRST DECIMAL DIGIT; a physical quantity should not care, a token-by-token writer does:")
    print(fd.round(2).T.to_string())
    print(f"    correlation of the digit effect between columns: {fd.corr().values[np.triu_indices(4, 1)].round(2)}")

    # (c) label first at temperature ~0.7: the original's class-conditional frequencies, sharpened by 1/T, predict the competition's rates
    if orig is not None:
        yo, pi = orig[TARGET].astype(int).to_numpy(), y.mean()
        def label_first_rate(c, T, a=0.5):
            vals = sorted(set(orig[c]) | set(train[c]))
            p = []
            for k in (1, 0):
                n = orig.loc[yo == k, c].value_counts().reindex(vals, fill_value=0) + a
                q = (n / n.sum()) ** (1 / T)
                p.append(q / q.sum())
            return pi * p[0] / (pi * p[0] + (1 - pi) * p[1])
        c = "cvv_retry_count"
        print("\n(c) label first, then the field given the label, sampled at T=0.7:")
        print(pd.DataFrame({"rate in the original": pd.Series(yo).groupby(orig[c].to_numpy()).mean(), "predicted (label first, T=0.7)": label_first_rate(c, 0.7),
                            "rate in the competition": pd.Series(y).groupby(train[c].to_numpy()).mean(),
                            "competition rows": pd.Series(y).groupby(train[c].to_numpy()).size()}).round(4).to_string())

    # (d) every exact value is a category: single-column AUC of the raw number vs of its cross-fitted fraud rate
    vcols = [lab.KNAMES.index(f"v_{c}") for c in FEATS]
    te_oof = np.zeros((NTR, len(vcols)), np.float32)
    for a, b in lab.FOLDS:
        te_oof[b] = lab.encode(a, [b], cols=vcols)[1][0]
    rows = []
    for j, c in enumerate(FEATS):
        raw = roc_auc_score(y, train[c].astype(float)) if c not in CATS else np.nan
        rows.append({"column": c, "AUC raw order": max(raw, 1 - raw) if raw == raw else np.nan, "AUC per-value fraud rate": roc_auc_score(y, te_oof[:, j]),
                     "distinct values": int(train[c].nunique())})
    sig = pd.DataFrame(rows).sort_values("AUC per-value fraud rate", ascending=False)
    print("\n(d) single-column signal:")
    print(sig.round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    for c in POOL2:
        ax[0].plot(fd.index, fd[c], marker="o", label=c)
    ax[0].axhline(100 * y.mean(), color="k", lw=0.8, ls="--")
    ax[0].set_title("Fraud rate by first decimal digit"); ax[0].set_xlabel("first decimal digit"); ax[0].set_ylabel("fraud %"); ax[0].legend(fontsize=8)
    s2 = sig.dropna().head(13)
    ax[1].barh(s2["column"], s2["AUC per-value fraud rate"] - 0.5, color="#2f6f9f", label="per-value fraud rate")
    ax[1].barh(s2["column"], s2["AUC raw order"] - 0.5, color="#f0a35e", height=0.4, label="raw order")
    ax[1].invert_yaxis(); ax[1].set_title("Single-column AUC − 0.5"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{WORK}/eda_digest.png", dpi=110); plt.close(fig)
    del te_oof

# %% [markdown]
# ## 4. Model zoo
# `PACKS.get(fold, seed)` returns one fold's cross-fitted encodings and GLM logits (fold `"all"` = every training row, for the
# refit). A member is a pair of functions: `fold(k, dev)` → held-out and test logits, and optionally `all(iters, dev)` → test logits
# of a refit on all rows with 1.25× the folds' mean number of iterations.

# %%
class Packs:
    """Encodings + GLM logits per (fold, encoding seed): computed once, kept on disk, a few in memory."""

    def __init__(self, cap=3):
        self.mem, self.order, self.cap = {}, [], cap
        self.lock, self.klocks = threading.Lock(), {}

    @staticmethod
    def rows(f):
        if f == "all":
            return np.arange(NTR), [lab.TEST]
        a, b = lab.FOLDS[f]
        return a, [b, lab.TEST]

    def get(self, f, s):
        key = (f, s)
        with self.lock:
            if key in self.mem:
                return self.mem[key]
            kl = self.klocks.setdefault(key, threading.Lock())
        with kl:
            with self.lock:
                if key in self.mem:
                    return self.mem[key]
            path = f"{TMP}/pack_{f}_{s}.npz"
            if os.path.exists(path):
                z = np.load(path)
                n = len([k for k in z.files if k.startswith("Eo")])
                pk = dict(Ea=z["Ea"], za=z["za"], Eo=[z[f"Eo{i}"] for i in range(n)], zo=[z[f"zo{i}"] for i in range(n)])
            else:
                t = time.time()
                a, others = self.rows(f)
                pk = lab.pack(a, others, seed=s)
                np.savez(path, Ea=pk["Ea"], za=pk["za"], **{f"Eo{i}": E for i, E in enumerate(pk["Eo"])}, **{f"zo{i}": v for i, v in enumerate(pk["zo"])})
                if f != "all":
                    log(f"pack fold {f} seed {s}: GLM AUC {roc_auc_score(y[lab.FOLDS[f][1]], pk['zo'][0]):.6f} ({time.time() - t:.0f}s)")
            with self.lock:
                self.mem[key] = pk
                self.order.append(key)
                while len(self.order) > self.cap:
                    self.mem.pop(self.order.pop(0), None)
            return pk


PACKS = Packs()
LGB_P = dict(objective="binary", metric="auc", num_leaves=4, min_child_samples=100, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.5,
             lambda_l2=1.0, max_bin=255, verbose=-1, num_threads=N_CPU)
XGB_P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
             reg_lambda=1.0, max_bin=256)


def tree_data(f, s, view, from_glm):
    """(rows a, [other rows], Xa, [Xo], za, [zo]) for fold f; z is None when the member does not start from the GLM."""
    pk = PACKS.get(f, s)
    a, others = Packs.rows(f)
    Xa = lab.view(view, a, pk["Ea"])
    Xo = [lab.view(view, o, E) for o, E in zip(others, pk["Eo"])]
    return a, others, Xa, Xo, (pk["za"] if from_glm else None), (pk["zo"] if from_glm else [None] * len(others))


def add(z, raw):
    return raw if z is None else raw + z


def m_glm(s):
    def fold(k, dev):
        pk = PACKS.get(k, s)
        return dict(va=pk["zo"][0], te=pk["zo"][1], it=0)

    def all_(its, dev):
        return dict(te=PACKS.get("all", s)["zo"][0])
    return dict(name=f"glm_s{s}", kind="cpu", fold=fold, all=all_)


def m_lgb(name, s, view, from_glm, lr, seed):
    """4-leaf LightGBM; with from_glm its trees start at the GLM's logit (init_score) and fit only what the additive model misses."""
    P = {**LGB_P, "learning_rate": lr, "seed": seed}

    def fold(k, dev):
        a, (b, t), Xa, (Xb, Xt), za, (zb, zt) = tree_data(k, s, view, from_glm)
        dtr = lgb.Dataset(Xa, y[a], init_score=za, categorical_feature=lab.CAT_IDX, free_raw_data=False)
        dva = lgb.Dataset(Xb, y[b], init_score=zb, reference=dtr)
        bst = lgb.train(P, dtr, N_TREES, valid_sets=[dva], callbacks=[lgb.early_stopping(ES, verbose=False)])
        it = bst.best_iteration
        return dict(va=add(zb, bst.predict(Xb, raw_score=True, num_iteration=it)), te=add(zt, bst.predict(Xt, raw_score=True, num_iteration=it)), it=it)

    def all_(its, dev):
        a, (t,), Xa, (Xt,), za, (zt,) = tree_data("all", s, view, from_glm)
        bst = lgb.train(P, lgb.Dataset(Xa, y[a], init_score=za, categorical_feature=lab.CAT_IDX), int(round(np.mean(its) * 1.25)))
        return dict(te=add(zt, bst.predict(Xt, raw_score=True)))
    return dict(name=name, kind="cpu", fold=fold, all=all_)


def m_xgb(name, s, view, from_glm, lr, seed, depth=2):
    def P(dev):
        return {**XGB_P, "learning_rate": lr, "seed": seed, "max_depth": depth, "device": dev if dev.startswith("cuda") else "cpu",
                "nthread": N_CPU if not dev.startswith("cuda") else 2}

    def fold(k, dev):
        a, (b, t), Xa, (Xb, Xt), za, (zb, zt) = tree_data(k, s, view, from_glm)
        dtr, dva, dte = xgb.DMatrix(Xa, y[a], base_margin=za), xgb.DMatrix(Xb, y[b], base_margin=zb), xgb.DMatrix(Xt, base_margin=zt)
        bst = xgb.train(P(dev), dtr, N_TREES, evals=[(dva, "va")], early_stopping_rounds=ES, verbose_eval=False)
        r = (0, bst.best_iteration + 1)
        return dict(va=bst.predict(dva, output_margin=True, iteration_range=r), te=bst.predict(dte, output_margin=True, iteration_range=r), it=r[1])

    def all_(its, dev):
        a, (t,), Xa, (Xt,), za, (zt,) = tree_data("all", s, view, from_glm)
        bst = xgb.train(P(dev), xgb.DMatrix(Xa, y[a], base_margin=za), int(round(np.mean(its) * 1.25)))
        return dict(te=bst.predict(xgb.DMatrix(Xt, base_margin=zt), output_margin=True))
    return dict(name=name, kind="gpu", fold=fold, all=all_)


def m_cat(name, s, view, lr, seed, depth=3):
    """CatBoost started from the GLM's logit (Pool baseline). predict() does not add a baseline, so it is added by hand."""
    def make(dev, n, es):
        from catboost import CatBoostClassifier
        gpu = dev.startswith("cuda")
        kw = dict(task_type="GPU", devices=dev.split(":")[-1], border_count=128) if gpu else dict(task_type="CPU", thread_count=N_CPU, border_count=128)
        if es:
            kw.update(od_type="Iter", od_wait=ES, eval_metric="AUC")
        return CatBoostClassifier(iterations=n, learning_rate=lr, depth=depth, l2_leaf_reg=5.0, random_seed=seed, verbose=False, allow_writing_files=False, **kw)

    def fold(k, dev):
        from catboost import Pool
        a, (b, t), Xa, (Xb, Xt), za, (zb, zt) = tree_data(k, s, view, True)
        m = make(dev, N_TREES, True)
        m.fit(Pool(Xa, y[a], baseline=za), eval_set=Pool(Xb, y[b], baseline=zb))
        it = (m.get_best_iteration() or 0) + 1
        return dict(va=zb + m.predict(Xb, prediction_type="RawFormulaVal"), te=zt + m.predict(Xt, prediction_type="RawFormulaVal"), it=it)

    def all_(its, dev):
        from catboost import Pool
        a, (t,), Xa, (Xt,), za, (zt,) = tree_data("all", s, view, True)
        m = make(dev, int(round(np.mean(its) * 1.25)), False)
        m.fit(Pool(Xa, y[a], baseline=za))
        return dict(te=zt + m.predict(Xt, prediction_type="RawFormulaVal"))
    return dict(name=name, kind="gpu", fold=fold, all=all_)


# ---------------------------------------------------------------- residual MLP: f(x) added to the GLM's logit
NUM_IDX = [i for i in range(lab.RAWV.shape[1]) if i not in lab.CAT_IDX]


def mlp_view(idx, E):
    num = lab.RAWV[idx][:, NUM_IDX]
    return np.hstack([np.sign(num) * np.log1p(np.abs(num)), lab.BASE[idx], logit(E), np.log1p(lab.KCNT[idx])]).astype(np.float32)


def train_resmlp(Xa, ya, za, evals, dev, width, drop, lr, seed, epochs=None, max_epochs=12, patience=2, bs=1024, wd=1e-5):
    """evals: list of (X, z); the first one has labels `yb` attached as evals[0][2] when epochs is None (early stopping on its AUC).
    Returns ([logits for each eval], epochs used). The last layer starts at zero: training starts exactly at the GLM."""
    g = torch.Generator().manual_seed(seed)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    T = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)   # noqa: E731
    A, ZA, YA = T(Xa), torch.tensor(za, dtype=torch.float32, device=dev), torch.tensor(ya, dtype=torch.float32, device=dev)
    EV = [(T(e[0]), torch.tensor(e[1], dtype=torch.float32, device=dev)) for e in evals]
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], width), torch.nn.SiLU(), torch.nn.Dropout(drop),
                              torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Dropout(drop), torch.nn.Linear(width, 1))
    for m in net:
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=(1.0 / m.in_features) ** 0.5, generator=g)
            torch.nn.init.zeros_(m.bias)
    torch.nn.init.zeros_(net[-1].weight)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

    def predict(i):
        net.eval()
        X, Zv = EV[i]
        with torch.no_grad():
            return torch.cat([Zv[j:j + 65536] + net(X[j:j + 65536]).squeeze(1) for j in range(0, len(X), 65536)]).float().cpu().numpy()

    best, state, used, bad = -1.0, None, 0, 0
    for ep in range(epochs or max_epochs):
        net.train()
        perm = torch.randperm(len(A), generator=g).to(dev)
        for i in range(0, len(A) - bs + 1, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy_with_logits(ZA[idx] + net(A[idx]).squeeze(1), YA[idx]).backward()
            opt.step()
        if epochs is None:
            sc = roc_auc_score(evals[0][2], predict(0))
            if sc > best + 1e-6:
                best, used, bad = sc, ep + 1, 0
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if epochs is None:
        net.load_state_dict(state)
    out = [predict(i) for i in range(len(EV))]
    del A, ZA, YA, EV, net, opt
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    return out, (used if epochs is None else epochs)


def m_resmlp(name, s, width, drop, lr, seed):
    kw = dict(width=width, drop=drop, lr=lr, seed=seed, max_epochs=2 if CFG["SMOKE"] else 12)

    def fold(k, dev):
        pk = PACKS.get(k, s)
        a, (b, t) = Packs.rows(k)
        (pv, pt), ep = train_resmlp(mlp_view(a, pk["Ea"]), y[a], pk["za"], [(mlp_view(b, pk["Eo"][0]), pk["zo"][0], y[b]), (mlp_view(t, pk["Eo"][1]), pk["zo"][1])], dev, **kw)
        return dict(va=pv, te=pt, it=ep)

    def all_(its, dev):
        pk = PACKS.get("all", s)
        a, (t,) = Packs.rows("all")
        (pt,), _ = train_resmlp(mlp_view(a, pk["Ea"]), y[a], pk["za"], [(mlp_view(t, pk["Eo"][0]), pk["zo"][0])], dev, epochs=max(1, int(round(np.mean(its)))), **kw)
        return dict(te=pt)
    return dict(name=name, kind="gpu", fold=fold, all=all_)


# ---------------------------------------------------------------- RealMLP / TabM (pytabkit) on encodings + the GLM logit
TE_COLS = lab.RAW_COLS + [f"te_{n}" for n in lab.KNAMES[:lab.NBASE]] + [f"cnt_{n}" for n in lab.KNAMES[:lab.NBASE]] + ["glm_logit"]


def te_frame(idx, E, z):
    X = np.hstack([lab.view("te", idx, E), z[:, None].astype(np.float32)])
    df = pd.DataFrame(X, columns=TE_COLS)
    return df.astype({c: "int32" for c in CATS}).astype({c: "category" for c in CATS})


def m_pytabkit(name, cls_name, s, seed, **kw):
    def fold(k, dev):
        import pytabkit
        pk = PACKS.get(k, s)
        a, (b, t) = Packs.rows(k)
        Xa, Xb, Xt = te_frame(a, pk["Ea"], pk["za"]), te_frame(b, pk["Eo"][0], pk["zo"][0]), te_frame(t, pk["Eo"][1], pk["zo"][1])
        if CFG["SMOKE"]:
            kw["n_epochs"] = 2
        local = {"n_threads": 1} if N_GPU == 0 else {}          # CPU-only test machines: see torch.set_num_threads above
        m = getattr(pytabkit, cls_name)(device=dev, random_state=seed, val_metric_name="1-auc_ovr", verbosity=0, **local, **kw)
        m.fit(Xa, y[a], Xb, y[b], cat_col_names=CATS)
        return dict(va=logit(m.predict_proba(Xb)[:, 1], 1e-7), te=logit(m.predict_proba(Xt)[:, 1], 1e-7), it=0)
    return dict(name=name, kind="gpu", fold=fold)


# ---------------------------------------------------------------- tabular foundation models, in context, on the risk region
V_IDX = [lab.KNAMES.index(n) for n in lab.KNAMES[:lab.NBASE] if n.startswith(("v_", "cents_", "int_"))]


def tfm_view(idx, E, z):
    return np.hstack([z[:, None], lab.RAWV[idx], logit(E[:, V_IDX])]).astype(np.float32)


def make_tfm(kind, dev, seed):
    if kind == "tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(device=dev, n_estimators=CFG["TFM_EST"], random_state=seed)
    from tabpfn import TabPFNClassifier
    try:                                                                  # TabPFN-3.5 (needs the licence token)
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, device=dev, n_estimators=CFG["TFM_EST"], random_state=seed,
                                                           ignore_pretraining_limits=True)
    except Exception:
        return TabPFNClassifier(device=dev, n_estimators=CFG["TFM_EST"], random_state=seed, ignore_pretraining_limits=True)


def m_tfm(name, kind, s, seed):
    """A cascade: an in-context model cannot hold 560k rows, and 80% of them are easy. So it reads only the rows the GLM puts in the
    top TFM_REGION by risk; its context is every fraud of that region plus a sample of its legit rows. Outside the region the
    member keeps the GLM's logit; inside, the model's logit is shifted by log(sampled legit / all legit) to undo the sampling."""
    def fold(k, dev):
        pk = PACKS.get(k, s)
        a, (b, t) = Packs.rows(k)
        za, (zb, zt) = pk["za"], pk["zo"]
        thr = np.quantile(za, 1 - CFG["TFM_REGION"])
        reg = za >= thr
        pos, neg = np.flatnonzero(reg & (y[a] == 1)), np.flatnonzero(reg & (y[a] == 0))
        sub = np.random.default_rng(1000 * seed + k).choice(neg, min(CFG["TFM_LEGIT"], len(neg)), replace=False)
        ctx = np.sort(np.r_[pos, sub])
        clf = make_tfm(kind, dev, seed)
        clf.fit(tfm_view(a[ctx], pk["Ea"][ctx], za[ctx]), y[a][ctx])
        shift = float(np.log(len(sub) / len(neg)))

        def score(idx, E, z):
            out, r = z.astype(np.float64).copy(), np.flatnonzero(z >= thr)
            Q, parts, i, ch = tfm_view(idx[r], E[r], z[r]), [], 0, 4000
            while i < len(Q):
                try:
                    parts.append(clf.predict_proba(Q[i:i + ch])[:, 1])
                    i += ch
                except Exception as e:
                    if "out of memory" not in str(e).lower() or ch <= 250:
                        raise
                    torch.cuda.empty_cache()
                    ch //= 2
            out[r] = logit(np.concatenate(parts), 1e-7) + shift
            return out
        res = dict(va=score(b, pk["Eo"][0], zb), te=score(t, pk["Eo"][1], zt), it=len(ctx))
        del clf
        return res
    return dict(name=name, kind="gpu", fold=fold)

# %% [markdown]
# ### The jobs, by worker and priority

# %%
S = CFG["TE_SEEDS"]
JOBS = [m_glm(s) for s in S]
for i, s in enumerate(S):                     # the strongest family first: trees from the GLM's logit
    JOBS.append(m_lgb(f"gb_lgb_s{s}", s, "joint", True, 0.02, [42, 137, 2026, 7, 99][i % 5]))
    JOBS.append(m_xgb(f"gb_xgb_s{s}", s, "joint", True, 0.02, [42, 137, 2026, 7, 99][i % 5]))
    if i == 0:
        JOBS.append(m_lgb("lgb_te_s0", s, "te", False, 0.03, 42))
        JOBS.append(m_xgb("xgb_te_s0", s, "te", False, 0.03, 42))
        JOBS.append(m_lgb("gb_raw_s0", s, "raw", True, 0.02, 42))
        JOBS.append(m_lgb("lgb_raw", s, "raw", False, 0.03, 42))
        JOBS.append(m_xgb("xgb_raw", s, "raw", False, 0.03, 42, depth=3))
    if i < 2:
        JOBS.append(m_cat(f"gb_cat_s{s}", s, "joint", 0.03, 42 + i))
for i, seed in enumerate(CFG["MLP_SEEDS"]):
    JOBS.append(m_resmlp(f"resmlp_w512_s{seed}", S[i % len(S)], 512, 0.4, 2e-4, seed))
    JOBS.append(m_resmlp(f"resmlp_w128_s{seed}", S[i % len(S)], 128, 0.3, 3e-4, seed))
JOBS.append(m_tfm("tabicl_casc", "tabicl", S[0], 0))
JOBS.append(m_pytabkit("tabm_te", "TabM_D_Classifier", S[0], 0, n_epochs=16, batch_size=2048))
JOBS.append(m_pytabkit("realmlp_te", "RealMLP_TD_Classifier", S[0], 0, n_epochs=48, batch_size=1024))
if os.environ.get("HF_TOKEN") or os.environ.get("TABPFN_TOKEN"):
    JOBS.append(m_tfm("tabpfn_casc", "tabpfn", S[0], 0))
else:
    log("no HF_TOKEN / TABPFN_TOKEN secret attached: TabPFN skipped (TabICL runs without one)")
if CFG["ONLY"]:
    JOBS = [j for j in JOBS if j["name"].startswith(tuple(CFG["ONLY"]))]
JOBS = [j for j in JOBS if not (CFG["SKIP"] and j["name"].startswith(tuple(CFG["SKIP"])))]
# two GPUs: the second one takes the neural nets and the foundation models
GPU_OF = {j["name"]: (1 if N_GPU > 1 and j["name"].startswith(("resmlp", "tabm", "realmlp", "tabpfn")) else 0) for j in JOBS if j["kind"] == "gpu"}
log(f"{len(JOBS)} members:", [j["name"] for j in JOBS])

# %% [markdown]
# ### Runner: one CPU worker and one worker per GPU, a checkpoint per member × fold, a time budget

# %%
def run_member(m, dev):
    name = m["name"]
    if os.path.exists(f"{OOF}/{name}_oof.npy"):
        return
    for k in range(NF):
        ck = f"{CK}/{name}_f{k}.npz"
        if os.path.exists(ck):
            continue
        if hours() > CFG["BUDGET_H"]:
            log(f"{name}: time budget reached before fold {k}; member left out")
            return
        t = time.time()
        r = m["fold"](k, dev)
        np.savez(ck, va=np.asarray(r["va"], np.float32), te=np.asarray(r["te"], np.float32), it=r.get("it", 0))
        log(f"{name} @ {dev} fold {k}: AUC {roc_auc_score(y[lab.FOLDS[k][1]], r['va']):.6f} (it {r.get('it', 0)}, {time.time() - t:.0f}s)")
        del r
        gc.collect()
    parts = [np.load(f"{CK}/{name}_f{k}.npz") for k in range(NF)]
    oof, avg = np.zeros(NTR, np.float32), np.zeros(NTE, np.float64)
    for k, p in enumerate(parts):
        oof[lab.FOLDS[k][1]] = p["va"]
        avg += p["te"] / NF
    refit = None
    if m.get("all") is not None:
        ck = f"{CK}/{name}_all.npz"
        if not os.path.exists(ck) and hours() <= CFG["BUDGET_H"]:
            t = time.time()
            r = m["all"]([int(p["it"]) for p in parts], dev)
            np.savez(ck, te=np.asarray(r["te"], np.float32))
            log(f"{name} @ {dev} refit on all rows ({time.time() - t:.0f}s)")
        if os.path.exists(ck):
            refit = np.load(ck)["te"]
    np.save(f"{EXTRA}/{name}_testavg.npy", avg.astype(np.float32))
    if refit is not None:
        np.save(f"{EXTRA}/{name}_testrefit.npy", refit)
    np.save(f"{OOF}/{name}_test.npy", (refit if refit is not None else avg).astype(np.float32))   # test side: the refit when there is one
    np.save(f"{OOF}/{name}_oof.npy", oof)
    sp = "" if refit is None else f" | test: refit vs fold average spearman {pd.Series(refit).corr(pd.Series(avg), method='spearman'):.4f}"
    log(f"=== {name}: OOF AUC {roc_auc_score(y, oof):.6f}{sp}")


def worker(kind, gpu):
    dev = "cpu" if kind == "cpu" or N_GPU == 0 else f"cuda:{gpu}"
    for m in JOBS:
        if m["kind"] != kind or (kind == "gpu" and N_GPU > 0 and GPU_OF[m["name"]] != gpu):
            continue
        try:
            run_member(m, dev)
        except Exception as e:
            log(f"!!! {m['name']} on {dev} failed: {type(e).__name__}: {str(e)[:300]}")
            log(traceback.format_exc()[-1500:])
        gc.collect()


threads = [threading.Thread(target=worker, args=("cpu", 0))]
threads += [threading.Thread(target=worker, args=("gpu", i)) for i in range(max(N_GPU, 1))]
if N_GPU == 0:               # no GPU (local test): everything in the main thread, one member after the other
    worker("cpu", 0)
    worker("gpu", 0)
else:
    for th in threads:
        th.start()
    for th in threads:
        th.join()
log("all workers finished")

# %% [markdown]
# ## 5. Members, bags, and the nested stack

# %%
def rank_logit(v):
    return logit((rankdata(v) - 0.5) / len(v), 1e-9)


M = {}                                                   # name -> (oof logits, test logits)
# members trained in this session, then members of earlier own runs attached as inputs (a stack-only session trains nothing)
for p in sorted(glob.glob(f"{OOF}/*_oof.npy")) + sorted(glob.glob(f"{IN}/**/oof/*_oof.npy", recursive=True)):
    n, tp = os.path.basename(p)[:-8], p[:-8] + "_test.npy"
    if n in M or not os.path.exists(tp):
        continue
    o, t = np.load(p).astype(np.float64).ravel(), np.load(tp).astype(np.float64).ravel()
    if len(o) == NTR and len(t) == NTE and np.isfinite(o).all() and np.isfinite(t).all():
        M[n] = (o, t)
single = pd.Series({n: roc_auc_score(y, o) for n, (o, _) in M.items()}).sort_values(ascending=False)
print("single members (OOF AUC):"); print(single.round(6).to_string())

# seed bags: mean logit over the seeds of one recipe (steadier than any single seed)
BAG = {}
for n in M:
    base = n.rsplit("_s", 1)[0] if "_s" in n and n.rsplit("_s", 1)[1].isdigit() else n
    BAG.setdefault(base, []).append(n)
B = {b: (np.mean([M[n][0] for n in ns], 0), np.mean([M[n][1] for n in ns], 0)) for b, ns in BAG.items()}

# our own GPT-2 fold models (target first), if their output is attached: mean log-likelihood ratio over the scored field orders
lm_parts = {}
for p in glob.glob(f"{IN}/**/*_f[0-4]_oof_scores.npy", recursive=True):
    tag, k = os.path.basename(p).split("_f")[0], int(os.path.basename(p).split("_f")[1][0])
    lm_parts.setdefault(tag, {})[k] = p
for tag, parts in sorted(lm_parts.items()):
    if sorted(parts) != list(range(NF)) or CFG["SMOKE"]:
        continue
    o, t = np.zeros(NTR), np.zeros(NTE)
    for k, p in parts.items():
        idx = np.load(p.replace("_oof_scores.npy", "_val_idx.npy"))
        so, st = np.load(p).astype(np.float64), np.load(p.replace("_oof_scores", "_test_scores")).astype(np.float64)
        o[idx] = (so[..., 1] - so[..., 0]).mean(1)
        t += (st[..., 1] - st[..., 0]).mean(1) / NF
    B[f"lm_{tag}"] = (o, t)
board = pd.DataFrame({"OOF AUC": {b: roc_auc_score(y, o) for b, (o, _) in B.items()}, "seeds": {b: len(BAG.get(b, [0])) for b in B}}).sort_values("OOF AUC", ascending=False)
print("\nstack inputs (seed bags):"); print(board.round(6).to_string())
board.to_csv(f"{WORK}/zoo_board.csv")


def family(b):
    if b.startswith("lm_"): return "language model"
    if b.startswith("glm"): return "GLM"
    if b.startswith("gb_"): return "trees from the GLM"
    if b.startswith(("lgb_", "xgb_")): return "plain trees"
    if b.startswith(("tabicl", "tabpfn")): return "foundation models"
    return "neural nets"


from sklearn.linear_model import LogisticRegression


def nested(names, C):
    """Nested CV of the stacker: fitted on four folds of the out-of-fold matrix, scored on the fifth."""
    X = np.column_stack([rank_logit(B[n][0]) for n in names])
    out = np.zeros(NTR)
    for a, b in lab.FOLDS:
        out[b] = LogisticRegression(C=C, tol=1e-8, max_iter=300, solver="newton-cholesky").fit(X[a], y[a]).decision_function(X[b])
    return roc_auc_score(y, out), out


names = list(board.index)
cv = {C: nested(names, C) for C in CFG["STACK_C"]}
C_best = max(cv, key=lambda c: cv[c][0])
stack_auc, stack_oof = cv[C_best]
print("\nnested stack AUC by C:", {c: round(v[0], 6) for c, v in cv.items()}, "-> C =", C_best)
print(f"NESTED CV AUC of the stack: {stack_auc:.6f} | per fold {[round(roc_auc_score(y[b], stack_oof[b]), 6) for _, b in lab.FOLDS]}")
abl = []
for F in sorted({family(b) for b in names}):
    mem, rest = [b for b in names if family(b) == F], [b for b in names if family(b) != F]
    abl.append({"family": F, "bags": len(mem), "best single bag": board.loc[mem, "OOF AUC"].max(), "family alone": nested(mem, C_best)[0],
                "stack without it": nested(rest, C_best)[0] if rest else np.nan})
abl = pd.DataFrame(abl)
abl["worth in the stack (1e-4)"] = 1e4 * (stack_auc - abl["stack without it"])
print("\nwhat each family is worth:"); print(abl.sort_values("worth in the stack (1e-4)", ascending=False).round(6).to_string(index=False))

# %% [markdown]
# ## 6. Submission
# The stacker is refitted on every out-of-fold row and applied to the members' test columns (rank-logits on both sides, so a
# member's refit and its fold models are read on the same scale).

# %%
Xo = np.column_stack([rank_logit(B[n][0]) for n in names])
Xt = np.column_stack([rank_logit(B[n][1]) for n in names])
final = LogisticRegression(C=C_best, tol=1e-8, max_iter=300, solver="newton-cholesky").fit(Xo, y)
coef = pd.Series(final.coef_[0], index=names).sort_values(key=abs, ascending=False)
print("stack coefficients:"); print(coef.round(4).to_string())
pred = final.decision_function(Xt)
ids = test["id"].to_numpy()
pd.DataFrame({"id": ids, TARGET: (rankdata(pred) - 0.5) / NTE}).to_csv(f"{WORK}/submission.csv", index=False)
best = board.index[0]
pd.DataFrame({"id": ids, TARGET: (rankdata(B[best][1]) - 0.5) / NTE}).to_csv(f"{WORK}/submission_best_single.csv", index=False)
np.save(f"{WORK}/stack_oof.npy", stack_oof.astype(np.float32))
np.save(f"{WORK}/stack_test.npy", pred.astype(np.float32))
json.dump({"nested_cv_auc": stack_auc, "C": C_best, "members": len(M), "bags": len(names), "best_single": [best, float(board.iloc[0, 0])],
           "fold_auc": [float(roc_auc_score(y[b], stack_oof[b])) for _, b in lab.FOLDS], "coef": {k: float(v) for k, v in coef.items()},
           "families": abl.to_dict("records"), "hours": hours(), "smoke": CFG["SMOKE"]}, open(f"{WORK}/zoo_summary.json", "w"), indent=1, default=float)
log(f"done: {len(M)} members, {len(names)} bags, nested CV {stack_auc:.6f}, {hours():.2f} h")
