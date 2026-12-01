"""Feature-engineering probe: add candidate key groups (target-encoded per fold, leak-free) to the cached 96 digit/value
features and measure 4-leaf LightGBM CV against the baseline 0.95028.

Every key is computed row-wise from feature values only (no labels); target encoding happens inside each fold with
TargetEncoder's internal cross-fitting, exactly like the base features.
"""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.preprocessing import TargetEncoder
from transformers import GPT2TokenizerFast
from common import *
from digit_features import FLOATS

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
orig = load_original()
FE_DIR = "artifacts/digitfe"
COLS = pd.read_csv(f"{FE_DIR}/columns.csv").iloc[:, 0].tolist()
CAT_IDX = [COLS.index(c) for c in CAT]
raw_tr = pd.read_csv("train.csv", dtype=str); raw_te = pd.read_csv("test.csv", dtype=str)   # exact text as written
ALL = pd.concat([raw_tr.drop(columns=[TARGET]), raw_te], ignore_index=True)
N = len(raw_tr)

# ---------------------------------------------------------------- candidate key groups (row-wise, label-free)
tok = GPT2TokenizerFast.from_pretrained("gpt2")
groups = {}

def gpt2_tokens(series):
    uniq = series.unique(); ids = {v: tok.encode(" " + v) for v in uniq}
    t1 = series.map(lambda v: ids[v][0]); t2 = series.map(lambda v: ids[v][1] if len(ids[v]) > 1 else -1)
    nt = series.map(lambda v: len(ids[v]))
    return t1, t2, nt

g = {}
for c in FLOATS + ["customer_age", "card_age_months"]:
    t1, t2, nt = gpt2_tokens(ALL[c])
    g[f"tok1_{c}"] = t1; g[f"tok12_{c}"] = t1.astype(str) + "_" + t2.astype(str); g[f"ntok_{c}"] = nt
groups["A_gpt2_tokens"] = g

g = {}
for c in FLOATS:
    ov = orig[c].round(2).value_counts()
    v = ALL[c].astype(float).round(2)
    g[f"inorig_{c}"] = v.isin(ov.index).astype(int); g[f"origcnt_{c}"] = v.map(ov).fillna(0).astype(int)
g["n_invented"] = sum((1 - g[f"inorig_{c}"]) for c in FLOATS)
groups["B_copied_vs_invented"] = g

PAIRS = [("merchant_risk_score", "auth_method"), ("velocity_score", "cvv_retry_count"), ("merchant_risk_score", "is_new_merchant"),
         ("velocity_score", "txn_count_last_24h"), ("customer_age", "merchant_category"), ("cvv_retry_count", "auth_method"),
         ("merchant_category", "auth_method"), ("hours_since_last_txn", "txn_count_last_24h"), ("merchant_risk_score", "velocity_score"),
         ("customer_age", "auth_method")]
groups["C_pairs"] = {f"pair_{a}__{b}": ALL[a] + "|" + ALL[b] for a, b in PAIRS}

g = {}
for c in ["customer_age", "card_age_months", "txn_count_last_24h", "time_of_day_hour"]:
    v = ALL[c].astype(int); g[f"last_{c}"] = v % 10; g[f"tens_{c}"] = v // 10
groups["D_int_digits"] = g

# ---------------------------------------------------------------- per-fold TE of a group, appended to cached features
def te_group(gdict, k):
    tr, va = fold_ids != k, fold_ids == k
    idx_tr = np.where(tr)[0]; idx_va = np.where(va)[0]; idx_te = np.arange(N, len(ALL))
    out = [[], [], []]
    for name, s in gdict.items():
        a = s.astype(str).to_numpy().reshape(-1, 1)
        enc = TargetEncoder(target_type="binary", smooth=20.0, cv=5, shuffle=True, random_state=0)
        out[0].append(enc.fit_transform(a[idx_tr], y[idx_tr]).ravel())
        out[1].append(enc.transform(a[idx_va]).ravel()); out[2].append(enc.transform(a[idx_te]).ravel())
        if name.startswith(("inorig_", "origcnt_", "n_invented", "ntok_")):   # also give the raw value
            for j, ii in enumerate((idx_tr, idx_va, idx_te)): out[j].append(s.to_numpy()[ii].astype(float))
    return [np.column_stack(o).astype(np.float32) for o in out]

H10 = dict(n_estimators=1600, num_leaves=4, learning_rate=0.03, min_child_samples=100, reg_lambda=1.0,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbosity=-1, n_jobs=10, random_state=42)

def evaluate(label, group_names, save_as=None):
    oof = np.zeros(len(y)); pt = np.zeros(len(raw_te)); t = time.time()
    for k in range(N_FOLDS):
        tr, va = fold_ids != k, fold_ids == k
        Xf, Xv, Xt = (np.load(f"{FE_DIR}/fold{k}_{p}.npy") for p in ("fit", "val", "test"))
        for gn in group_names:
            ef, ev, et = te_group(groups[gn], k)
            Xf, Xv, Xt = np.hstack([Xf, ef]), np.hstack([Xv, ev]), np.hstack([Xt, et])
        m = lgb.LGBMClassifier(**H10).fit(Xf, y[tr], categorical_feature=CAT_IDX)
        oof[va] = m.predict_proba(Xv)[:, 1]; pt += m.predict_proba(Xt)[:, 1] / N_FOLDS
    s = auc(y, oof)
    print(f"{label:38s} CV {s:.5f}  delta {s - 0.95028:+.5f}  ({time.time()-t:.0f}s)", flush=True)
    if save_as:
        save_oof(save_as, oof, pt, y, fold_ids, {"groups": group_names})
    return s

if __name__ == "__main__":
    print("baseline (cached 96 features): 0.95028", flush=True)
    res = {gn: evaluate(f"+ {gn}", [gn]) for gn in groups}
    good = [gn for gn, s in res.items() if s > 0.95028 + 0.00005]
    print("groups that helped:", good, flush=True)
    if len(good) > 1:
        evaluate("+ " + " + ".join(good), good, save_as="lgbm_digits_fe_plus")
    elif len(good) == 1:
        evaluate("+ " + good[0] + " (saved)", good, save_as="lgbm_digits_fe_plus")
