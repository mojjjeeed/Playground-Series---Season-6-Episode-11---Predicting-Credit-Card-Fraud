"""Rarity-weighted 'recitation' similarity to original rows → kNN-style features, tested inside the 4-leaf LightGBM.

For every synthetic row and every original row sharing at least one rare-ish exact value (amount, balance, distance,
hours), similarity = sum over all 24 columns of [values equal] * -log(frequency of that value in the original data).
Features: best similarity to an original FRAUD row, best to an original LEGIT row, their difference, top-1 label, and
fraud share among the top matches. Only original labels are used (public external data) → no competition-label leakage.
"""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from common import *

t0 = time.time()
train, test = load(); y = train[TARGET].values; fold_ids = folds(y)
raw_tr = pd.read_csv("train.csv", dtype=str); raw_te = pd.read_csv("test.csv", dtype=str)
syn = pd.concat([raw_tr.drop(columns=[TARGET]), raw_te], ignore_index=True); N_TR = len(raw_tr)
o_str = pd.read_csv("original_data/gh_dataset.csv", dtype=str)
olab_all = o_str[TARGET].astype(float).astype(int).to_numpy()

def norm(s, c):
    return pd.to_numeric(s).round(2).to_numpy() if c in NUM else s.str.upper().to_numpy()

S = {c: norm(syn[c], c) for c in RAW}; O = {c: norm(o_str[c], c) for c in RAW}
W = {}   # rarity weight of each original value: -log(freq)
for c in RAW:
    vc = pd.Series(O[c]).value_counts(normalize=True); W[c] = pd.Series(-np.log(vc.values), index=vc.index)

SEED_COLS = ["amount_usd", "account_balance_usd", "distance_from_home_km", "hours_since_last_txn"]
codes = []
for c in SEED_COLS:
    m = pd.DataFrame({"row": np.arange(len(syn)), "v": S[c]}).merge(pd.DataFrame({"orig": np.arange(len(o_str)), "v": O[c]}), on="v")
    codes.append(m.row.to_numpy(np.int64) * 20000 + m.orig.to_numpy(np.int64))
u = np.unique(np.concatenate(codes)); del codes
rows, origs = u // 20000, u % 20000
print(f"candidate pairs {len(u):,} ({time.time()-t0:.0f}s)", flush=True)

sim = np.zeros(len(rows), dtype=np.float32)
for c in RAW:
    a, b = S[c][rows], O[c][origs]
    eq = a == b
    sim[eq] += W[c].reindex(pd.Series(b[eq])).to_numpy(dtype=np.float32)
lab = olab_all[origs]
P = pd.DataFrame({"row": rows, "sim": sim, "lab": lab})
g = P.groupby(["row", "lab"]).sim.max().unstack()                      # best similarity per label
feat = pd.DataFrame(index=np.arange(len(syn)))
feat["knn_best_fraud"] = g.get(1).reindex(feat.index).fillna(0) if 1 in g else 0.0
feat["knn_best_legit"] = g.get(0).reindex(feat.index).fillna(0) if 0 in g else 0.0
feat["knn_diff"] = feat.knn_best_fraud - feat.knn_best_legit
P = P.sort_values(["row", "sim"], ascending=[True, False])
top1 = P.drop_duplicates("row").set_index("row")
feat["knn_top1_label"] = top1.lab.reindex(feat.index).fillna(-1)
feat["knn_top1_sim"] = top1.sim.reindex(feat.index).fillna(0)
top5 = P.groupby("row").head(5).groupby("row").lab.mean()
feat["knn_top5_fraud_share"] = top5.reindex(feat.index).fillna(-1)
feat.astype(np.float32).to_parquet("artifacts/orig_knn_features.parquet")
print(f"features built ({time.time()-t0:.0f}s)", flush=True)
from sklearn.metrics import roc_auc_score
ft = feat.iloc[:N_TR]
for c in feat.columns:
    a = roc_auc_score(y, ft[c]); print(f"  univariate AUC {c:22s} {max(a, 1-a):.4f}", flush=True)

# ---- inside the 4-leaf LightGBM on cached 96 features
FE_DIR = "artifacts/digitfe"; COLS = pd.read_csv(f"{FE_DIR}/columns.csv").iloc[:, 0].tolist(); CAT_IDX = [COLS.index(c) for c in CAT]
H10 = dict(n_estimators=1600, num_leaves=4, learning_rate=0.03, min_child_samples=100, reg_lambda=1.0, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.5, verbosity=-1, n_jobs=10, random_state=42)
F = feat.to_numpy(np.float32); F_tr, F_te = F[:N_TR], F[N_TR:]
oof = np.zeros(len(y)); pt = np.zeros(len(raw_te))
for k in range(N_FOLDS):
    tr, va = fold_ids != k, fold_ids == k
    Xf, Xv, Xt = (np.load(f"{FE_DIR}/fold{k}_{p}.npy") for p in ("fit", "val", "test"))
    Xf, Xv, Xt = np.hstack([Xf, F_tr[tr]]), np.hstack([Xv, F_tr[va]]), np.hstack([Xt, F_te])
    m = lgb.LGBMClassifier(**H10).fit(Xf, y[tr], categorical_feature=CAT_IDX)
    oof[va] = m.predict_proba(Xv)[:, 1]; pt += m.predict_proba(Xt)[:, 1] / N_FOLDS
s = auc(y, oof)
print(f"\n4-leaf LGBM + original-kNN features: CV {s:.5f}  delta {s - 0.95028:+.5f}  ({time.time()-t0:.0f}s)", flush=True)
if s > 0.95040:
    save_oof("lgbm_digits_origknn", oof, pt, y, fold_ids)
