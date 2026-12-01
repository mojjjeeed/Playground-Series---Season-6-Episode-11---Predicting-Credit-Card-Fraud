"""Does each synthetic row 'recite' an original row? If several exact values of a synthetic row match the same original
row, the generator was probably reproducing that row — and its (public) original label may carry signal.

Uses only the original dataset's labels (external data), never competition labels → no target leakage; identical for
train and test rows.
"""
import sys, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from common import *

t0 = time.time()
train, test = load(); y = train[TARGET].values
orig = load_original().reset_index(drop=True)
raw_tr = pd.read_csv("train.csv", dtype=str); raw_te = pd.read_csv("test.csv", dtype=str)
syn = pd.concat([raw_tr.drop(columns=[TARGET]), raw_te], ignore_index=True)
N_TR = len(raw_tr)
o_str = pd.read_csv("original_data/gh_dataset.csv", dtype=str)

def norm(s, c):
    # numeric columns compared as rounded floats (formatting differs between files), others as upper-cased strings
    if c in NUM:
        return pd.to_numeric(s).round(2)
    return s.str.upper()

# high-cardinality columns where an exact match is informative (low-cardinality ones match by chance)
MATCH = ["amount_usd", "account_balance_usd", "distance_from_home_km", "hours_since_last_txn", "velocity_score", "merchant_risk_score"]
pairs = []
for c in MATCH:
    s = pd.DataFrame({"row": np.arange(len(syn)), "v": norm(syn[c], c)})
    o = pd.DataFrame({"orig": np.arange(len(o_str)), "v": norm(o_str[c], c)})
    m = s.merge(o, on="v")[["row", "orig"]]
    print(f"{c:22s} candidate pairs {len(m):>12,}", flush=True)
    pairs.append(m.row.to_numpy(np.int64) * 20000 + m.orig.to_numpy(np.int64))
code = np.concatenate(pairs); del pairs
u, cnt = np.unique(code, return_counts=True); del code
rows, origs = u // 20000, u % 20000
print(f"unique (row, orig) pairs {len(u):,}  ({time.time()-t0:.0f}s)", flush=True)

# keep pairs with >= 2 matching high-cardinality values, then count matches over ALL 24 columns for them
keep = cnt >= 2
rows, origs, cnt = rows[keep], origs[keep], cnt[keep]
full = np.zeros(len(rows), dtype=np.int16)
for c in RAW:
    a = norm(syn[c], c).to_numpy()[rows]; b = norm(o_str[c], c).to_numpy()[origs]
    full += (a == b)
olab = orig[TARGET].to_numpy()[origs]
P = pd.DataFrame({"row": rows, "orig": origs, "hc": cnt, "full": full, "olab": olab})
# best-matching original row per synthetic row (most columns equal over all 24)
P = P.sort_values(["row", "full", "hc"], ascending=[True, False, False])
best = P.drop_duplicates("row").set_index("row")
feat = pd.DataFrame(index=np.arange(len(syn)))
feat["rec_full"] = best["full"].reindex(feat.index).fillna(0)
feat["rec_hc"] = best["hc"].reindex(feat.index).fillna(0)
feat["rec_label"] = best["olab"].reindex(feat.index)                     # NaN = no recited row
feat.to_parquet("artifacts/recitation_features.parquet")

f_tr = feat.iloc[:N_TR]
print(f"\nrows with a recited original row (>=2 high-card matches): train {f_tr.rec_label.notna().mean():.1%}", flush=True)
tab = (pd.DataFrame({"full": f_tr.rec_full.clip(upper=20), "olab": f_tr.rec_label.fillna(-1), "y": y})
         .groupby(["full", "olab"]).y.agg(["mean", "size"]))
print("competition fraud rate by (#columns equal to best original row, that row's label  [-1 = none]):")
print(tab[tab["size"] >= 200].round(4).to_string())
from sklearn.metrics import roc_auc_score
m = f_tr.rec_label.notna()
if m.any():
    print(f"\nAUC of recited label alone (rows with a match): {roc_auc_score(y[m], f_tr.rec_label[m]):.4f}  "
          f"| weighted by match strength: {roc_auc_score(y[m], (f_tr.rec_label[m] * 2 - 1) * f_tr.rec_full[m]):.4f}", flush=True)
print(f"done {time.time()-t0:.0f}s")
