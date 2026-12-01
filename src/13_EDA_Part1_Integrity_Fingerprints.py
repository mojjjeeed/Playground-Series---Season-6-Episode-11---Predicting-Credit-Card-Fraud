# %% [markdown]
# # 13 · EDA part 1 — integrity, generator fingerprints, drift
# Decision-oriented: every block answers "does this change what we build or how we validate?"

# %%
import os, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TARGET = "is_fraud"
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score",
          "merchant_risk_score"]
INTS = [c for c in NUM if c not in FLOATS]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
FEATS = NUM + CAT + BOOL
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

t0 = time.time()
tr = pd.read_csv(f"{ROOT}/train.csv"); te = pd.read_csv(f"{ROOT}/test.csv")
og = pd.read_csv(f"{ROOT}/original_data/gh_dataset.csv")
for c in BOOL:
    og[c] = og[c].astype(str).str.upper().eq("TRUE")
    tr[c] = tr[c].astype(bool); te[c] = te[c].astype(bool)
y = tr[TARGET].astype(int).to_numpy(); yo = og[TARGET].astype(int).to_numpy()
print(f"train {tr.shape} test {te.shape} original {og.shape} | load {time.time()-t0:.1f}s")
print(f"fraud rate: train {y.mean():.5%} ({y.sum()} pos) | original {yo.mean():.5%} ({yo.sum()} pos)")
print(f"expected public-LB positives (20% of test at train rate): {0.2*len(te)*y.mean():.0f}; private: {0.8*len(te)*y.mean():.0f}")

# %% [markdown]
# ## 1. Integrity

# %%
info = pd.DataFrame({"dtype": tr[FEATS].dtypes.astype(str), "na_train": tr[FEATS].isna().sum(), "na_test": te[FEATS].isna().sum(),
                     "nuniq_train": tr[FEATS].nunique(), "nuniq_test": te[FEATS].nunique(), "nuniq_orig": og[FEATS].nunique()})
print(info.to_string())

key = lambda d: pd.util.hash_pandas_object(d[FEATS].astype(str), index=False).to_numpy()
htr, hte, hog = key(tr), key(te), key(og)
dup_tr = pd.Series(htr).duplicated(keep=False).to_numpy()
print(f"\ntrain rows sharing all 24 features with another train row: {dup_tr.sum()}")
if dup_tr.sum():
    g = pd.DataFrame({"h": htr[dup_tr], "y": y[dup_tr]}).groupby("h")["y"].agg(["size", "mean"])
    print(f"  duplicate groups {len(g)} | groups with conflicting labels {(g['mean'].between(0.001, 0.999)).sum()}")
print(f"test rows identical to another test row: {pd.Series(hte).duplicated(keep=False).sum()}")
print(f"test rows identical to a train row: {np.isin(hte, htr).sum()} | train rows identical to an original row: {np.isin(htr, hog).sum()}"
      f" | test rows identical to an original row: {np.isin(hte, hog).sum()}")

print("\ncategorical levels not present in original (malformed generator output):")
for c in CAT:
    lv = set(og[c].astype(str))
    bad_tr, bad_te = ~tr[c].astype(str).isin(lv), ~te[c].astype(str).isin(lv)
    print(f"  {c:20s} levels orig {len(lv):2d} | train extra rows {bad_tr.sum():5d} (fraud rate {y[bad_tr.to_numpy()].mean() if bad_tr.sum() else float('nan'):.3f})"
          f" | test extra rows {bad_te.sum():5d} | extra levels {sorted(set(tr[c].astype(str)) - lv)[:8]}")

print("\nnumeric range vs original (rows outside the original min/max):")
for c in NUM:
    lo, hi = og[c].min(), og[c].max()
    out_tr = ((tr[c] < lo) | (tr[c] > hi)).to_numpy()
    print(f"  {c:24s} orig [{lo:9.2f},{hi:10.2f}] train [{tr[c].min():9.2f},{tr[c].max():10.2f}] outside: train {out_tr.sum():6d}"
          f" (fraud {y[out_tr].mean() if out_tr.sum() else float('nan'):.4f}) test {((te[c] < lo) | (te[c] > hi)).sum():6d}")

# %% [markdown]
# ## 2. Row order: does `id` carry anything?

# %%
print(f"AUC of id alone: {roc_auc_score(y, tr.id):.4f}")
print("fraud rate by id decile:", np.round([y[i].mean() * 100 for i in np.array_split(np.arange(len(y)), 10)], 3))
lag = np.corrcoef(y[:-1], y[1:])[0, 1]
print(f"lag-1 autocorrelation of the label in id order: {lag:+.5f} (noise sd ~ {1/np.sqrt(len(y)):.5f})")
for c in ["account_balance_usd", "amount_usd", "merchant_category"]:
    same = (tr[c].to_numpy()[:-1] == tr[c].to_numpy()[1:]).mean()
    p = (tr[c].value_counts(normalize=True) ** 2).sum()
    print(f"  adjacent rows share {c:20s}: {same:.5f} vs chance {p:.5f}")

# %% [markdown]
# ## 3. Generator fingerprints: how numbers are written, and whether "copied from original" values carry label signal

# %%
raw = pd.read_csv(f"{ROOT}/train.csv", usecols=FLOATS, dtype=str)
rows = []
for c in FLOATS:
    dec = raw[c].str.split(".").str[1].fillna("").str.len()
    in_og = tr[c].isin(set(og[c])).to_numpy()
    in_tr = te[c].isin(set(tr[c])).to_numpy()
    cents = np.rint(tr[c].to_numpy() * 100).astype(np.int64) % 100
    rows.append({"col": c, "dp0": (dec == 0).mean(), "dp1": (dec == 1).mean(), "dp2": (dec == 2).mean(), "dp3+": (dec >= 3).mean(),
                 "nuniq_train": tr[c].nunique(), "nuniq_orig": og[c].nunique(),
                 "rows_value_in_orig": in_og.mean(), "fraud_copied%": 100 * y[in_og].mean(),
                 "fraud_invented%": 100 * y[~in_og].mean() if (~in_og).sum() else np.nan,
                 "test_rows_value_unseen_in_train": 1 - in_tr.mean(),
                 "cents==00": (cents == 0).mean()})
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\ninteger columns: share of train rows whose value exists in original")
for c in INTS:
    print(f"  {c:22s} nuniq train {tr[c].nunique():4d} orig {og[c].nunique():4d} | in-orig {tr[c].isin(set(og[c])).mean():.4f}")

# %% [markdown]
# ### How many float fields of a row are "copied" from the original? (the generator recites what it memorised)

# %%
ncopy = np.zeros(len(tr), int)
for c in FLOATS:
    ncopy += tr[c].isin(set(og[c])).to_numpy()
t = pd.DataFrame({"n_copied_floats": ncopy, "y": y}).groupby("n_copied_floats")["y"].agg(["size", "mean"])
t["fraud%"] = 100 * t.pop("mean")
print(t.round(3).to_string())

# joint recitation: (balance, amount) pairs that exist as a pair in the original
for a, b in [("account_balance_usd", "amount_usd"), ("account_balance_usd", "merchant_risk_score"), ("amount_usd", "velocity_score")]:
    po = set(zip(og[a], og[b]))
    hit = np.fromiter(((u, v) in po for u, v in zip(tr[a], tr[b])), bool, len(tr))
    yo_map = {}
    for u, v, l in zip(og[a], og[b], yo):
        yo_map[(u, v)] = max(yo_map.get((u, v), 0), l)
    ol = np.fromiter((yo_map.get((u, v), -1) for u, v in zip(tr[a], tr[b])), int, len(tr))
    print(f"pair ({a}, {b}) recited from one original row: {hit.mean():.4%} of train rows; fraud rate when the original row is"
          f" legit {y[ol == 0].mean():.4%} (n={int((ol == 0).sum())}) vs fraud {y[ol == 1].mean() if (ol == 1).sum() else float('nan'):.4%} (n={int((ol == 1).sum())})")

# %% [markdown]
# ## 4. Single-feature signal: raw order vs exact-value encoding vs digit keys (out-of-fold)

# %%
skf = StratifiedKFold(5, shuffle=True, random_state=42)
fold = np.zeros(len(y), int)
for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
    fold[va] = k
prior = y.mean()

def te_auc(keys, smooth=20.0):
    keys = pd.factorize(keys)[0]
    o = np.zeros(len(y))
    for k in range(5):
        a, b = fold != k, fold == k
        s = np.bincount(keys[a], weights=y[a], minlength=keys.max() + 1); n = np.bincount(keys[a], minlength=keys.max() + 1)
        o[b] = ((s + prior * smooth) / (n + smooth))[keys[b]]
    return roc_auc_score(y, o)

rows = []
for c in FEATS:
    v = tr[c]
    r = {"feature": c, "raw_auc": np.nan}
    if c in NUM or c in BOOL:
        a = roc_auc_score(y, v.astype(float)); r["raw_auc"] = max(a, 1 - a)
    r["value_te_auc"] = te_auc(v.astype(str).to_numpy())
    if c in FLOATS:
        k = np.rint(100 * v.to_numpy()).astype(np.int64)
        r["cents_te"] = te_auc(k % 100); r["last_digit_te"] = te_auc(k % 10); r["int_part_te"] = te_auc(k // 100)
    rows.append(r)
uni = pd.DataFrame(rows).sort_values("value_te_auc", ascending=False)
uni["te_minus_raw"] = uni.value_te_auc - uni.raw_auc
print(uni.round(4).to_string(index=False))

# %% [markdown]
# ## 5. Train vs test drift (adversarial validation) and per-feature shift

# %%
import lightgbm as lgb
from scipy.stats import ks_2samp
X = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
for c in CAT: X[c] = X[c].astype("category")
for c in BOOL: X[c] = X[c].astype(int)
ya = np.r_[np.zeros(len(tr)), np.ones(len(te))]
oo = np.zeros(len(X))
for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(X, ya):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=8).fit(X.iloc[a], ya[a])
    oo[b] = m.predict_proba(X.iloc[b])[:, 1]
print(f"adversarial AUC train-vs-test: {roc_auc_score(ya, oo):.4f}  (0.5 = indistinguishable)")
ks = {c: ks_2samp(tr[c].sample(100000, random_state=0), te[c].sample(100000, random_state=0)).statistic for c in NUM}
print("max KS over numeric features (100k samples each):", max(ks, key=ks.get), round(max(ks.values()), 4),
      "| noise level for n=100k:", round(1.36 * np.sqrt(2 / 100000), 4))
for c in CAT + BOOL:
    d = (tr[c].astype(str).value_counts(normalize=True) - te[c].astype(str).value_counts(normalize=True)).abs().max()
    print(f"  {c:30s} max |share diff| {d:.4f}")
print(f"\ndone in {time.time()-t0:.0f}s")
