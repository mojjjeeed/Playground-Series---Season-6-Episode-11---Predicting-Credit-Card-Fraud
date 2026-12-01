# %% [markdown]
# # 05 · LLM features (GPT-2) + row-wise fraud explanations
#
# **Part A — GPT-2 as a feature extractor.** Each transaction is serialized into an English sentence, passed through
# GPT-2 (124M), and the mean-pooled last hidden state (768-d) is used as an embedding. Two models on top:
# * `gpt2_emb_lr` — logistic regression on the embedding alone (how much does the LLM "understand" from text?)
# * `lgbm_raw_gpt2pca` — LightGBM on raw features + 32 PCA components of the embedding (diversity for the ensemble)
#
# Leakage: GPT-2 is frozen and unsupervised; PCA is fit on *train features only* (no labels). Models use the same folds.
#
# **Part B — why was a row flagged?** GPT-2 cannot faithfully explain a model's decision, so explanations come from
# exact per-row additive attributions (LightGBM `pred_contrib`, i.e. TreeSHAP) of the GBDT, verbalized into a
# readable sentence. These are faithful to the model by construction.

# %%
import sys, time, warnings, os
warnings.filterwarnings("ignore")
sys.path.insert(0, "../src")
import lightgbm as lgb  # must be imported before torch on macOS: two OpenMP runtimes otherwise segfault
import numpy as np, pandas as pd, torch
from common import *

train, test = load()
y = train[TARGET].values
fold_ids = folds(y)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", DEV)

# %% [markdown]
# ## A1. Serialize rows to text

# %%
def serialize(r):
    flags = [n for n, f in [("foreign transaction", r.is_foreign_transaction), ("new merchant", r.is_new_merchant),
                            ("VPN used", r.used_vpn), ("IP country mismatch", r.ip_country_mismatch),
                            ("billing/shipping mismatch", r.billing_shipping_mismatch),
                            ("AI-generated scam attempt", r.is_ai_generated_scam_attempt)] if f]
    return (f"A ${r.amount_usd:.2f} {r.channel} payment at a {r.merchant_category} merchant with a {r.card_type} card, "
            f"authorized by {r.auth_method}, from a {r.device_type}. The customer is {r.customer_age} years old, "
            f"the card is {r.card_age_months} months old and the balance is ${r.account_balance_usd:.0f}. "
            f"It happened at hour {r.time_of_day_hour} on day {r.day_of_week}, {r.hours_since_last_txn:.1f} hours after the "
            f"previous transaction, with {r.txn_count_last_24h} transactions in 24 hours, {r.distance_from_home_km:.1f} km from home, "
            f"{r.cvv_retry_count} CVV retries, velocity score {r.velocity_score:.1f}, merchant risk {r.merchant_risk_score:.1f} "
            f"and {r.prior_disputes} prior disputes. Flags: {', '.join(flags) if flags else 'none'}.")

print(serialize(train.iloc[0])); print(); print(serialize(train[train[TARGET] == 1].iloc[0]))

# %% [markdown]
# ## A2. GPT-2 embeddings (cached to disk)

# %%
from transformers import GPT2Tokenizer, GPT2Model
EMB_PATH = "../artifacts/gpt2_emb_{}.npy"

def embed(df, path, bs=256):
    if os.path.exists(path):
        return np.load(path)
    tok = GPT2Tokenizer.from_pretrained("gpt2"); tok.pad_token = tok.eos_token
    model = GPT2Model.from_pretrained("gpt2", torch_dtype=torch.float16 if DEV == "mps" else torch.float32).to(DEV).eval()
    out = np.zeros((len(df), 768), dtype=np.float16); t = time.time()
    texts = [serialize(r) for r in df.itertuples(index=False)]
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=160).to(DEV)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        out[i:i + bs] = ((h * m).sum(1) / m.sum(1)).float().cpu().numpy()
        if i % (bs * 200) == 0:
            print(f"  {i}/{len(texts)}  {time.time()-t:.0f}s", flush=True)
    np.save(path, out)
    return out

E_tr = embed(train, EMB_PATH.format("train"))
E_te = embed(test, EMB_PATH.format("test"))
print(E_tr.shape, E_te.shape)

# %% [markdown]
# ## A3. Models on the embeddings

# %%
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

# Memory-light (16 GB Mac): fit scaler+PCA on a 150k-row sample of TRAIN features (unsupervised, no labels),
# then transform in chunks and free the raw 768-d embeddings.
import gc
PCA_PATH = "../artifacts/gpt2_pca64_{}.npy"
if os.path.exists(PCA_PATH.format("train")):
    P_tr, P_te = np.load(PCA_PATH.format("train")), np.load(PCA_PATH.format("test"))
else:
    samp = np.random.default_rng(0).choice(len(E_tr), 150000, replace=False)
    S = E_tr[samp].astype(np.float32)
    sc = StandardScaler().fit(S); pca = PCA(64, random_state=0).fit(sc.transform(S)); del S
    print("PCA explained variance (64 comps):", pca.explained_variance_ratio_.sum().round(3))
    def proj(E): return np.vstack([pca.transform(sc.transform(E[i:i + 100000].astype(np.float32))) for i in range(0, len(E), 100000)]).astype(np.float32)
    P_tr, P_te = proj(E_tr), proj(E_te)
    np.save(PCA_PATH.format("train"), P_tr); np.save(PCA_PATH.format("test"), P_te)
del E_tr, E_te; gc.collect()

oof = np.zeros(len(train)); pt = np.zeros(len(test)); t = time.time()
for k in range(N_FOLDS):
    tr, va = fold_ids != k, fold_ids == k
    m = LogisticRegression(C=0.5, max_iter=3000).fit(P_tr[tr], y[tr])
    oof[va] = m.predict_proba(P_tr[va])[:, 1]; pt += m.predict_proba(P_te)[:, 1] / N_FOLDS
save_oof("gpt2_emb_lr", oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

# %%
NP = 32
X = pd.concat([train[RAW].reset_index(drop=True), pd.DataFrame(P_tr[:, :NP], columns=[f"g{i}" for i in range(NP)])], axis=1)
Xt = pd.concat([test[RAW].reset_index(drop=True), pd.DataFrame(P_te[:, :NP], columns=[f"g{i}" for i in range(NP)])], axis=1)
for c in CAT:
    X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
params = dict(n_estimators=20000, learning_rate=0.02, num_leaves=8, max_depth=3, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, n_jobs=10)
oof = np.zeros(len(X)); pt = np.zeros(len(Xt)); t = time.time()
for k in range(N_FOLDS):
    tr, va = fold_ids != k, fold_ids == k
    m = lgb.LGBMClassifier(**params).fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
                                         callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[va] = m.predict_proba(X[va])[:, 1]; pt += m.predict_proba(Xt)[:, 1] / N_FOLDS
save_oof("lgbm_raw_gpt2pca", oof, pt, y, fold_ids, {"secs": round(time.time() - t)})

# %% [markdown]
# ## B. Row-wise explanations: why is this transaction (not) fraud?
# One LightGBM is fit on folds≠0 and explains fold-0 rows (out-of-fold) and test rows. `pred_contrib` returns, per row,
# each feature's additive contribution to the log-odds (TreeSHAP) plus the bias term; they sum exactly to the prediction.

# %%
Xr = train[RAW].copy(); Xrt = test[RAW].copy()
for c in CAT:
    Xr[c] = Xr[c].astype("category"); Xrt[c] = pd.Categorical(Xrt[c], categories=Xr[c].cat.categories)
tr, va = fold_ids != 0, fold_ids == 0
expl_model = lgb.LGBMClassifier(**params).fit(Xr[tr], y[tr], eval_set=[(Xr[va], y[va])], eval_metric="auc",
                                              callbacks=[lgb.early_stopping(300, verbose=False)])

PRETTY = {"cvv_retry_count": "CVV retries", "merchant_risk_score": "merchant risk score", "velocity_score": "velocity score",
          "auth_method": "authentication", "is_new_merchant": "new merchant", "ip_country_mismatch": "IP-country mismatch",
          "customer_age": "customer age", "billing_shipping_mismatch": "billing/shipping mismatch",
          "is_foreign_transaction": "foreign transaction", "used_vpn": "VPN", "merchant_category": "merchant category",
          "hours_since_last_txn": "hours since last txn", "amount_usd": "amount", "txn_count_last_24h": "txns in last 24h",
          "is_ai_generated_scam_attempt": "AI-generated scam signal"}

def explain(Xpart, raw_part, top=3):
    contrib = expl_model.booster_.predict(Xpart, pred_contrib=True)
    names = list(Xpart.columns); prob = 1 / (1 + np.exp(-contrib.sum(1)))
    out = []
    for i in range(len(Xpart)):
        c = contrib[i, :-1]; order = np.argsort(-c)
        up = [f"{PRETTY.get(names[j], names[j])}={raw_part.iloc[i][names[j]]} (+{c[j]:.2f})" for j in order[:top] if c[j] > 0.05]
        down = [f"{PRETTY.get(names[j], names[j])}={raw_part.iloc[i][names[j]]} ({c[j]:.2f})" for j in order[::-1][:2] if c[j] < -0.05]
        out.append({"fraud_prob": prob[i], "raises_risk": "; ".join(up) or "-", "lowers_risk": "; ".join(down) or "-",
                    "explanation": (f"Fraud probability {prob[i]:.1%}. Main drivers: " + (", ".join(u.split(' (')[0] for u in up) or "nothing unusual")
                                    + (". Offsetting: " + ", ".join(d.split(' (')[0] for d in down) if down else "") + ".")})
    return pd.DataFrame(out, index=raw_part.index)

va_idx = np.where(va)[0]
ex_val = explain(Xr.iloc[va_idx], train.iloc[va_idx]); ex_val["is_fraud"] = y[va_idx]
print("fold-0 AUC of explained model:", round(auc(y[va_idx], ex_val.fraud_prob), 5))
pd.set_option("display.max_colwidth", 200)
ex_val.sort_values("fraud_prob", ascending=False).head(10)

# %%
# Actual frauds the model missed (low score) — what did they look like?
ex_val[ex_val.is_fraud == 1].sort_values("fraud_prob").head(5)

# %%
ex_test = explain(Xrt, test)
ex_test.insert(0, "id", test.id.values)
ex_test.sort_values("fraud_prob", ascending=False).to_csv("../artifacts/test_fraud_explanations.csv", index=False)
print("saved artifacts/test_fraud_explanations.csv"); ex_test.sort_values("fraud_prob", ascending=False).head(10)

# %% [markdown]
# ### Global view: average |contribution| per feature on fold-0

# %%
contrib = expl_model.booster_.predict(Xr.iloc[va_idx], pred_contrib=True)[:, :-1]
pd.Series(np.abs(contrib).mean(0), index=RAW).sort_values(ascending=False).round(4)
