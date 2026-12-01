# %% [markdown]
# # 14 · EDA part 2 — what each model family is worth, the noise floor, and how much of the leaderboard is luck
# Public OOF files are used here ONLY as measuring instruments (what recipes are worth rebuilding); nothing from them is submitted.

# %%
import os, sys, glob, time, json, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import K10_Own_Stack as k10
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
t0 = time.time()
tr = pd.read_csv(f"{ROOT}/train.csv"); y = tr.is_fraud.astype(int).to_numpy(); N = len(y)
n_te = 299984
f = k10.folds(y)

def lg(v):
    v = np.asarray(v, np.float64)
    if v.min() >= 0 and v.max() <= 1:
        v = np.log(np.clip(v, 1e-15, 1 - 1e-15) / (1 - np.clip(v, 1e-15, 1 - 1e-15)))
    return np.clip(v, -30, 30)

def nested(cols, C=1.0):
    """Nested-CV L2 logistic stack on standardized logits -> (auc, oof logits)."""
    X = np.column_stack(cols)
    o = np.zeros(N)
    for k in range(5):
        a, b = f != k, f == k
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-12
        m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=300, tol=1e-9).fit((X[a] - mu) / sd, y[a])
        o[b] = m.decision_function((X[b] - mu) / sd)
    return roc_auc_score(y, o), o

# ---------------------------------------------------------------- members
own = {n: lg(o) for n, o, _ in k10.load_pairs(N, n_te, "", y, f)}
print(f"own members: {len(own)}")
fam = {}
for n in own:
    if n.startswith("gpt2tf"): fam[n] = "LM (GPT-2 target-first)"
    elif n in ("tabpfn3", "tabicl"): fam[n] = "TFM (TabPFN/TabICL)"
    elif n in ("realmlp", "realmlp_td", "tabm", "mlp_te"): fam[n] = "NN (RealMLP/TabM/MLP)"
    elif n in ("lr_spline", "logreg_te", "gpt2_emb_lr"): fam[n] = "linear"
    elif "digits" in n or n in ("lgbm_8leaf", "lgbm_extratrees", "lgbm_h10_3seed", "xgb_d2", "xgb_d3", "xgb_d4", "cat_d4_gpu", "cat_d6_gpu"): fam[n] = "GBDT on digit/value TE"
    else: fam[n] = "GBDT on raw features"
fams = sorted(set(fam.values()))

# %% [markdown]
# ## 1. Own models: what each family is worth in the stack

# %%
full_auc, own_oof = nested(list(own.values()))
rows = []
for F in fams:
    mem = [n for n in own if fam[n] == F]
    alone = nested([own[n] for n in mem])[0]
    without = nested([own[n] for n in own if fam[n] != F])[0]
    rows.append({"family": F, "members": len(mem), "best single": max(roc_auc_score(y, own[n]) for n in mem),
                 "family stacked alone": alone, "all WITHOUT it": without, "worth in stack (x1e-4)": 1e4 * (full_auc - without)})
print(f"own stack, all {len(own)} members: nested CV {full_auc:.6f}")
print(pd.DataFrame(rows).sort_values("worth in stack (x1e-4)", ascending=False).round(6).to_string(index=False))

# rank correlation between the best member of each family
best = {F: max((n for n in own if fam[n] == F), key=lambda n: roc_auc_score(y, own[n])) for F in fams}
R = pd.DataFrame({F: rankdata(own[best[F]]) for F in fams})
print("\nSpearman between the best member of each family:")
print(R.corr().round(3).to_string())

# %% [markdown]
# ## 2. What the public pool has that we do not (recipes worth rebuilding ourselves)

# %%
B = f"{ROOT}/external/dataset/goodpjw2008__s6e11-oof-bank"
man = pd.read_csv(f"{B}/manifest.csv")
bank = {r["name"]: lg(np.load(f"{B}/oof_{r['name']}.npy")) for _, r in man.iterrows()}
bfam = dict(zip(man.name, man.family))
MG = f"{ROOT}/external/output/megayak__s6e11-per-value-digit-te-shallow-tree-stack"
mega = {"mg_" + os.path.basename(p)[4:-4]: lg(np.load(p)) for p in sorted(glob.glob(f"{MG}/oof_*.npy"))}
MS = f"{ROOT}/external/output/masayakawamata__s6e11-gpt-2-target-first-classifier-cv-0-9500"
masa_ok = np.array_equal(np.load(f"{MS}/fold_ids.npy").astype(int), f.astype(int))
masa = {"masa_gpt2_tf": lg(np.load(f"{MS}/oof.npy"))} if masa_ok else {}
print("masayakawamata GPT-2 folds match ours:", masa_ok, "| AUC", roc_auc_score(y, list(masa.values())[0]) if masa else None)

glmboost = {n: v for n, v in bank.items() if bfam[n].startswith("GLM-boost")}
glmboost.update({n: v for n, v in mega.items() if "glm_boost" in n})
core = {n: bank[n] for n in man.name[man.core]}
ladder = [("own models only", dict(own)),
          ("own + ONE public GLM-boost model (gb_bag10)", {**own, "gb_bag10": bank["gb_bag10"]}),
          ("own + the public GLM-boost family", {**own, **glmboost}),
          ("own + bank core (20 recipes)", {**own, **core}),
          ("own + bank core + megayak members", {**own, **core, **mega}),
          ("own + bank core + megayak + a 2nd GPT-2 (masayakawamata)", {**own, **core, **mega, **masa}),
          ("own WITHOUT our GPT-2 + bank core + megayak", {**{n: v for n, v in own.items() if not n.startswith("gpt2tf")}, **core, **mega}),
          ("public only: bank core + megayak + masa GPT-2", {**core, **mega, **masa})]
ref = None
for name, mem in ladder:
    a, o = nested(list(mem.values()))
    if name.startswith("own + bank core + megayak + a 2nd"): ref = o
    print(f"  {a:.6f}  {len(mem):3d} members  {name}")
print(f"  (single public GLM-boost model gb_bag10 alone: {roc_auc_score(y, bank['gb_bag10']):.6f}; our best single: "
      f"{max(roc_auc_score(y, v) for v in own.values()):.6f})")
np.save(f"{ROOT}/artifacts/eda_reference_oof.npy", ref.astype(np.float32))

# %% [markdown]
# ## 3. Noise floor: how many frauds look exactly like legitimate rows?

# %%
r = rankdata(ref) / N                     # percentile of every row under the best available posterior estimate
pos = r[y == 1]
print(f"reference stack AUC {roc_auc_score(y, ref):.6f} | frauds: {len(pos)}")
qs = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
print("share of frauds ranked BELOW the q-th percentile of all rows (uniform would be q):")
print("  " + "  ".join(f"q={q}: {np.mean(pos < q):.4f}" for q in qs))
# mixture model: frauds = (1-eps)*informative + eps*uniform; estimate eps from the flat low end of the fraud-rank histogram
h, _ = np.histogram(pos, bins=np.linspace(0, 1, 21))
dens = h / len(pos) * 20
print("fraud-rank density by 5% bins (1.0 = looks like a random row):", np.round(dens, 3))
eps = dens[:8].mean()
print(f"flat density over the bottom 40% of scores: {eps:.4f} -> at most ~{100*eps:.1f}% of frauds are 'label-noise-like' (indistinguishable"
      f" from a random row); each costs 0.5 AUC -> AUC ceiling from this component alone ~{1 - eps/2:.4f}")
for top in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
    sel = r > 1 - top
    print(f"  top {100*top:5.1f}% of rows by score: precision {y[sel].mean():.4f}, recall {y[sel].sum()/y.sum():.4f}")
# where does the AUC loss come from? rank-loss of a fraud = share of legit rows scored above it
loss = 1 - (rankdata(ref)[y == 1] - rankdata(ref[y == 1])) / (N - y.sum())
print(f"check: mean rank-loss {loss.mean():.6f} = 1 - AUC = {1 - roc_auc_score(y, ref):.6f}")
srt = np.sort(loss)[::-1]
for share in [0.01, 0.05, 0.10, 0.20, 0.50]:
    k = int(share * len(srt))
    print(f"  the worst-ranked {100*share:4.0f}% of frauds ({k} rows) carry {srt[:k].sum()/srt.sum():.1%} of the total AUC loss")

BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
seg = pd.DataFrame({"flags": tr.loc[y == 1, BOOL].sum(1).clip(upper=2).to_numpy(), "cvv": tr.loc[y == 1, "cvv_retry_count"].clip(upper=1).to_numpy(),
                    "noauth": (tr.loc[y == 1, "auth_method"] == "No Authentication").to_numpy().astype(int), "loss": loss})
g = seg.groupby(["flags", "cvv", "noauth"])["loss"].agg(["size", "mean", "sum"])
g["share of frauds"] = g["size"] / len(seg); g["share of AUC loss"] = g["sum"] / g["sum"].sum()
print("\nAUC loss by fraud segment (flags = number of risk flags capped at 2, cvv = any CVV retry, noauth = No Authentication):")
print(g.drop(columns="sum").rename(columns={"mean": "mean rank-loss"}).round(4).to_string())

# %% [markdown]
# ## 4. How much of the public leaderboard is luck? (60k-row public split simulated on our own out-of-fold rows)

# %%
rng = np.random.default_rng(0)
pairs = {"A: our stack vs our stack without GPT-2 (true gap = family worth)": (own_oof, nested([v for n, v in own.items() if not n.startswith("gpt2tf")])[1]),
         "B: reference stack vs our stack": (ref, own_oof),
         "C: two near-identical stacks (C=1 vs C=0.01 stacker)": (own_oof, nested(list(own.values()), C=0.01)[1])}
n_pub = 59997
res = []
for name, (p, q) in pairs.items():
    true_gap = roc_auc_score(y, p) - roc_auc_score(y, q)
    d, lvl = [], []
    for _ in range(300):
        idx = rng.choice(N, n_pub, replace=False)
        a1 = roc_auc_score(y[idx], p[idx]); d.append(a1 - roc_auc_score(y[idx], q[idx])); lvl.append(a1)
    d = np.array(d)
    res.append({"pair": name, "true gap (700k rows)": true_gap, "sd of the gap on a 60k public split": d.std(),
                "P(public ranks them wrong)": float(np.mean(d < 0)) if true_gap > 0 else float(np.mean(d > 0)),
                "sd of one public score": np.std(lvl), "spearman": pd.Series(p).corr(pd.Series(q), method="spearman")})
print(pd.DataFrame(res).round(6).to_string(index=False))
priv = []
for _ in range(200):
    perm = rng.permutation(N)[:299984]
    pub, pri = perm[:n_pub], perm[n_pub:]
    priv.append(roc_auc_score(y[pub], ref[pub]) - roc_auc_score(y[pri], ref[pri]))
print(f"public-minus-private score of ONE fixed model across random 20/80 splits: sd {np.std(priv):.5f} "
      f"(so a +0.0005 public-vs-CV offset is well inside one sd)")

# %% [markdown]
# ## 5. Our own CV -> public LB history

# %%
hist = [("lgbm_d3 raw", 0.94763, 0.94814), ("xgb_d3 raw", 0.94749, 0.94804), ("cat_d4 raw", 0.94677, 0.94731), ("lr_spline", 0.94391, 0.94386),
        ("lgbm_d3 5seed", 0.94774, 0.94809), ("hillclimb raw", 0.94777, 0.94817), ("lgbm digits", 0.95028, 0.95083),
        ("hillclimb digits", 0.95050, 0.95112), ("stack digits+raw", 0.95036, 0.95091), ("mega 58", 0.952043, 0.95200),
        ("mega 112", 0.952116, 0.95204), ("public-only 90", 0.952103, 0.95210), ("two-stack 99/98", 0.952040, 0.95223),
        ("two-stack 103 (10-fold members, inflated CV)", 0.952265, 0.95257)]
h = pd.DataFrame(hist, columns=["submission", "cv", "lb"]); h["lb-cv (x1e-4)"] = 1e4 * (h.lb - h.cv)
print(h.to_string(index=False))
print(f"mean LB-CV offset: single models/small blends {1e4*(h.lb-h.cv)[:9].mean():+.1f}e-4 | 50+ member stacks {1e4*(h.lb-h.cv)[9:].mean():+.1f}e-4")
print(f"\ndone in {time.time()-t0:.0f}s")
