"""Load every public same-split (oof, test) pair under external/bank_1129 plus our own members -> artifacts/mega_pool.npz.

The downloaded banks are data only: .npy/.npz (no pickles) and .csv. Loader layout follows sametsssx's public
"312 OOFs" notebook. Run with:  .venv/bin/python -I src/K16_load_banks.py
"""
import glob
import importlib.util
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BANK = os.path.join(ROOT, "external", "bank_1129")
train = pd.read_csv(os.path.join(ROOT, "train.csv"))
test = pd.read_csv(os.path.join(ROOT, "test.csv"), usecols=["id"])
y = train.is_fraud.astype(int).to_numpy()
N, NT = len(train), len(test)
spec = importlib.util.spec_from_file_location("k10", os.path.join(ROOT, "src", "K10_Own_Stack.py"))
K10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K10)
folds = K10.folds(y)
members = {}


def D(owner_slug):
    return os.path.join(BANK, owner_slug)


def add(name, o, t):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel()
    if len(o) != N or len(t) != NT or not (np.isfinite(o).all() and np.isfinite(t).all()):
        print("  skip (shape/finite)", name)
        return
    members[name] = (o, t)


def pairs(d, pat, test_fmt, prefix):
    for p in sorted(glob.glob(os.path.join(d, pat))):
        key = re.match(pat.replace("*", "(.*)"), os.path.basename(p)).group(1)
        tp = os.path.join(d, test_fmt.format(key))
        if os.path.exists(tp):
            add(prefix + key, np.load(p), np.load(tp))


# fold files published by the banks must equal ours
for p in glob.glob(os.path.join(BANK, "*", "*fold*.*")):
    if p.endswith(".npy"):
        a = np.load(p).ravel()
    elif p.endswith(".csv"):
        d = pd.read_csv(p)
        if "fold" not in d:
            continue
        if "id" in d:
            d = d.set_index("id").loc[train.id.to_numpy()]
        a = d["fold"].to_numpy()
    else:
        continue
    if len(a) == N:
        a = a.astype(int) - int(a.min())
        print(f"fold file {os.path.relpath(p, BANK)}: match {np.mean(a == folds):.4f}")

for slug, pre in [("sametsssx__s6e11-own-oof-members", "smt_"), ("goodpjw2008__s6e11-oof-bank", "gpw_"),
                  ("alexchilton__s6e11-oof-predictions", "alx_"), ("dariushafshar__s6e11-golem-oof-library", "dgo_"),
                  ("dariushafshar__s6e11-gpu-oof-members", "dgp_"), ("mathsonchain__s6e11-fraud-oof-test-17-single-models", "moc_"),
                  ("wenimohamed__s6e11-diverse-bpe-realmlp-tabm-oof-pack", "wen_")]:
    pairs(D(slug), "oof_*.npy", "test_{}.npy", pre)
d = D("goodpjw2008__s6e11-fraud-series-artifacts")
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    for suf in ("_test.npy", "_full.npy"):
        if os.path.exists(os.path.join(d, key + suf)):
            add("gpa_" + key, np.load(p), np.load(os.path.join(d, key + suf)))
            break
for key in ("wide_stack", "wide_lm_stack"):
    add(f"gpa_{key}_nested", np.load(os.path.join(d, f"{key}_nested.npy")), np.load(os.path.join(d, f"{key}_test.npy")))
d = D("masayakawamata__s6e11-gpt2-target-first-oof")
add("msk_gpt2_tf", np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy")))
d = D("busyaprime__s6e11-33-own-members")
O, T = np.load(os.path.join(d, "oof.npy")), np.load(os.path.join(d, "test.npy"))
for j, nm in enumerate(pd.read_csv(os.path.join(d, "manifest.csv"))["name"].to_numpy()):
    add(f"bsy_{nm}", O[:, j], T[:, j])
add("bsy_tabm", np.load(os.path.join(d, "tabm_oof.npy")), np.load(os.path.join(d, "tabm_test.npy")))
for slug, pre in [("bizziberri__s6e11-digit-te-shallow-trees-oof", "biz_"), ("next2060__s6e11-next2060-oof", "nxt_")]:
    o = pd.read_csv(os.path.join(D(slug), "oof.csv")).set_index("id").loc[train.id.to_numpy()]
    t = pd.read_csv(os.path.join(D(slug), "test.csv")).set_index("id").loc[test.id.to_numpy()]
    for c in o.columns:
        if c in ("fold", "is_fraud"):
            continue
        tc = c + "_refit3" if c + "_refit3" in t.columns else c
        if tc in t.columns:
            add(pre + c, o[c].to_numpy(), t[tc].to_numpy())
for p in sorted(glob.glob(os.path.join(D("xiffly__s6e11-eleven-models-oof-0-951227"), "models", "*", "predictions.npz"))):
    z = np.load(p)
    add("xif_" + os.path.basename(os.path.dirname(p)), z["oof_margin"], z["test_margin"])
pairs(D("sk20220623__s6e11-oof-predictions"), "oof_*.npy", "pred_{}.npy", "skx_")
pairs(D("dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions"), "oof_*.npy", "test_{}.npy", "dim_")
pairs(D("sometimessubodh__ps6e11-dataset"), "*_oof.npy", "{}_preds.npy", "sub_")
d = D("sadamtorres__ps-s6e11-tabpfn-gbdt-oof-test-pairs")
for p in sorted(glob.glob(os.path.join(d, "pair_oof_*.csv"))):
    key = os.path.basename(p)[9:-4]
    add("sdm_" + key, pd.read_csv(p).set_index("id").loc[train.id.to_numpy(), "is_fraud"].to_numpy(),
        pd.read_csv(os.path.join(d, f"pair_test_{key}.csv")).set_index("id").loc[test.id.to_numpy(), "is_fraud"].to_numpy())
for p in sorted(glob.glob(os.path.join(D("wguesdon__s6e11-tree-ensemble-predictions"), "*.npz"))):
    nm = os.path.basename(p)[:-4]
    if nm == "oof_stack_reference":
        continue
    z = np.load(p)
    assert (z["train_id"] == train.id.to_numpy()).all() and (z["test_id"] == test.id.to_numpy()).all()
    add("wgd_" + nm, z["seed_oof"].mean(1) if "seed_oof" in z.files else z["oof"], z["fold_test"].mean(0))
d = D("goodpjw2008__s6e11-target-first-gpt2-seed-2026")
add("gpl_gpt2_s2026", np.load(os.path.join(d, "gpt2_s2026_oof_5fold.npy")), np.load(os.path.join(d, "gpt2_s2026_test_5fold.npy")))
d = D("goodpjw2008__s6e11-compact-lm-seed7")
add("gpl_lm7", np.load(os.path.join(d, "lm7_oof_5fold.npy")), np.load(os.path.join(d, "lm7_test_5fold.npy")))
add("gpl_megalm", np.load(os.path.join(d, "megalm_oof_sha181c.npy")), np.load(os.path.join(d, "megalm_test_sha3168.npy")))
d = D("nilanjansaha123__96-key-digit-trie-gpt-2-full-refit-hybrid")
d = os.path.join(d, "preds") if os.path.isdir(os.path.join(d, "preds")) else d
for p in sorted(glob.glob(os.path.join(d, "*_oof.npy"))):
    key = os.path.basename(p)[:-8]
    add("nil_" + key, np.load(p), np.load(os.path.join(d, key + "_full.npy")))
n_pub = len(members)
for name, o, t in K10.load_pairs(N, NT, "", y, folds):
    add("own_" + name, o, t)
print(f"{n_pub} public + {len(members) - n_pub} own members")

for bad in ("skx_stacking_exp008", "sub_stack"):
    members.pop(bad, None)
names = list(members)
auc = np.array([roc_auc_score(y, members[n][0]) for n in names])
O = np.stack([members[n][0] for n in names], 1).astype(np.float32)
T = np.stack([members[n][1] for n in names], 1).astype(np.float32)
os.makedirs(os.path.join(ROOT, "artifacts"), exist_ok=True)
np.savez(os.path.join(ROOT, "artifacts", "mega_pool.npz"), O=O, T=T, names=np.array(names), auc=auc)
print("saved", O.shape, T.shape)
order = np.argsort(-auc)
print("top 25 by OOF AUC:", [(names[i], round(float(auc[i]), 6)) for i in order[:25]])
sus = [(n, round(float(a), 6)) for n, a in zip(names, auc) if re.search(r"stack|blend|ens|nested|distil|_pl_|pseudo|teach|caruana|bm_|hill|avg|mean|rank", n)]
print(len(sus), "names that look like blends / distillation / pseudo-labels:", sus)
