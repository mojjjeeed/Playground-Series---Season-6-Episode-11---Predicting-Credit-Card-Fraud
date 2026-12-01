"""Compare equal-weight blends of the K17 stacks, add random-subspace bagging, then write the final file with the zone floor.

Run with:  .venv/bin/python -I src/K18_Blend_Stacks.py
"""
import importlib.util
import os

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("k17", os.path.join(ROOT, "src", "K17_Mega_Stack.py"))
src = open(spec.origin).read().split("suspect = re.compile")[0]          # reuse loading, selection and the solver
g = {"__file__": spec.origin, "__name__": "k17"}
exec(compile(src, spec.origin, "exec"), g)
y, f, O, T, keep, names, OUT = g["y"], g["f"], g["O"], g["T"], g["keep"], g["names"], g["OUT"]


def show(label, p):
    per = [roc_auc_score(y[f == k], p[f == k]) for k in range(5)]
    print(f"{label:34s} CV {roc_auc_score(y, p):.6f} | folds {' '.join(f'{v:.6f}' for v in per)}", flush=True)
    return per


def logit_rank(v):
    u = (rankdata(v) - 0.5) / len(v)
    return np.log(u / (1 - u))


# random-subspace bag: 12 stacks, each on a random 60% of the members
Xo, Xt = g["transform"](O[:, keep], "ranklogit"), g["transform"](T[:, keep], "ranklogit")
rng = np.random.default_rng(1)
bo, bt = 0, 0
for i in range(12):
    idx = np.sort(rng.choice(len(keep), int(0.6 * len(keep)), replace=False))
    o = g["stack"](Xo[:, idx], Xt[:, idx], 50, f"sub{i:02d}")
    bo = bo + logit_rank(o) / 12
    bt = bt + logit_rank(np.load(os.path.join(OUT, f"sub{i:02d}_l50_test.npy"))) / 12
np.save(os.path.join(OUT, "bag_oof.npy"), bo)
np.save(os.path.join(OUT, "bag_test.npy"), bt)
g["stack"](Xo, Xt, 50, "all_ranklogit")


def load(n):
    stem = "bag" if n == "bag" else n
    return (logit_rank(np.load(os.path.join(OUT, f"{stem}_oof.npy"))), logit_rank(np.load(os.path.join(OUT, f"{stem}_test.npy"))))


parts = {n: load(n) for n in ["all_ranklogit_l30", "all_ranklogit_l50", "all_ranklogit_l100", "all_probit_l30",
                              "all_probit_l100", "clean_ranklogit_l100", "clean_probit_l100", "bag"]}
v1 = np.load(os.path.join(ROOT, "submissions", "pooled_v1_oof.npy")).ravel()
blends = {
    "rl50": ["all_ranklogit_l50"],
    "bag": ["bag"],
    "rl50+probit": ["all_ranklogit_l50", "all_probit_l100"],
    "rl50+probit+bag": ["all_ranklogit_l50", "all_probit_l100", "bag"],
    "rl50+probit+bag+clean2": ["all_ranklogit_l50", "all_probit_l100", "bag", "clean_ranklogit_l100", "clean_probit_l100"],
}
for label, ps in blends.items():
    show(label, sum(parts[p][0] for p in ps) / len(ps))
show("previous pooled_v1", v1)
