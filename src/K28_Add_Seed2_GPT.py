"""Does the GPT-2 seed-2 TPU run (mojjeed/s6e11-k13-any-s2: cgpt2anys2 mean / lse, cgpt2lasts2 mean) help the mega stack?

Adds the new members to the 370 kept members and refits the rank-logit L2 stack (lambda 50) on the same 5 folds, then
compares fold by fold with the base all_ranklogit_l50 (CV 0.952700).

Run with:  .venv/bin/python -I src/K28_Add_Seed2_GPT.py
"""
import importlib.util
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("k17", os.path.join(ROOT, "src", "K17_Mega_Stack.py"))
src = open(spec.origin).read().split("suspect = re.compile")[0]
g = {"__file__": spec.origin, "__name__": "k17"}
exec(compile(src, spec.origin, "exec"), g)
y, f, O, T, keep, names, OUT, N, NT = (g[k] for k in ["y", "f", "O", "T", "keep", "names", "OUT", "N", "NT"])

spec10 = importlib.util.spec_from_file_location("k10", os.path.join(ROOT, "src", "K10_Own_Stack.py"))
K10 = importlib.util.module_from_spec(spec10)
spec10.loader.exec_module(K10)
new = [(n, o, t) for n, o, t in K10.gpt_pairs(N, NT) if "s2" in n]
for n, o, t in new:
    print(f"  new member {n:24s} AUC {roc_auc_score(y, o):.6f}", flush=True)
    assert n not in names and np.isfinite(o).all() and np.isfinite(t).all()

per = lambda p: [roc_auc_score(y[f == k], p[f == k]) for k in range(5)]  # noqa: E731
base = np.load(os.path.join(OUT, "all_ranklogit_l50_oof.npy"))
pb = per(base)

Xo = g["transform"](np.column_stack([O[:, keep]] + [o for _, o, _ in new]), "ranklogit")
Xt = g["transform"](np.column_stack([T[:, keep]] + [t for _, _, t in new]), "ranklogit")
oof = g["stack"](Xo, Xt, 50, "all_rl_s2")
pn = per(oof)
print(f"base  CV {roc_auc_score(y, base):.6f} | {' '.join(f'{v:.6f}' for v in pb)}")
print(f"+s2   CV {roc_auc_score(y, oof):.6f} | {' '.join(f'{v:.6f}' for v in pn)}")
print("diff (1e-5):", " ".join(f"{1e5 * (a - b):+.1f}" for a, b in zip(pn, pb)))
