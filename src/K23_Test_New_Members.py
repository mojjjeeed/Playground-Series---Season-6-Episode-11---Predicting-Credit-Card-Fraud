"""Does adding the banks published on 29 Nov improve the all-member rank-logit stack (lambda 50)?

monya1: only oof_logit / test_logit (the documented 34-model stack); oof_prob is a different, unexplained ranking.
Run with:  .venv/bin/python -I src/K23_Test_New_Members.py
"""
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src = open(os.path.join(ROOT, "src", "K17_Mega_Stack.py")).read().split("suspect = re.compile")[0]
g = {"__file__": os.path.join(ROOT, "src", "K17_Mega_Stack.py"), "__name__": "k17"}
exec(compile(src, g["__file__"], "exec"), g)
y, f, O, T, keep, N = g["y"], g["f"], g["O"], g["T"], g["keep"], g["N"]
D = os.path.join(ROOT, "external", "dataset")

new = {}
z = np.load(os.path.join(D, "monya1__s6e11-34m-lm-oof-pack", "monya1_34m_lm_stack.npz"), allow_pickle=False)
new["mon_34m_logit"] = (z["oof_logit"], z["test_logit"])
a = os.path.join(D, "azizdzhon__bpe-token-fraud-10-fold-oof-and-gpt-2-tokenizer")
a = os.path.join(a, "kaggle_dataset") if os.path.isdir(os.path.join(a, "kaggle_dataset")) else a
for n in ["cat", "lgb", "xgb", "lm_dgpt2", "nn_resmlp", "nn_tabm"]:
    new[f"azz_10f_{n}"] = (np.load(os.path.join(a, f"{n}_f10.npy")), np.load(os.path.join(a, f"{n}_f10_test.npy")))
m = os.path.join(D, "megayak__s6e11-target-first-lm")
new["mgk_lm"] = (np.load(os.path.join(m, "lm_oof.npy")), np.load(os.path.join(m, "lm_test.npy")))

No = np.stack([v[0] for v in new.values()], 1).astype(np.float32)
Nt = np.stack([v[1] for v in new.values()], 1).astype(np.float32)
for n, v in new.items():
    print(f"  {n:20s} AUC {roc_auc_score(y, v[0]):.6f}")
Xo, Xt = g["transform"](np.hstack([O[:, keep], No]), "ranklogit"), g["transform"](np.hstack([T[:, keep], Nt]), "ranklogit")
base = np.load(os.path.join(g["OUT"], "all_ranklogit_l50_oof.npy"))
p = g["stack"](Xo, Xt, 50, "plus_new")
d = [roc_auc_score(y[f == k], p[f == k]) - roc_auc_score(y[f == k], base[f == k]) for k in range(5)]
print("vs all_ranklogit_l50: per-fold", " ".join(f"{v:+.1e}" for v in d), f"| overall {roc_auc_score(y, p) - roc_auc_score(y, base):+.1e}")
