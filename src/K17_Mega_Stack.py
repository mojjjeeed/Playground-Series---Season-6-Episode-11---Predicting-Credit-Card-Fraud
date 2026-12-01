"""L2 logistic stacks over artifacts/mega_pool.npz (public + own same-fold pairs), nested on the standard 5 folds.

Run with:  .venv/bin/python -I src/K17_Mega_Stack.py
"""
import os
import re

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "artifacts", "mega")
os.makedirs(OUT, exist_ok=True)
z = np.load(os.path.join(ROOT, "artifacts", "mega_pool.npz"))
O, T, names, auc = z["O"], z["T"], z["names"].astype(str), z["auc"]
y = pd.read_csv(os.path.join(ROOT, "train.csv"), usecols=["is_fraud"]).is_fraud.astype(int).to_numpy()
N, NT = len(y), len(T)
f = np.zeros(N, np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    f[va] = k


def transform(M, kind):
    out = np.empty(M.shape, np.float32)
    for j in range(M.shape[1]):
        u = (rankdata(M[:, j]) - 0.5) / len(M)
        out[:, j] = ndtri(u) if kind == "probit" else np.log(u / (1 - u))
    return out


# keep AUC >= 0.945, drop near-duplicates (probit-rank correlation >= 0.9995), best first
cand = [j for j in np.argsort(-auc, kind="stable") if auc[j] >= 0.945]
S = transform(O[np.sort(np.random.default_rng(0).choice(N, 100_000, replace=False))][:, cand], "probit").astype(np.float64)
S = (S - S.mean(0)) / S.std(0)
C = S.T @ S / len(S)
sel = []
for i in range(len(cand)):
    if all(C[i, j] < 0.9995 for j in sel):
        sel.append(i)
keep = np.array([cand[i] for i in sel])
print(f"{len(names)} members -> {len(cand)} with AUC>=0.945 -> {len(keep)} after de-duplication", flush=True)


def newton(X, t, lam, iters=40):
    n, p = X.shape
    w = np.zeros(p)
    w[-1] = np.log(t.mean() / (1 - t.mean()))                       # last column is the intercept
    pen = np.full(p, lam)
    pen[-1] = 0

    def loss(w):
        s = X @ w.astype(np.float32)
        return float(np.sum(np.logaddexp(0, s) - t * s, dtype=np.float64) + 0.5 * np.sum(pen * w * w))

    cur = loss(w)
    for _ in range(iters):
        g, H = pen * w, np.diag(pen)
        for a in range(0, n, 100_000):
            B = X[a:a + 100_000]
            pr = 1 / (1 + np.exp(-(B @ w.astype(np.float32))))
            g = g + (B.T @ (pr - t[a:a + 100_000]).astype(np.float32)).astype(np.float64)
            Bw = B * np.sqrt(np.clip(pr * (1 - pr), 1e-7, None))[:, None].astype(np.float32)
            H = H + (Bw.T @ Bw).astype(np.float64)
        step = np.linalg.solve(H, g)
        a = 1.0
        while True:
            new = loss(w - a * step)
            if new <= cur or a < 1e-3:
                break
            a /= 2
        w = w - a * step
        done = cur - new < 1e-3
        cur = new
        if done:
            break
    return w


def stack(Xo, Xt, lam, label):
    oof, test = np.zeros(N), np.zeros(NT)
    for k in range(5):
        a, b = f != k, f == k
        mu, sd = Xo[a].mean(0), Xo[a].std(0) + 1e-9
        A = np.hstack([(Xo[a] - mu) / sd, np.ones((a.sum(), 1), np.float32)])
        w = newton(A, y[a].astype(np.float64), lam)
        del A
        coef = (w[:-1] / sd).astype(np.float32)
        shift = w[-1] - float((mu / sd) @ w[:-1])
        oof[b] = Xo[b] @ coef + shift
        test += (Xt @ coef + shift) / 5
    per = [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]
    print(f"{label:34s} lam {lam:6.0f} | CV {roc_auc_score(y, oof):.6f} | folds {' '.join(f'{v:.6f}' for v in per)}", flush=True)
    np.save(os.path.join(OUT, f"{label}_l{int(lam)}_oof.npy"), oof)
    np.save(os.path.join(OUT, f"{label}_l{int(lam)}_test.npy"), test)
    return oof


suspect = re.compile(r"distil|_pl_|pseudo|caruana|basemargin|10f_|teacher")
clean = np.array([j for j in keep if not suspect.search(names[j])])
print(f"without distilled / pseudo-labelled / 10-fold members: {len(clean)}", flush=True)
for kind in ["probit", "ranklogit"]:
    Xo, Xt = transform(O[:, keep], kind), transform(T[:, keep], kind)
    for lam in [30, 100, 300, 1000]:
        stack(Xo, Xt, lam, f"all_{kind}")
    idx = np.array([i for i, j in enumerate(keep) if j in set(clean)])
    for lam in [100, 300]:
        stack(Xo[:, idx], Xt[:, idx], lam, f"clean_{kind}")
    del Xo, Xt
