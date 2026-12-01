"""Two stacker variants vs the all-member rank-logit L2 LR (lambda 50), judged per fold:
  perfold : member OOFs ranked within each fold (removes fold-to-fold calibration drift; test is one model)
  posw4   : frauds weighted 4x in the log-loss
Run with:  .venv/bin/python -I src/K26_Stacker_Variants.py
"""
import os

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src = open(os.path.join(ROOT, "src", "K17_Mega_Stack.py")).read().split("suspect = re.compile")[0]
g = {"__file__": os.path.join(ROOT, "src", "K17_Mega_Stack.py"), "__name__": "k17"}
exec(compile(src, g["__file__"], "exec"), g)
y, f, O, T, keep, OUT, N, NT = g["y"], g["f"], g["O"], g["T"], g["keep"], g["OUT"], g["N"], g["NT"]
base = np.load(os.path.join(OUT, "all_ranklogit_l50_oof.npy"))
nk = np.bincount(f)
lo, hi = 0.5 / nk.min(), 1 - 0.5 / nk.min()


def rl(u):
    u = np.clip(u, lo, hi)
    return np.log(u / (1 - u)).astype(np.float32)


Xg = np.empty((N, len(keep)), np.float32)
Xp = np.empty((N, len(keep)), np.float32)
Xt = np.empty((NT, len(keep)), np.float32)
for c, j in enumerate(keep):
    Xg[:, c] = rl((rankdata(O[:, j]) - 0.5) / N)
    Xt[:, c] = rl((rankdata(T[:, j]) - 0.5) / NT)
    for k in range(5):
        m = f == k
        Xp[m, c] = rl((rankdata(O[m, j]) - 0.5) / m.sum())


def newton_w(X, t, sw, lam, iters=40):
    p = X.shape[1]
    w = np.zeros(p)
    w[-1] = np.log(np.sum(sw * t) / np.sum(sw * (1 - t)))
    pen = np.full(p, lam)
    pen[-1] = 0

    def loss(w):
        s = X @ w.astype(np.float32)
        return float(np.sum(sw * (np.logaddexp(0, s) - t * s)) + 0.5 * np.sum(pen * w * w))

    cur = loss(w)
    for _ in range(iters):
        gr, H = pen * w, np.diag(pen)
        for a in range(0, len(X), 100_000):
            B = X[a:a + 100_000]
            pr = 1 / (1 + np.exp(-(B @ w.astype(np.float32))))
            gr = gr + (B.T @ (sw[a:a + 100_000] * (pr - t[a:a + 100_000])).astype(np.float32)).astype(np.float64)
            Bw = B * np.sqrt(np.clip(sw[a:a + 100_000] * pr * (1 - pr), 1e-7, None))[:, None].astype(np.float32)
            H = H + (Bw.T @ Bw).astype(np.float64)
        step = np.linalg.solve(H, gr)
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


def run(label, Xo, posw, lam=50):
    oof, test = np.zeros(N), np.zeros(NT)
    for k in range(5):
        a, b = f != k, f == k
        mu, sd = Xo[a].mean(0), Xo[a].std(0) + 1e-9
        A = np.hstack([(Xo[a] - mu) / sd, np.ones((a.sum(), 1), np.float32)])
        sw = np.where(y[a] == 1, posw, 1.0)
        w = newton_w(A, y[a].astype(np.float64), sw, lam)
        del A
        coef = (w[:-1] / sd).astype(np.float32)
        shift = w[-1] - float((mu / sd) @ w[:-1])
        oof[b] = Xo[b] @ coef + shift
        test += (Xt @ coef + shift) / 5
    d = [roc_auc_score(y[f == k], oof[f == k]) - roc_auc_score(y[f == k], base[f == k]) for k in range(5)]
    print(f"{label:16s} per-fold vs base " + " ".join(f"{x * 1e5:+5.1f}" for x in d)
          + f" | mean {np.mean(d) * 1e5:+.1f}e-5 | folds up {sum(x > 0 for x in d)}/5", flush=True)
    np.save(os.path.join(OUT, f"{label}_oof.npy"), oof)
    np.save(os.path.join(OUT, f"{label}_test.npy"), test)


run("global_check", Xg, 1.0)          # must reproduce the base (about 0 everywhere)
run("perfold", Xp, 1.0)
run("posw4", Xg, 4.0)
run("perfold_posw4", Xp, 4.0)
