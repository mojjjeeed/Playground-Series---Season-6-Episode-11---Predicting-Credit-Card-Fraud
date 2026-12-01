"""Neural level-2: frozen L2-LR logit (as in K17) + a small zero-initialised MLP on (member rank-logits, raw features).

Nested on the standard 5 folds: the LR and the MLP see only the 4 fit folds. Fixed settings, no early stopping on the
scored fold; AUC is printed after every epoch for all folds so that one common epoch count can be chosen.
Run with:  .venv/bin/python -I src/K20_NN_Stacker.py
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src = open(os.path.join(ROOT, "src", "K17_Mega_Stack.py")).read().split("suspect = re.compile")[0]
g = {"__file__": os.path.join(ROOT, "src", "K17_Mega_Stack.py"), "__name__": "k17"}
exec(compile(src, g["__file__"], "exec"), g)
y, f, keep, OUT, N, NT = g["y"], g["f"], g["keep"], g["OUT"], g["N"], g["NT"]
Xo, Xt = g["transform"](g["O"][:, keep], "ranklogit"), g["transform"](g["T"][:, keep], "ranklogit")

tr = pd.read_csv(os.path.join(ROOT, "train.csv")).drop(columns=["id", "is_fraud"])
te = pd.read_csv(os.path.join(ROOT, "test.csv")).drop(columns=["id"])
both = pd.concat([tr, te], ignore_index=True)
num = both.select_dtypes(include=["number", "bool"]).astype(float)
cat = both.drop(columns=num.columns)
num = (num.rank(pct=True) - 0.5) * 3.46                                   # roughly unit variance
R = np.hstack([num.to_numpy(), pd.get_dummies(cat.astype(str)).to_numpy(float)]).astype(np.float32)
R = np.nan_to_num(R)
Ro, Rt = R[:N], R[N:]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
EPOCHS, SEEDS, BS = 8, 3, 4096
print(f"members {Xo.shape[1]} | raw {Ro.shape[1]} | device {dev}", flush=True)

oof = {v: np.zeros((EPOCHS, N)) for v in ["members", "members+raw"]}
test = {v: np.zeros((EPOCHS, NT)) for v in oof}
base_oof = np.zeros(N)
for k in range(5):
    t0 = time.time()
    a, b = f != k, f == k
    mu, sd = Xo[a].mean(0), Xo[a].std(0) + 1e-9
    Za, Zb, Zt = (Xo[a] - mu) / sd, (Xo[b] - mu) / sd, (Xt - mu) / sd
    A = np.hstack([Za, np.ones((len(Za), 1), np.float32)])
    w = g["newton"](A, y[a].astype(np.float64), 50)
    del A
    off = {n: (M @ w[:-1].astype(np.float32) + np.float32(w[-1])) for n, M in [("a", Za), ("b", Zb), ("t", Zt)]}
    base_oof[b] = off["b"]
    ya = torch.tensor(y[a].astype(np.float32), device=dev)
    for v in oof:
        raw = v.endswith("raw")
        tens = lambda M, r: torch.tensor(np.hstack([M, r]) if raw else M, device=dev)   # noqa: E731
        A, B, C = tens(Za, Ro[a]), tens(Zb, Ro[b]), tens(Zt, Rt)
        oa, ob, ot = (torch.tensor(off[n], device=dev) for n in ["a", "b", "t"])
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(A.shape[1], 64), torch.nn.SiLU(),
                                      torch.nn.Dropout(0.2), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                      torch.nn.Linear(64, 1))
            torch.nn.init.zeros_(net[-1].weight)
            torch.nn.init.zeros_(net[-1].bias)
            net.to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * (len(ya) // BS))
            for ep in range(EPOCHS):
                net.train()
                perm = torch.randperm(len(ya)).to(dev)
                for s in range(len(ya) // BS):
                    i = perm[s * BS:(s + 1) * BS]
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(oa[i] + net(A[i]).squeeze(1), ya[i])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
                net.eval()
                with torch.no_grad():
                    pb = torch.cat([net(c).squeeze(1) for c in B.split(50_000)]) + ob
                    pt = torch.cat([net(c).squeeze(1) for c in C.split(50_000)]) + ot
                oof[v][ep][b] += pb.cpu().numpy() / SEEDS
                test[v][ep] += pt.cpu().numpy() / SEEDS / 5
        del A, B, C
    print(f"fold {k}: LR {roc_auc_score(y[b], base_oof[b]):.6f} | "
          + " | ".join(f"{v} " + " ".join(f"{(roc_auc_score(y[b], oof[v][e][b]) - roc_auc_score(y[b], base_oof[b])) * 1e5:+.1f}" for e in range(EPOCHS)) for v in oof)
          + f" (x1e-5, by epoch) {time.time() - t0:.0f}s", flush=True)

print(f"LR base CV {roc_auc_score(y, base_oof):.6f}")
for v in oof:
    print(v, "CV by epoch", " ".join(f"{roc_auc_score(y, oof[v][e]):.6f}" for e in range(EPOCHS)))
    np.save(os.path.join(OUT, f"nn_{v}_oof.npy"), oof[v])
    np.save(os.path.join(OUT, f"nn_{v}_test.npy"), test[v])
np.save(os.path.join(OUT, "nn_base_oof.npy"), base_oof)
