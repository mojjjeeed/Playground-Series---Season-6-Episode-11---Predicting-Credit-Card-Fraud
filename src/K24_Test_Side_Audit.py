"""CV never reads the members' test files. Audit them: each member's agreement with the pool consensus must be about the
same on test as on train, otherwise its test file is misaligned, mismatched or built differently from its OOF.

Run with:  .venv/bin/python -I src/K24_Test_Side_Audit.py
"""
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src = open(os.path.join(ROOT, "src", "K17_Mega_Stack.py")).read().split("suspect = re.compile")[0]
g = {"__file__": os.path.join(ROOT, "src", "K17_Mega_Stack.py"), "__name__": "k17"}
exec(compile(src, g["__file__"], "exec"), g)
O, T, keep, names = g["O"], g["T"], g["keep"], g["names"]
Xo, Xt = g["transform"](O[:, keep], "ranklogit"), g["transform"](T[:, keep], "ranklogit")


def agreement(X):
    Z = (X - X.mean(0)) / X.std(0)
    c = np.median(Z, axis=1) if len(Z) < 100_000 else Z.mean(1)
    c = (c - c.mean()) / c.std()
    return (Z * c[:, None]).mean(0)


a, b = agreement(Xo), agreement(Xt)
gap = (1 - b) - (1 - a)                       # > 0: less like the pool on test than on train
rel = (1 - b) / (1 - a)
print(f"median disagreement train {np.median(1 - a):.5f} test {np.median(1 - b):.5f} | median ratio {np.median(rel):.3f}")
print("most suspicious (test agrees LESS than train):")
for i in np.argsort(-gap)[:15]:
    print(f"  {names[keep[i]]:44s} corr train {a[i]:.5f} test {b[i]:.5f} ratio {rel[i]:.2f}")
bad = [names[keep[i]] for i in range(len(keep)) if gap[i] > 0.005]
print(len(bad), "members with a test-side gap above 0.005:", bad)
