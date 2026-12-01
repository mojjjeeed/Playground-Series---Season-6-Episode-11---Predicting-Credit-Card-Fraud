"""Local prototype: validate our own GLM -> GLM-boost implementation (zoo_lib) on the real folds before it goes to Kaggle,
and test one new idea: feeding the language model's per-field evidence into the GLM / the booster.

Usage: python src/15_proto_glm_boost.py [--folds 0,1,2,3,4] [--lm 0|1] [--tag name]
Writes oof/proto_<tag>_{glm,gb}_oof.npy when all five folds ran.
"""
import argparse, os, sys, time, glob
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import zoo_lib as Z

ap = argparse.ArgumentParser()
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--lm", type=int, default=0)        # 1: add the GPT-2 per-field LLRs (out of fold) to the GLM and the booster
ap.add_argument("--tag", default="base")
ap.add_argument("--threads", type=int, default=10)
a_ = ap.parse_args()
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)   # noqa: E731

tr = pd.read_csv(f"{ROOT}/train.csv"); te = pd.read_csv(f"{ROOT}/test.csv")
tok = Tokenizer.from_file(glob.glob(f"{ROOT}/external/output/mojjeed__s6e11-k9-*/hf/*tokenizer.json")[0])
lab = Z.Lab(tr, te, tok, log=log)
y, NTR = lab.y, lab.ntr
print(lab.joint_table.round(1).to_string())

LMF = None
if a_.lm:
    # per-field LLR [n, 24] of our own target-first GPT-2: train rows from the fold model that did not see them, test = fold mean
    P = f"{ROOT}/external/output/mojjeed__s6e11-k9-tf5-f01234/parts"
    F = np.zeros((lab.n, 24), np.float32)
    for k in range(5):
        idx = np.load(f"{P}/gpt2tffields_f{k}_val_idx.npy")
        F[idx] = np.load(f"{P}/gpt2tffields_f{k}_oof.npy")
        F[NTR:] += np.load(f"{P}/gpt2tffields_f{k}_test.npy") / 5
    LMF = np.hstack([F, F.sum(1, keepdims=True)])
    log("LM field evidence loaded", LMF.shape, "sum-of-fields AUC", round(roc_auc_score(y, LMF[:NTR, -1]), 6))

LGB = dict(n_estimators=20000, learning_rate=0.02, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.5, reg_lambda=1.0, max_bin=255, verbose=-1, n_jobs=a_.threads, random_state=42)
folds = [int(k) for k in a_.folds.split(",")]
oof_glm, oof_gb = np.zeros(NTR), np.zeros(NTR)
for f in folds:
    a, b = lab.FOLDS[f]
    t = time.time()
    extra = None
    if LMF is not None:
        mu, sd = LMF[a].mean(0), LMF[a].std(0) + 1e-9
        extra = ((LMF[a] - mu) / sd, [(LMF[b] - mu) / sd])
    pk = lab.pack(a, [b], seed=0, extra=extra)
    za, zb = pk["za"], pk["zo"][0]
    oof_glm[b] = zb
    log(f"fold {f}: GLM AUC {roc_auc_score(y[b], zb):.6f} ({time.time() - t:.0f}s)")
    Xa, Xb = lab.view("joint", a, pk["Ea"]), lab.view("joint", b, pk["Eo"][0])
    if LMF is not None:
        Xa, Xb = np.hstack([Xa, LMF[a]]), np.hstack([Xb, LMF[b]])
    m = lgb.LGBMClassifier(**LGB)
    m.fit(Xa, y[a], init_score=za, eval_set=[(Xb, y[b])], eval_init_score=[zb], eval_metric="auc",
          categorical_feature=lab.CAT_IDX, callbacks=[lgb.early_stopping(300, verbose=False)])
    oof_gb[b] = zb + m.predict(Xb, raw_score=True)
    log(f"fold {f}: GLM-boost AUC {roc_auc_score(y[b], oof_gb[b]):.6f} ({m.best_iteration_} trees, {time.time() - t:.0f}s, {Xa.shape[1]} features)")
if len(folds) == 5:
    np.save(f"{ROOT}/oof/proto_{a_.tag}_glm_oof.npy", oof_glm); np.save(f"{ROOT}/oof/proto_{a_.tag}_gb_oof.npy", oof_gb)
    log(f"ALL FOLDS [{a_.tag}]: GLM {roc_auc_score(y, oof_glm):.6f} | GLM-boost {roc_auc_score(y, oof_gb):.6f}")
