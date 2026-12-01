"""Pilot: Storyteller-lite on fold 0 (Mac GPU). Train on fold-0 training rows; score a fraud-enriched sample of fold 0
(all frauds + 20k legit; AUC is unaffected by subsampling a class) and compare with the 4-leaf digit LightGBM's OOF
predictions on exactly the same rows."""
import os, sys, time
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7"); os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from storyteller_lite import build_blocks, train_fold, score

EPOCHS = int(os.environ.get("EPOCHS", 4))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LOG = open("artifacts/storyteller_lite_pilot.log", "a")
def log(m):
    print(m, flush=True); LOG.write(m + "\n"); LOG.flush()

blocks, y_all, n_tr, vocab, n_cols = build_blocks("train.csv", "test.csv", "artifacts/st_blocks")
y = y_all; folds = np.load("artifacts/folds.npy")
log(f"blocks {blocks.shape} vocab {vocab} | device {DEV} | epochs {EPOCHS}")
tr_idx, va_idx = np.where(folds != 0)[0], np.where(folds == 0)[0]
rng = np.random.default_rng(0)
ev = np.r_[va_idx[y[va_idx] == 1], rng.choice(va_idx[y[va_idx] == 0], 20000, replace=False)]
ref = np.load("oof/lgbm_digits_h10_oof.npy")[ev]
log(f"eval rows {len(ev)} (fraud {y[ev].sum()}) | 4-leaf digit LGBM on same rows: {roc_auc_score(y[ev], ref):.5f}")
prior = float(np.log(y[tr_idx].mean() / (1 - y[tr_idx].mean())))

def eval_fn(model, ep):
    t = time.time(); s = score(model, blocks[ev], prior, n_orders=2, device=DEV, bs=256)
    blend = roc_auc_score(y[ev], pd.Series(s).rank().values + pd.Series(ref).rank().values)
    log(f"  >> epoch {ep}: storyteller-lite AUC (2 orders) {roc_auc_score(y[ev], s):.5f} | rank-avg with LGBM {blend:.5f} ({time.time()-t:.0f}s)")

BS = int(os.environ.get('BS', 128))
model = train_fold(blocks[tr_idx], y[tr_idx], vocab, EPOCHS, DEV, bs=BS, lr=1e-3, log=log, eval_fn=eval_fn)
torch.save(model.state_dict(), "artifacts/storyteller_lite_fold0.pt")
s8 = score(model, blocks[ev], prior, n_orders=8, device=DEV, bs=256)
log(f"FINAL 8 orders: AUC {roc_auc_score(y[ev], s8):.5f} | rank-avg with LGBM "
    f"{roc_auc_score(y[ev], pd.Series(s8).rank().values + pd.Series(ref).rank().values):.5f}")
np.save("artifacts/storyteller_lite_fold0_eval.npy", np.c_[ev, s8])
