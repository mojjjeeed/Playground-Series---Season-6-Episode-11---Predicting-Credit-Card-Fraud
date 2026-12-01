"""Shared data loading, fixed CV folds, feature engineering and OOF bookkeeping.

Every model notebook imports this so that all OOF predictions are produced on the
*same* folds, which is required for a leak-free ensemble/stack later.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ART = os.path.join(ROOT, "artifacts")
OOF_DIR = os.path.join(ROOT, "oof")
SUB_DIR = os.path.join(ROOT, "submissions")
for d in (ART, OOF_DIR, SUB_DIR):
    os.makedirs(d, exist_ok=True)


def _load_hf_token():
    """Expose tokens from .env as HF_TOKEN / TABPFN_TOKEN (never printed)."""
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        k, _, v = line.strip().partition("=")
        k = k.lower().replace("-", "_")
        if k in ("hugging_face_token", "hf_token") and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = v.strip().strip('"').strip("'")
        elif k == "tabpfn_api_key" and not os.environ.get("TABPFN_TOKEN"):
            os.environ["TABPFN_TOKEN"] = v.strip().strip('"').strip("'")


_load_hf_token()

TARGET = "is_fraud"
N_FOLDS = 5
SEED = 42
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score",
       "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
RAW = NUM + CAT + BOOL


def load():
    train = pd.read_csv(os.path.join(ROOT, "train.csv"))
    test = pd.read_csv(os.path.join(ROOT, "test.csv"))
    for df in (train, test):
        df[BOOL] = df[BOOL].astype(int)
    train[TARGET] = train[TARGET].astype(int)
    return train, test


def load_original():
    """The 20k-row source dataset the competition data was synthesized from (Kaggle: uditjain13/credit-card-fraud-detection-2026).

    Use it only by appending to *training* folds (never to validation) so CV stays comparable across models.
    """
    o = pd.read_csv(os.path.join(ROOT, "original_data", "gh_dataset.csv"))
    for c in BOOL:
        o[c] = o[c].astype(str).str.upper().eq("TRUE").astype(int)
    o[TARGET] = o[TARGET].astype(int)
    return o[RAW + [TARGET]]


def folds(y):
    """Fixed fold assignment, cached to disk so every notebook uses identical splits."""
    path = os.path.join(ART, "folds.npy")
    if os.path.exists(path):
        f = np.load(path)
        assert len(f) == len(y)
        return f
    f = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)):
        f[va] = k
    np.save(path, f)
    return f


def add_features(df):
    """Row-wise features only (no target, no cross-row statistics) -> cannot leak."""
    out = df.copy()
    out["n_risk_flags"] = out[BOOL].sum(1)
    out["log_amount"] = np.log1p(out["amount_usd"])
    out["log_balance"] = np.log1p(out["account_balance_usd"])
    out["amount_to_balance"] = out["amount_usd"] / (out["account_balance_usd"] + 1)
    out["log_hours_since"] = np.log1p(out["hours_since_last_txn"])
    out["is_night"] = out["time_of_day_hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    out["no_auth"] = (out["auth_method"] == "No Authentication").astype(int)
    out["high_risk_merchant"] = out["merchant_category"].isin(["Gift Cards", "Crypto Exchange", "Gaming"]).astype(int)
    out["velocity_x_txn"] = out["velocity_score"] * out["txn_count_last_24h"]
    out["cvv_any"] = (out["cvv_retry_count"] > 0).astype(int)
    return out


FE = ["n_risk_flags", "log_amount", "log_balance", "amount_to_balance", "log_hours_since", "is_night",
      "no_auth", "high_risk_merchant", "velocity_x_txn", "cvv_any"]


def target_encode(tr_col, y_tr, apply_cols, n_inner=5, smooth=20, seed=SEED):
    """Leak-free target encoding.

    Training rows get *inner* out-of-fold encodings (each row is encoded without its own label);
    every frame in `apply_cols` (validation / test) is encoded with the full training-fold statistics.
    """
    prior = y_tr.mean()
    tr_col = pd.Series(np.asarray(tr_col))
    y_tr = pd.Series(np.asarray(y_tr))

    def enc(keys, ys):
        g = ys.groupby(keys).agg(["sum", "count"])
        return (g["sum"] + prior * smooth) / (g["count"] + smooth)

    tr_enc = np.zeros(len(tr_col))
    for itr, iva in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(tr_col, y_tr):
        m = enc(tr_col.iloc[itr].values, y_tr.iloc[itr])
        tr_enc[iva] = tr_col.iloc[iva].map(m).fillna(prior).values
    full = enc(tr_col.values, y_tr)
    return tr_enc, [pd.Series(np.asarray(c)).map(full).fillna(prior).values for c in apply_cols]


def auc(y, p):
    return roc_auc_score(y, p)


def save_oof(name, oof, test_pred, y, fold_ids, extra=None):
    """Save OOF + test predictions and append the score to the leaderboard json."""
    np.save(os.path.join(OOF_DIR, f"{name}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{name}_test.npy"), test_pred)
    fold_scores = [roc_auc_score(y[fold_ids == k], oof[fold_ids == k]) for k in range(N_FOLDS)]
    res = {"model": name, "cv_auc": float(roc_auc_score(y, oof)), "fold_mean": float(np.mean(fold_scores)),
           "fold_std": float(np.std(fold_scores)), "folds": [round(s, 5) for s in fold_scores],
           "time": time.strftime("%Y-%m-%d %H:%M")}
    if extra:
        res.update(extra)
    lb_path = os.path.join(ART, "cv_leaderboard.json")
    lb = json.load(open(lb_path)) if os.path.exists(lb_path) else {}
    lb[name] = res
    json.dump(lb, open(lb_path, "w"), indent=1)
    print(f"[{name}] CV AUC {res['cv_auc']:.5f} | folds {res['folds']} | std {res['fold_std']:.5f}")
    return res


def write_submission(name, test_ids, pred):
    path = os.path.join(SUB_DIR, f"{name}.csv")
    pd.DataFrame({"id": test_ids, TARGET: pred}).to_csv(path, index=False)
    return path
