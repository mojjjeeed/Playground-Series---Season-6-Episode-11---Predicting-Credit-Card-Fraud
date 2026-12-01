"""Digit keys + per-value target encodings (after G. Mamarin's public S6E11 notebook, LB 0.95095).

Why it works here: the data was written token-by-token by a language model, so the exact value of a number and its
digits carry label signal that a smooth numeric split cannot see.

Leak control: `fold_features` is called once per CV fold with the fold's *training* rows only. sklearn's
TargetEncoder.fit_transform cross-fits the training rows internally (each row is encoded without its own label);
validation/test rows are encoded with statistics from the training rows only.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
          "account_balance_usd", "velocity_score", "merchant_risk_score"]


def digit_keys(frame):
    """Seven row-wise keys per float column, from the value rounded to cents (no labels involved)."""
    out = {}
    for name in FLOATS:
        k = np.rint(100 * frame[name].to_numpy(dtype=np.float64)).astype(np.int64)
        integer = k // 100
        length = np.ones(len(k), dtype=np.int64)
        pos = integer > 0
        length[pos] = np.floor(np.log10(integer[pos])).astype(np.int64) + 1
        out["cent_" + name] = k % 100
        out["integer_" + name] = integer
        out["tens_" + name] = k // 1000
        out["tenths_" + name] = k // 10
        out["leading1_" + name] = integer // np.power(10, length - 1)
        out["leading2_" + name] = integer // np.power(10, np.maximum(length - 2, 0))
        out["length_" + name] = length
    return pd.DataFrame(out, index=frame.index)


def fold_features(fit_frame, fit_y, other_frames, raw_cols, cat_cols, smooth=20.0, seed=0):
    """Return [fit_X, *other_X] DataFrames: raw columns (categoricals ordinal-coded) + cent keys + TE features."""
    frames = [fit_frame[raw_cols].reset_index(drop=True)] + [f[raw_cols].reset_index(drop=True) for f in other_frames]
    keys = [digit_keys(f) for f in frames]
    key_cols = [("value_" + c, [f[c] for f in frames]) for c in raw_cols]
    key_cols += [("digit_" + c, [k[c] for k in keys]) for c in keys[0].columns]
    te = [{} for _ in frames]
    for name, series in key_cols:
        arrs = [s.astype(str).to_numpy().reshape(-1, 1) if s.dtype == object or str(s.dtype) in ("str", "string", "category")
                else s.to_numpy().reshape(-1, 1) for s in series]
        enc = TargetEncoder(target_type="binary", smooth=smooth, cv=5, shuffle=True, random_state=seed)
        te[0]["te_" + name] = enc.fit_transform(arrs[0], fit_y).ravel().astype(np.float32)
        for j in range(1, len(frames)):
            te[j]["te_" + name] = enc.transform(arrs[j]).ravel().astype(np.float32)
    cats_sorted = {c: sorted(frames[0][c].astype(str).unique()) for c in cat_cols}
    out = []
    for j, f in enumerate(frames):
        X = f.copy()
        for c in cat_cols:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats_sorted[c]).codes.astype(np.int16)
        for c in raw_cols:
            if X[c].dtype == bool:
                X[c] = X[c].astype(np.int8)
        cents = {c: keys[j][c].to_numpy(dtype=np.float32) for c in keys[j] if c.startswith("cent_")}
        X = pd.concat([X, pd.DataFrame(cents), pd.DataFrame(te[j])], axis=1)
        out.append(X.astype(np.float32))
    return out
