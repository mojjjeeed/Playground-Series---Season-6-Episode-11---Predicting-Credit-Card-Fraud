"""S6E11 feature lab — keys, out-of-fold target encodings, token-pooled rates and the additive GLM.

Why these features: the competition rows were sampled from a GPT-2 (GReaT) that wrote the label first and then every field
token by token given the label (temperature ~0.7). So every distinct value, and every digit / BPE token a number was written
with, has its own fraud rate, and the log-odds are close to additive over fields (a naive-Bayes shape) with a few
interactions. Public analyses this builds on: goodpjw2008 (digit keys), megayak (label-first picture, boosting from a GLM,
token rates pooled across fields, value counts), areebbb (leading digits), bulsahkecici (GPT-2 token keys).

Everything here is label-free except `encode` / `gen` / `pack`, which only ever read the labels of the rows passed as `a`.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

TARGET = "is_fraud"
NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
        "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
        "merchant_risk_score", "prior_disputes"]
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score",
          "merchant_risk_score"]
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
         "is_ai_generated_scam_attempt"]
FEATS = NUMS + FLAGS + CATS
POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]   # written with 2 decimals
POOL1 = ["velocity_score", "merchant_risk_score"]                                                # written with 1 decimal
# field pairs whose label effect is not additive (candidates; kept only if they pass the G test below). "q:" = deciles.
JOINT = [("j_category_risk", ("merchant_category", "merchant_risk_score")),
         ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
         ("j_category_amount", ("merchant_category", "q:amount_usd")),
         ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
         ("j_category_age", ("merchant_category", "customer_age")),
         ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
         ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
         ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
         ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
         ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
         ("j_age_cardage", ("customer_age", "card_age_months")),
         ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
         ("j_txn_age", ("txn_count_last_24h", "customer_age"))]


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_lr(X, y, C, tol=1e-7):
    """L2 logistic regression solved to convergence: Newton-Cholesky, and L-BFGS run long if Newton reports an
    ill-conditioned Hessian (an early-stopped solver gives machine-dependent coefficients)."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = LogisticRegression(C=C, max_iter=300, tol=tol, solver="newton-cholesky").fit(X, y)
    if any("ill-conditioned" in str(x.message) or "failed to converge" in str(x.message) for x in w):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=C, max_iter=5000, tol=1e-8, solver="lbfgs").fit(X, y)
    return m


def float_strings(s):
    """A float exactly as GReaT wrote it and as the CSV stores it: Python's str(float)."""
    return np.array([str(float(v)) for v in s], dtype=object)


class Lab:
    """All label-free tables over train + test rows (train first), and the fold-wise encoders."""

    def __init__(self, train, test, tokenizer=None, n_folds=5, fold_seed=42, log=print):
        self.log = log
        self.ntr, self.nte = len(train), len(test)
        self.n = self.ntr + self.nte
        self.y = train[TARGET].astype(int).to_numpy()
        self.TEST = np.arange(self.ntr, self.n)
        full = pd.concat([train[FEATS], test[FEATS]], ignore_index=True)
        for c in FLAGS:
            full[c] = full[c].astype(np.int8)
        self.full = full
        self.FOLDS = list(StratifiedKFold(n_folds, shuffle=True, random_state=fold_seed).split(np.zeros(self.ntr), self.y))
        self.fold_id = np.zeros(self.ntr, np.int8)
        for k, (_, b) in enumerate(self.FOLDS):
            self.fold_id[b] = k
        self._keys(tokenizer)
        self._joint()
        self._views()

    # ------------------------------------------------------------------ keys
    def _keys(self, tok):
        full, K = self.full, {}
        for c in FEATS:
            K[f"v_{c}"] = full[c].astype(str).to_numpy() if c in CATS else full[c].to_numpy()
        for c in FLOATS:
            k = np.rint(full[c].to_numpy(np.float64) * 100).astype(np.int64)          # the value in cents, exact
            i = k // 100
            ln = np.ones(len(i), np.int64)
            ln[i > 0] = np.floor(np.log10(i[i > 0])).astype(np.int64) + 1
            K[f"cents_{c}"], K[f"int_{c}"], K[f"ten_{c}"], K[f"dec_{c}"] = k % 100, i, k // 1000, k // 10
            K[f"l1_{c}"] = ln * 10 + i // 10 ** (ln - 1)                              # length + leading digit
            K[f"l2_{c}"] = ln * 100 + i // 10 ** np.maximum(ln - 2, 0)                # length + two leading digits
        self.STR = self.TOK = None
        if tok is not None:
            self.STR, self.TOK = {}, {}
            for c in FLOATS:
                s = pd.Series(float_strings(full[c]))
                u = s.unique()
                t = s.map(dict(zip(u, [e.tokens for e in tok.encode_batch([" " + v for v in u])])))
                self.STR[c], self.TOK[c] = s, t
                K[f"t1_{c}"] = t.str[0].to_numpy()
                K[f"t2_{c}"] = t.map(lambda z: z[1] if len(z) > 1 else "").to_numpy()
                K[f"tl_{c}"] = t.str[-1].to_numpy()
                K[f"tn_{c}"] = t.str.len().to_numpy()
        codes = {n: pd.factorize(pd.Series(v))[0].astype(np.int32) for n, v in K.items()}
        # a constant key (e.g. the 2nd GPT-2 token of a number below 100 is always ".") encodes nothing but the inner-fold prior
        self.KNAMES = [n for n in K if codes[n].max() > 0]
        self.KMAT = np.column_stack([codes[n] for n in self.KNAMES])
        self.NBASE = self.KMAT.shape[1]            # plain trees use the first NBASE keys; joint keys come after
        self.log(f"keys: {self.NBASE} per-field keys" + ("" if tok is not None else " (no tokenizer: token keys skipped)"))

    def _jcol(self, c):
        return pd.qcut(self.full[c[2:]], 10, labels=False, duplicates="drop") if c.startswith("q:") else self.full[c]

    def _joint(self, keep_ratio=1.2):
        """Keep a pair only if the observed fraud rates per cell reject the additive (two-marginal) model: G > 1.2 * df."""
        y, ntr, rows, add_cols = self.y, self.ntr, [], []
        for name, cols in JOINT:
            k = np.zeros(self.n, np.int64)
            add = np.full(ntr, -(len(cols) - 1) * logit(y.mean()))
            dof = 0
            for c in cols:
                u = pd.factorize(self._jcol(c))[0]
                k = k * (u.max() + 1) + u
                ut = u[:ntr]
                add += logit(np.bincount(ut, weights=y, minlength=u.max() + 1) / np.maximum(np.bincount(ut, minlength=u.max() + 1), 1))[ut]
                dof += u.max()
            code = pd.factorize(k)[0].astype(np.int32)
            kt = code[:ntr]
            s, n = np.bincount(kt, weights=y, minlength=code.max() + 1), np.bincount(kt, minlength=code.max() + 1)
            r = np.bincount(kt, weights=1 / (1 + np.exp(-add)), minlength=code.max() + 1) / np.maximum(n, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(s > 0, s * np.log(s / (n * r)), 0) + np.where(n > s, (n - s) * np.log((n - s) / (n * (1 - r))), 0)
            G, df = 2 * np.nansum(g), (n > 0).sum() - 1 - dof
            rows.append(dict(key=name, cells=int((n > 0).sum()), G=G, df=df, kept=G > keep_ratio * df))
            if G > keep_ratio * df:
                add_cols.append((name, code))
        self.joint_table = pd.DataFrame(rows).set_index("key")
        if add_cols:
            self.KMAT = np.column_stack([self.KMAT] + [c for _, c in add_cols])
            self.KNAMES += [n for n, _ in add_cols]
        self.NCAT = self.KMAT.max(0).astype(np.int64) + 1
        self.log(f"joint keys kept: {[n for n, _ in add_cols]} -> {self.KMAT.shape[1]} keys")

    def _views(self):
        full = self.full
        raw = full[NUMS + FLAGS].copy()
        for c in CATS:
            raw[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
        for c in FLOATS:
            raw[f"cents_{c}"] = (np.rint(full[c].to_numpy(np.float64) * 100).astype(np.int64) % 100).astype(np.int16)
        self.RAW_COLS = list(raw.columns)
        self.RAWV = raw.to_numpy(np.float32)
        self.CAT_IDX = [self.RAW_COLS.index(c) for c in CATS]
        # how many rows (train + test) share each key's value: the generator's own frequency p(x), and how far an encoding can be trusted
        self.KCNT = np.column_stack([np.bincount(self.KMAT[:, j])[self.KMAT[:, j]] for j in range(self.KMAT.shape[1])]).astype(np.float32)
        self.CNT = np.column_stack([full[c].map(full[c].value_counts()).to_numpy() for c in NUMS]).astype(np.float32)
        self.BASE = np.hstack([full[FLAGS].to_numpy(np.float32), pd.get_dummies(full[CATS].astype(str), dtype=np.float32, drop_first=True).to_numpy()])
        self.GROUPS = self.MARKOV = None
        if self.TOK is not None:
            dec = lambda c: self.STR[c].str.split(".").str[1].astype(str)                          # noqa: E731
            lit = lambda c: self.TOK[c].map(lambda t: t[t.index(".") - 1] if "." in t else t[-1])  # noqa: E731
            self.GROUPS = []
            for mem, fn in [(POOL2, dec), (POOL2, lambda c: dec(c).str[0]), (POOL1, dec), (POOL1, lit)]:
                v = pd.concat([fn(c) for c in mem], ignore_index=True)
                self.GROUPS.append(pd.factorize(v)[0].astype(np.int32).reshape(len(mem), -1).T.copy())
            self.MARKOV = [pd.factorize(lit(c) + "|" + dec(c))[0].astype(np.int32) for c in POOL2]

    # ------------------------------------------------------------------ encoders (labels of rows `a` only)
    def _inner(self, a, inner, seed):
        return list(StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a)), self.y[a]))

    def encode(self, a, others, smooth=20.0, inner=5, seed=0, cols=None):
        """Smoothed fraud rate of every key. Rows `a`: cross-fitted on an inner split (no row sees its own label).
        Every index array in `others` (held-out rows, test rows): encoded from all rows of `a`."""
        cols = range(self.KMAT.shape[1]) if cols is None else cols
        ya = self.y[a].astype(np.float64)
        Ka = self.KMAT[a]
        Ea = np.zeros((len(a), len(cols)), np.float32)
        Eo = [np.zeros((len(o), len(cols)), np.float32) for o in others]
        Ko = [self.KMAT[o] for o in others]
        folds = self._inner(a, inner, seed)
        for jj, j in enumerate(cols):
            nc, kj = int(self.NCAT[j]), Ka[:, j]
            for i, o in folds:
                p = ya[i].mean()
                Ea[o, jj] = ((np.bincount(kj[i], weights=ya[i], minlength=nc) + p * smooth) / (np.bincount(kj[i], minlength=nc) + smooth))[kj[o]]
            r = (np.bincount(kj, weights=ya, minlength=nc) + ya.mean() * smooth) / (np.bincount(kj, minlength=nc) + smooth)
            for E, K in zip(Eo, Ko):
                E[:, jj] = r[K[:, j]]
        return Ea, Eo

    def _gen_rates(self, i, o, m0=50.0, m1=2000.0, m2=200.0):
        """Decimal / last-integer token rates pooled over the fields one language model wrote, each field's rate shrunk
        toward the pooled rate, and a within-number Markov key (last integer token, decimals) shrunk toward the field rate."""
        yi = self.y[i].astype(np.float64)
        prior, cols, field0 = yi.mean(), [], []
        for g, C in enumerate(self.GROUPS):
            nc = int(C.max()) + 1
            s = [np.bincount(C[i, j], weights=yi, minlength=nc) for j in range(C.shape[1])]
            n = [np.bincount(C[i, j], minlength=nc) for j in range(C.shape[1])]
            pool = (sum(s) + prior * m0) / (sum(n) + m0)
            for j in range(C.shape[1]):
                h = ((s[j] + m1 * pool) / (n[j] + m1))[C[o, j]]
                cols.append(h)
                if g == 0:
                    field0.append(h)
        for j, M in enumerate(self.MARKOV):
            nc = int(M.max()) + 1
            s, n = np.bincount(M[i], weights=yi, minlength=nc), np.bincount(M[i], minlength=nc)
            cols.append((s[M[o]] + m2 * field0[j]) / (n[M[o]] + m2))
        return np.column_stack(cols).astype(np.float32)

    def gen(self, a, others, inner=5, seed=0):
        Ga = None
        for i, o in self._inner(a, inner, seed):
            E = self._gen_rates(a[i], a[o])
            Ga = np.zeros((len(a), E.shape[1]), np.float32) if Ga is None else Ga
            Ga[o] = E
        return Ga, [self._gen_rates(a, o) for o in others]

    def pack(self, a, others, seed=0, smooth=20.0, C=0.3, extra=None):
        """Encodings + the additive GLM for one training set `a`. Returns a dict with
        Ea / Eo: encodings (all keys) of the rows `a` (cross-fitted) and of each index array in `others`;
        za / zo: the GLM's logit for the same rows (the starting score of every boosted member).
        extra: optional (Xa, [Xo...]) of additional standardized linear inputs for the GLM (e.g. language-model evidence)."""
        Ea, Eo = self.encode(a, others, smooth=smooth, seed=seed)
        La, Lo = logit(Ea), [logit(E) for E in Eo]
        if self.GROUPS is not None:
            Ga, Go = self.gen(a, others, seed=seed)
            La, Lo = np.hstack([La, logit(Ga)]), [np.hstack([L, logit(G)]) for L, G in zip(Lo, Go)]
        if extra is not None:
            La, Lo = np.hstack([La, extra[0]]), [np.hstack([L, X]) for L, X in zip(Lo, extra[1])]
        mu, sd = La.mean(0), La.std(0) + 1e-9
        design = lambda L, idx: np.hstack([(L - mu) / sd, self.BASE[idx]])                           # noqa: E731
        m = fit_lr(design(La, a), self.y[a], C)
        return dict(Ea=Ea, Eo=Eo, za=m.decision_function(design(La, a)), zo=[m.decision_function(design(L, o)) for L, o in zip(Lo, others)])

    # ------------------------------------------------------------------ model inputs
    def view(self, kind, idx, E=None):
        """joint: raw + every encoding (joint keys included) + every key's count | te: raw + per-field encodings + counts
        | raw: raw + value counts of the numbers (no label statistics at all)."""
        if kind == "raw":
            return np.hstack([self.RAWV[idx], self.CNT[idx]])
        if kind == "te":
            return np.hstack([self.RAWV[idx], E[:, :self.NBASE], self.KCNT[idx, :self.NBASE]])
        return np.hstack([self.RAWV[idx], E, self.KCNT[idx]])
