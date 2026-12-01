# %% [markdown]
# # K13 · Compact-format language model on a TPU v5e-8 (pure JAX)
#
# Our GPT-2 "Storyteller" (K9) writes a row as natural text: 224 tokens, of which only ~40 carry a value; the rest spell
# `, column_name is` and are predicted at random (the field order is shuffled). This version keeps GPT-2's weights and its value
# tokens but uses the compact row format published by megayak (S6E11 target-first LM):
#
# * one learned token per column replaces `column_name is` and `, ` (224 → ~66 tokens per row);
# * the softmax covers only the value tokens that occur, plus `END` (the target after a value's last token);
# * column tokens are inputs, never targets: their order is our own shuffle and holds no information.
#
# Two ways to use the label (Chris Deotte, S6E10):
# * `target_first` — the label token comes first; score = log p(row | fraud) − log p(row | legit) over K field orders;
# * `anywhere` — the label is one more field at a random position (how GReaT itself writes rows). Read out as `any`
#   (whole-row likelihood ratio, label at a random position) and as `last` (the model reads every field, then predicts the label).
#
# Same split as every other own model: `StratifiedKFold(5, shuffle=True, random_state=42)`. Outputs have K9's file format.

# %%
import os, sys, json, time, math, subprocess, importlib.util, urllib.request, struct
from pathlib import Path

CFG = dict(
    MODE="target_first",       # "target_first" | "anywhere"
    BASE="gpt2",               # "gpt2" | "gpt2-medium" | "gpt-neo-125m"
    FOLDS=[0, 1, 2, 3, 4],
    REPLICA="train",           # "train": first fine-tune on the 20k original rows (same format) | "none"
    REPLICA_EPOCHS=60, REPLICA_BATCH=64, REPLICA_LR=1e-4,
    EPOCHS=8, BATCH=128, LR=1e-4, WARMUP=300, DROPOUT=0.1,
    K_OOF=16, K_TEST=8, K_LAST=8, SCORE_BATCH=1024,
    PROBE_ROWS=20000, PROBE_K=2,   # quick AUC on a slice of the held-out fold after every epoch
    REFIT=False,               # one more model trained on every training row, scored on the test rows only
    SAVE_FOLD_PARAMS=False,
    TIME_LIMIT_H=8.0,          # of the whole session
    SMOKE=False,               # tiny random model on a few thousand rows (local CPU test)
    SEED=42, TAG="",
    RUNS=[],                   # optional list of overrides run one after the other in this session, e.g. [{"MODE": "anywhere"}]
)
if os.environ.get("K13_CFG"):
    CFG.update(json.loads(os.environ["K13_CFG"]))
print(CFG)

def ensure(mod, pip_name):
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=False)

ensure("tokenizers", "tokenizers")
ensure("jax", "jax[tpu]")

# %%
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

IN = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "parts").mkdir(exist_ok=True)
CACHE = Path(os.environ.get("K9_CACHE", OUT / "hf"))
CACHE.mkdir(parents=True, exist_ok=True)
TARGET = "is_fraud"
T_SESSION = time.time()
HF_REPO = {"gpt2": "openai-community/gpt2", "gpt2-medium": "openai-community/gpt2-medium", "gpt-neo-125m": "EleutherAI/gpt-neo-125m"}
N_HEAD = {"gpt2": 12, "gpt2-medium": 16, "gpt-neo-125m": 12}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_csv(name_hint, must_have_rows=None):
    for p in sorted(p for p in IN.rglob("*.csv") if name_hint in p.name):
        if must_have_rows is None:
            return p
        with open(p) as f:
            if sum(1 for _ in f) - 1 == must_have_rows:
                return p
    raise FileNotFoundError(name_hint)


def fetch(fname, base="gpt2"):
    """tokenizer.json is shared by every base (GPT-Neo uses GPT-2's BPE); weights are per base."""
    repo = HF_REPO["gpt2" if fname == "tokenizer.json" else base]
    dst = CACHE / f"{repo.replace('/', '__')}__{fname}"
    if not dst.exists():
        for hit in sorted(IN.rglob(dst.name)):                 # an attached earlier run already holds the file
            return hit
        log("downloading", repo, fname)
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{fname}", dst)
    return dst


def read_safetensors(path):
    """Minimal safetensors reader (F32/F16) -> dict of numpy arrays."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        dt = {"F32": np.float32, "F16": np.float16}.get(v["dtype"])
        if dt is None:
            continue
        a, b = v["data_offsets"]
        out[k.removeprefix("transformer.")] = np.frombuffer(data[a:b], dtype=dt).reshape(v["shape"]).astype(np.float32)
    return out


def neo_to_gpt2(sd, n_head=12):
    """GPT-Neo state dict -> GPT-2 layout (q pre-multiplied by sqrt(head_dim): GPT-Neo does not scale attention scores)."""
    out = {"wte.weight": sd["wte.weight"], "wpe.weight": sd["wpe.weight"], "ln_f.weight": sd["ln_f.weight"], "ln_f.bias": sd["ln_f.bias"]}
    i = 0
    while f"h.{i}.ln_1.weight" in sd:
        a = f"h.{i}.attn.attention."
        D = sd[a + "q_proj.weight"].shape[0]
        q = sd[a + "q_proj.weight"].T * math.sqrt(D // n_head)
        out[f"h.{i}.attn.c_attn.weight"] = np.concatenate([q, sd[a + "k_proj.weight"].T, sd[a + "v_proj.weight"].T], 1)
        out[f"h.{i}.attn.c_attn.bias"] = np.zeros(3 * D, np.float32)
        out[f"h.{i}.attn.c_proj.weight"] = sd[a + "out_proj.weight"].T
        out[f"h.{i}.attn.c_proj.bias"] = sd[a + "out_proj.bias"]
        out[f"h.{i}.mlp.c_fc.weight"] = sd[f"h.{i}.mlp.c_fc.weight"].T
        out[f"h.{i}.mlp.c_fc.bias"] = sd[f"h.{i}.mlp.c_fc.bias"]
        out[f"h.{i}.mlp.c_proj.weight"] = sd[f"h.{i}.mlp.c_proj.weight"].T
        out[f"h.{i}.mlp.c_proj.bias"] = sd[f"h.{i}.mlp.c_proj.bias"]
        for ln in ("ln_1", "ln_2"):
            out[f"h.{i}.{ln}.weight"], out[f"h.{i}.{ln}.bias"] = sd[f"h.{i}.{ln}.weight"], sd[f"h.{i}.{ln}.bias"]
        i += 1
    return out


# ---------------------------------------------------------------- rows in the compact format
def value_strings(s):
    """A value exactly as GReaT wrote it: str() of the stored python value."""
    if s.dtype == bool:
        return np.where(s.to_numpy(), "True", "False").astype(object)
    if s.dtype.kind == "f":
        return np.array([str(float(v)) for v in s], dtype=object)
    if s.dtype.kind in "iu":
        return np.array([str(int(v)) for v in s], dtype=object)
    return s.astype(str).to_numpy(dtype=object)


class Rows:
    """Token layout: [0, V) value tokens (targets) | V = END (target only) | V+1, V+2 = label legit / fraud | V+3 = PAD |
    V+4 .. = one token per column | last = the label's own column token (anywhere mode).
    target_first: `LAB  COL a.. COL b..`                 softmax over V+1 (values + END), nothing predicted at the label.
    anywhere:     `COL a.. LCOL LAB COL b..` (any order)  softmax over V+3 (values + END + the two label values)."""

    def __init__(self, frame, cols, tok, anywhere):
        self.cols, self.NC, self.anywhere = list(cols), len(cols), anywhere
        per, used = [], set()
        for c in cols:
            codes, uniq = pd.factorize(value_strings(frame[c]), sort=False)
            ids = [e.ids for e in tok.encode_batch([" " + v for v in uniq], add_special_tokens=False)]
            used.update(t for x in ids for t in x)
            per.append((codes, ids))
        self.vocab = np.array(sorted(used), np.int32)                 # compact id -> GPT-2 id
        remap = {t: i for i, t in enumerate(self.vocab.tolist())}
        V = self.V = len(self.vocab)
        self.END, self.LAB, self.PAD, self.COL0 = V, V + 1, V + 3, V + 4
        self.LCOL = self.COL0 + self.NC
        self.NTOK = self.LCOL + 1
        self.n_out = V + 3 if anywhere else V + 1
        self.LMAX = 1 + max(len(x) for _, ids in per for x in ids)
        self.toks = np.full((len(frame), self.NC, self.LMAX), -1, np.int16)
        for j, (codes, ids) in enumerate(per):
            t = np.full((len(ids), self.LMAX), -1, np.int16)
            t[:, 0] = self.COL0 + j
            for i, x in enumerate(ids):
                t[i, 1:1 + len(x)] = [remap[g] for g in x]
            self.toks[:, j, :] = t[codes]
        self.labfrag = np.full((2, self.LMAX), -1, np.int16)          # the label written as a field: its column token, its value
        self.labfrag[:, 0] = self.LCOL
        self.labfrag[:, 1] = [self.LAB, self.LAB + 1]
        n_tok = (self.toks >= 0).sum((1, 2))
        full = int(n_tok.max()) + (2 if anywhere else 1)
        self.L = int(math.ceil(full / 8) * 8)
        self.col_gpt2 = [tok.encode(" " + c, add_special_tokens=False).ids for c in cols]
        self.lab_gpt2 = [tok.encode(" 0", add_special_tokens=False).ids[0], tok.encode(" 1", add_special_tokens=False).ids[0]]
        self.lcol_gpt2 = tok.encode(" " + TARGET, add_special_tokens=False).ids
        self.comma_gpt2 = tok.encode(",", add_special_tokens=False).ids[0]
        log(f"Rows: {len(frame)} rows, vocab {V} value tokens, {self.NTOK} input tokens, {self.n_out} outputs, tokens per row mean"
            f" {n_tok.mean() + 1:.1f} max {full} -> L {self.L}, longest field {self.LMAX}")

    def embeddings(self, wte):
        """GPT-2's token embeddings for the value tokens; END starts as ',', a column token as the mean of its name's tokens."""
        E = np.zeros((self.NTOK, wte.shape[1]), np.float32)
        E[:self.V] = wte[self.vocab]
        E[self.END] = wte[self.comma_gpt2]
        E[self.LAB], E[self.LAB + 1] = wte[self.lab_gpt2[0]], wte[self.lab_gpt2[1]]
        E[self.PAD] = wte.mean(0)
        for j, ids in enumerate(self.col_gpt2):
            E[self.COL0 + j] = wte[ids].mean(0)
        E[self.LCOL] = wte[self.lcol_gpt2].mean(0)
        return E

    def assemble(self, rows, perm, label):
        """rows [B], perm [B, NC] (target first) or [B, NC+1] (anywhere; index NC is the label field), label [B] or scalar.
        Returns ids [B, L] int32, tgt [B, L] int32 (-1 = not scored) and lpos [B] (anywhere: position of the label's column token)."""
        B = len(rows)
        lab = np.broadcast_to(np.asarray(label), (B,)).astype(np.int64)
        seg = self.toks[rows]
        if self.anywhere:
            seg = np.concatenate([seg, self.labfrag[lab][:, None, :]], axis=1)
        seg = np.take_along_axis(seg, perm[:, :, None], axis=1).reshape(B, -1).astype(np.int32)
        valid = seg >= 0
        off = 0 if self.anywhere else 1
        pos = np.cumsum(valid, axis=1) - 1 + off
        buf = np.full((B, self.L + 1), self.PAD, np.int32)
        r, c = np.nonzero(valid)
        buf[r, pos[r, c]] = seg[r, c]
        if not self.anywhere:
            buf[:, 0] = self.LAB + lab
        cur, nxt = buf[:, :-1], buf[:, 1:]
        tgt = np.where(nxt < self.n_out, nxt, self.END)                # a column token or padding ends the value
        tgt = np.where(cur == self.PAD, -1, tgt)
        lpos = np.zeros(B, np.int32)
        if self.anywhere:
            lpos = np.argmax(cur == self.LCOL, axis=1).astype(np.int32)
        else:
            tgt[:, 0] = -1                                               # nothing is predicted at the label itself
        return cur, tgt.astype(np.int32), lpos


# ---------------------------------------------------------------- GPT-2 in JAX
def load_base(base, rows):
    sd = read_safetensors(fetch("model.safetensors", base))
    if base.startswith("gpt-neo"):
        sd = neo_to_gpt2(sd, N_HEAD[base])
    n_layer = sum(1 for k in sd if k.endswith(".ln_1.weight"))
    stack = lambda fmt: np.stack([sd[fmt.format(i)] for i in range(n_layer)])     # noqa: E731
    return {"wte": rows.embeddings(sd["wte.weight"]), "wpe": sd["wpe.weight"][:rows.L],
            "ln1_g": stack("h.{}.ln_1.weight"), "ln1_b": stack("h.{}.ln_1.bias"),
            "attn_w": stack("h.{}.attn.c_attn.weight"), "attn_b": stack("h.{}.attn.c_attn.bias"),
            "proj_w": stack("h.{}.attn.c_proj.weight"), "proj_b": stack("h.{}.attn.c_proj.bias"),
            "ln2_g": stack("h.{}.ln_2.weight"), "ln2_b": stack("h.{}.ln_2.bias"),
            "fc_w": stack("h.{}.mlp.c_fc.weight"), "fc_b": stack("h.{}.mlp.c_fc.bias"),
            "fc2_w": stack("h.{}.mlp.c_proj.weight"), "fc2_b": stack("h.{}.mlp.c_proj.bias"),
            "lnf_g": sd["ln_f.weight"], "lnf_b": sd["ln_f.bias"]}


def gpt2_random(ntok, L, n_layer=2, d=64, seed=0):
    rng = np.random.default_rng(seed)
    w = lambda *s: (rng.standard_normal(s) * 0.02).astype(np.float32)   # noqa: E731
    z = lambda *s: np.zeros(s, np.float32)                               # noqa: E731
    o = lambda *s: np.ones(s, np.float32)                                # noqa: E731
    return {"wte": w(ntok, d), "wpe": w(L, d), "ln1_g": o(n_layer, d), "ln1_b": z(n_layer, d),
            "attn_w": w(n_layer, d, 3 * d), "attn_b": z(n_layer, 3 * d), "proj_w": w(n_layer, d, d), "proj_b": z(n_layer, d),
            "ln2_g": o(n_layer, d), "ln2_b": z(n_layer, d), "fc_w": w(n_layer, d, 4 * d), "fc_b": z(n_layer, 4 * d),
            "fc2_w": w(n_layer, 4 * d, d), "fc2_b": z(n_layer, d), "lnf_g": o(d), "lnf_b": z(d)}


def _ln(x, g, b, eps=1e-5):
    x = x.astype(jnp.float32)
    m = x.mean(-1, keepdims=True)
    v = jnp.square(x - m).mean(-1, keepdims=True)
    return (x - m) * jax.lax.rsqrt(v + eps) * g.astype(jnp.float32) + b.astype(jnp.float32)


def _drop(x, key, rate):
    keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
    return jnp.where(keep, x / (1.0 - rate), 0.0).astype(x.dtype)


def forward(params, ids, n_head, n_out, dtype=jnp.bfloat16, drop=0.0, key=None):
    """ids [B, L] -> logits [B, L, n_out] float32 over the first n_out tokens. Mixed precision: matmul inputs in `dtype`, fp32
    accumulation, residual stream / layer norms / softmax in fp32. Causal; right padding needs no extra mask.
    drop > 0 (training): GPT-2's three dropouts (embeddings, attention weights, both residual branches)."""
    B, L = ids.shape
    f32 = jnp.float32
    mm = lambda a, w: jnp.matmul(a.astype(dtype), w.astype(dtype), preferred_element_type=f32)   # noqa: E731
    x = params["wte"][ids].astype(f32) + params["wpe"][:L][None].astype(f32)
    n_layer = params["ln1_g"].shape[0]
    training = drop > 0.0
    if training:
        keys = jax.random.split(key, 1 + 3 * n_layer)
        x = _drop(x, keys[0], drop)
        lkeys = keys[1:].reshape(n_layer, 3, *keys.shape[1:])
    else:
        lkeys = jnp.zeros((n_layer, 3, 2), jnp.uint32)
    D = x.shape[-1]
    hd = D // n_head
    causal = jnp.tril(jnp.ones((L, L), bool))

    def block(x, inp):
        lp, k = inp
        h = _ln(x, lp["ln1_g"], lp["ln1_b"])
        qkv = mm(h, lp["attn_w"]) + lp["attn_b"]
        q, kk, v = jnp.split(qkv, 3, axis=-1)
        q, kk, v = (t.reshape(B, L, n_head, hd).astype(dtype) for t in (q, kk, v))
        att = jnp.einsum("bqhd,bkhd->bhqk", q, kk, preferred_element_type=f32) / math.sqrt(hd)
        att = jax.nn.softmax(jnp.where(causal[None, None], att, -1e9), axis=-1)
        if training:
            att = _drop(att, k[0], drop)
        o = jnp.einsum("bhqk,bkhd->bqhd", att.astype(dtype), v, preferred_element_type=f32).reshape(B, L, D)
        o = mm(o, lp["proj_w"]) + lp["proj_b"]
        x = x + (_drop(o, k[1], drop) if training else o)
        h = _ln(x, lp["ln2_g"], lp["ln2_b"])
        h = jax.nn.gelu(mm(h, lp["fc_w"]) + lp["fc_b"], approximate=True)
        h = mm(h, lp["fc2_w"]) + lp["fc2_b"]
        x = x + (_drop(h, k[2], drop) if training else h)
        return x, None

    layer_keys = ["ln1_g", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b", "ln2_g", "ln2_b", "fc_w", "fc_b", "fc2_w", "fc2_b"]
    x, _ = jax.lax.scan(block, x, ({k: params[k] for k in layer_keys}, lkeys))
    x = _ln(x, params["lnf_g"], params["lnf_b"])
    return jnp.einsum("bld,vd->blv", x, params["wte"][:n_out].astype(f32), preferred_element_type=f32)


class Trainer:
    """Data-parallel AdamW (betas .9/.999, eps 1e-8, no weight decay, grad clip 1.0) over all devices."""

    def __init__(self, n_head, n_out, lab, drop):
        self.mesh = Mesh(np.array(jax.devices()), ("d",))
        self.rep = NamedSharding(self.mesh, P())
        self.dat = NamedSharding(self.mesh, P("d"))
        self.nd = len(jax.devices())

        def token_lp(params, ids, tgt, dtype, drop_rate=0.0, key=None):
            lp = jax.nn.log_softmax(forward(params, ids, n_head, n_out, dtype, drop_rate, key), axis=-1)
            got = jnp.take_along_axis(lp, jnp.maximum(tgt, 0)[..., None], axis=-1)[..., 0]
            return got, (tgt >= 0).astype(jnp.float32)

        def loss_fn(params, ids, tgt, key):
            got, m = token_lp(params, ids, tgt, jnp.bfloat16, drop, key)
            return -(got * m).sum() / m.sum()

        def step(params, opt, ids, tgt, lr, key):
            loss, g = jax.value_and_grad(loss_fn)(params, ids, tgt, key)
            gn = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(g)))
            g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g)
            t = opt["t"] + 1
            m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, opt["m"], g)
            v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, opt["v"], g)
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            params = jax.tree.map(lambda p, a, b: p - lr * (a / c1) / (jnp.sqrt(b / c2) + 1e-8), params, m, v)
            return params, {"t": t, "m": m, "v": v}, loss

        def score(params, ids, tgt):
            """Sum of the scored tokens' log-probabilities per row."""
            got, m = token_lp(params, ids, tgt, jnp.bfloat16)
            return (got * m).sum(1)

        def last(params, ids, lpos):
            """Detective readout: log p(fraud) - log p(legit) for the label value, right after the label's column token."""
            lg = forward(params, ids, n_head, n_out, jnp.bfloat16)
            row = jnp.take_along_axis(lg, lpos[:, None, None], axis=1)[:, 0]
            return row[:, lab + 1] - row[:, lab]

        self._step = jax.jit(step, in_shardings=(self.rep, self.rep, self.dat, self.dat, self.rep, self.rep),
                             out_shardings=(self.rep, self.rep, self.rep), donate_argnums=(0, 1))
        self._score = jax.jit(score, in_shardings=(self.rep, self.dat, self.dat), out_shardings=self.dat)
        self._last = jax.jit(last, in_shardings=(self.rep, self.dat, self.dat), out_shardings=self.dat)

    def put(self, params):
        return jax.device_put(params, self.rep)

    def init_opt(self, params):
        zeros = lambda: jax.tree.map(lambda a: np.zeros(np.shape(a), np.float32), params)   # noqa: E731
        return jax.device_put({"t": np.zeros((), np.float32), "m": zeros(), "v": zeros()}, self.rep)

    def step(self, params, opt, ids, tgt, lr, key):
        return self._step(params, opt, jax.device_put(ids, self.dat), jax.device_put(tgt, self.dat),
                          jax.device_put(np.float32(lr), self.rep), jax.device_put(key, self.rep))

    def score(self, params, ids, tgt):
        return self._score(params, jax.device_put(ids, self.dat), jax.device_put(tgt, self.dat))

    def last(self, params, ids, lpos):
        return self._last(params, jax.device_put(ids, self.dat), jax.device_put(lpos, self.dat))


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * max(0.0, (total - step) / max(1, total - warmup))


def to_host(params):
    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}


# %%
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def pooled(scores):
    """scores [N, K, 2] (log p(x|0), log p(x|1)) -> (mean of per-order LLR, log-sum-exp pooled LLR)."""
    llr = scores[..., 1] - scores[..., 0]
    return llr.mean(1), np.logaddexp.reduce(scores[..., 1], axis=1) - np.logaddexp.reduce(scores[..., 0], axis=1)


def perms(rng, n, nf):
    return np.argsort(rng.random((n, nf)), axis=1).astype(np.int32)


def fit(tr, params, R, rows, y, epochs, batch, peak, warmup, seed, tag, probe=None):
    """LM fine-tuning on `rows` (indices into R.toks) with labels y[rows]; a fresh random field order for every row and step."""
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    params, opt = tr.put(params), tr.init_opt(params)
    nf = R.NC + (1 if R.anywhere else 0)
    spe = len(rows) // batch
    total = spe * epochs
    s, t0, tok, hist = 0, time.time(), 0, []
    for ep in range(epochs):
        order = rng.permutation(len(rows))
        run = []
        for i in range(spe):
            r = rows[order[i * batch:(i + 1) * batch]]
            ids, tgt, _ = R.assemble(r, perms(rng, len(r), nf), y[r])
            key, sub = jax.random.split(key)
            params, opt, loss = tr.step(params, opt, ids, tgt, lr_at(s, total, peak, warmup), sub)
            run.append(loss)
            tok += int((tgt >= 0).sum())
            s += 1
            if s % 1000 == 0 or s == total:
                log(f"[{tag}] ep {ep} step {s}/{total} loss {float(np.mean([float(x) for x in run[-100:]])):.4f} | {tok / (time.time() - t0):,.0f} scored tok/s")
        rec = {"epoch": ep, "loss": float(np.mean([float(x) for x in run])), "min": (time.time() - t0) / 60}
        if probe is not None:
            rec.update(probe(params))
        hist.append(rec)
        log(f"[{tag}] epoch {ep} done", rec)
    return params, hist


def score_rows(tr, params, R, rows, K, batch, seed, readout="tf"):
    """[len(rows), K, 2] float32: log-likelihood of each row written with label 0 and with label 1, over K random field orders
    shared by both labels. readout "tf": label first. "any": the label is a field at a random position (whole row scored).
    "last": the label field comes last and only the label value is read -> [n, K, 2] holding (0, log-odds)."""
    out = np.zeros((len(rows), K, 2), np.float32)
    for k in range(K):
        rng = np.random.default_rng(seed * 1000 + k)
        nf = R.NC + (readout == "any")
        perm_all = perms(rng, len(rows), nf)
        if readout == "last":
            perm_all = np.concatenate([perm_all, np.full((len(rows), 1), R.NC, np.int32)], axis=1)
        for i in range(0, len(rows), batch):
            r, perm = rows[i:i + batch], perm_all[i:i + batch]
            pad = batch - len(r)
            if pad:
                r = np.concatenate([r, np.repeat(r[-1:], pad)])
                perm = np.concatenate([perm, np.repeat(perm[-1:], pad, axis=0)])
            n = batch - pad
            if readout == "last":
                ids, _, lpos = R.assemble(r, perm, 0)
                out[i:i + n, k, 1] = np.asarray(tr.last(params, ids, lpos))[:n]
                continue
            ids0, tgt0, _ = R.assemble(r, perm, 0)
            ids1, tgt1, _ = R.assemble(r, perm, 1)
            s = np.asarray(tr.score(params, np.concatenate([ids0, ids1]), np.concatenate([tgt0, tgt1])))
            out[i:i + n, k, 0], out[i:i + n, k, 1] = s[:batch][:n], s[batch:][:n]
    return out


# %%
def main():
    from sklearn.model_selection import StratifiedKFold
    from tokenizers import Tokenizer

    t_start = time.time()
    log("devices", jax.devices())
    train = pd.read_csv(find_csv("train", 699960))
    test = pd.read_csv(find_csv("test", 299984))
    orig = pd.read_csv([p for p in IN.rglob("*.csv") if "transaction_id" in open(p).readline()][0])
    cols = [c for c in orig.columns if c not in ("transaction_id", TARGET)]
    y = train[TARGET].astype(int).to_numpy()
    y_orig = orig[TARGET].astype(int).to_numpy()
    folds = np.zeros(len(y), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = k
    if CFG["SMOKE"]:
        keep = np.sort(np.random.default_rng(0).choice(len(train), 6000, replace=False))
        train, y, folds = train.iloc[keep].reset_index(drop=True), y[keep], folds[keep]
        test, orig, y_orig = test.iloc[:1500].reset_index(drop=True), orig.iloc[:2000].reset_index(drop=True), y_orig[:2000]
    n_tr, n_te = len(train), len(test)
    frame = pd.concat([train[cols], test[cols], orig[cols]], ignore_index=True)
    labels = np.concatenate([y, np.zeros(n_te, int), y_orig])          # test rows: placeholder, never used for training
    anywhere = CFG["MODE"] == "anywhere"
    tok = Tokenizer.from_file(str(fetch("tokenizer.json")))
    R = Rows(frame, cols, tok, anywhere)
    TR, TE, OR = np.arange(n_tr), np.arange(n_tr, n_tr + n_te), np.arange(n_tr + n_te, len(frame))

    # layout check on a few rows: every value token is a target exactly once, and every field ends with END
    rr = np.random.default_rng(1).choice(TR, 64, replace=False)
    nf = R.NC + (1 if anywhere else 0)
    ids, tgt, lpos = R.assemble(rr, perms(np.random.default_rng(2), 64, nf), labels[rr])
    n_val = (R.toks[rr][:, :, 1:] >= 0).sum((1, 2))
    assert ((tgt >= 0).sum(1) == n_val + R.NC + (2 if anywhere else 0)).all(), "target count"
    assert ((tgt == R.END).sum(1) == R.NC + (1 if anywhere else 0)).all(), "END count"
    assert (tgt < R.n_out).all() and (ids < R.NTOK).all()
    if anywhere:
        assert (ids[np.arange(64), lpos] == R.LCOL).all() and (tgt[np.arange(64), lpos] == R.LAB + labels[rr]).all()
    else:
        assert (ids[:, 0] == R.LAB + labels[rr]).all() and (tgt[:, 0] == -1).all()
    dec = lambda t: ("END" if t == R.END else "PAD" if t == R.PAD else f"<y={t - R.LAB}>" if t in (R.LAB, R.LAB + 1) else   # noqa: E731
                     "<label>" if t == R.LCOL else f"<{cols[t - R.COL0]}>" if t >= R.COL0 else tok.decode([int(R.vocab[t])]))
    log("layout check passed:", " ".join(dec(int(a)) for a in ids[0][:26]))

    if CFG["SMOKE"]:
        n_head, base = 2, gpt2_random(R.NTOK, R.L)
    else:
        n_head, base = N_HEAD[CFG["BASE"]], load_base(CFG["BASE"], R)
    tr = Trainer(n_head, R.n_out, R.LAB, 0.0 if CFG["SMOKE"] and CFG["DROPOUT"] == 0 else CFG["DROPOUT"])
    btag = {"gpt2": "gpt2", "gpt2-medium": "gpt2m", "gpt-neo-125m": "neo"}[CFG["BASE"]]
    main_ro, tag = ("any", f"c{btag}any") if anywhere else ("tf", f"c{btag}tf")
    tag += CFG["TAG"]
    summary = {"cfg": CFG, "vocab": int(R.V), "L": R.L, "folds": {}}

    # ---------------- replica: the original rows only, same format
    if CFG["REPLICA"] == "train":
        rep, hist = fit(tr, base, R, OR, labels, CFG["REPLICA_EPOCHS"] if not CFG["SMOKE"] else 2, CFG["REPLICA_BATCH"],
                        CFG["REPLICA_LR"], 100, CFG["SEED"], "replica")
        start = to_host(rep)
        summary["replica"] = [h["loss"] for h in hist]
        del rep
    else:
        start = base
    log("start params ready", f"{(time.time() - t_start) / 60:.1f} min")

    def run(name, fit_rows, val_rows, seed):
        """Train on fit_rows; score val_rows (if any) and the test rows. Returns the summary record."""
        t0 = time.time()
        probe = None
        if val_rows is not None:
            pr = np.random.default_rng(seed).choice(val_rows, min(CFG["PROBE_ROWS"], len(val_rows)), replace=False)

            def probe(params):
                m, _ = pooled(score_rows(tr, params, R, pr, CFG["PROBE_K"], CFG["SCORE_BATCH"], 999, readout=main_ro))
                return {"probe_auc": float(auc(labels[pr], m))}
        params, hist = fit(tr, start, R, fit_rows, labels, CFG["EPOCHS"] if not CFG["SMOKE"] else 1, CFG["BATCH"], CFG["LR"],
                           CFG["WARMUP"], CFG["SEED"] + seed, name, probe)
        rec = {"train": hist}
        kt = CFG["K_TEST"] * (2 if val_rows is None else 1)
        if val_rows is not None:
            so = score_rows(tr, params, R, val_rows, CFG["K_OOF"], CFG["SCORE_BATCH"], 10 + seed, readout=main_ro)
            np.save(OUT / "parts" / f"{tag}_{name}_val_idx.npy", val_rows)
            np.save(OUT / "parts" / f"{tag}_{name}_oof_scores.npy", so)
            m, l = pooled(so)
            rec.update(auc_mean_llr=float(auc(y[val_rows], m)), auc_lse=float(auc(y[val_rows], l)),
                       auc_by_k={k: float(auc(y[val_rows], (so[:, :k, 1] - so[:, :k, 0]).mean(1))) for k in (1, 2, 4, 8, 16) if k <= so.shape[1]})
        np.save(OUT / "parts" / f"{tag}_{name}_test_scores.npy", score_rows(tr, params, R, TE, kt, CFG["SCORE_BATCH"], 20 + seed, readout=main_ro))
        if anywhere:                                                   # the same model read target-last (Detective)
            ltag = tag.replace("any", "last")
            if val_rows is not None:
                lo = score_rows(tr, params, R, val_rows, CFG["K_LAST"], CFG["SCORE_BATCH"], 30 + seed, readout="last")
                np.save(OUT / "parts" / f"{ltag}_{name}_val_idx.npy", val_rows)
                np.save(OUT / "parts" / f"{ltag}_{name}_oof_scores.npy", lo)
                rec["auc_last"] = float(auc(y[val_rows], lo[..., 1].mean(1)))
            np.save(OUT / "parts" / f"{ltag}_{name}_test_scores.npy", score_rows(tr, params, R, TE, CFG["K_LAST"], CFG["SCORE_BATCH"], 40 + seed, readout="last"))
        if CFG["SAVE_FOLD_PARAMS"] and not CFG["SMOKE"]:
            np.savez(OUT / f"{tag}_{name}_params.npz", **{k: v.astype(np.float16) for k, v in to_host(params).items()})
        rec["minutes"] = (time.time() - t0) / 60
        del params
        return rec

    last_min = 0.0
    jobs = [(f"f{k}", np.flatnonzero(folds != k), np.flatnonzero(folds == k), int(k)) for k in CFG["FOLDS"]]
    if CFG["REFIT"]:
        jobs.append(("refit", TR, None, 9))
    for name, fit_rows, val_rows, seed in jobs:
        if (time.time() - T_SESSION) / 60 + 1.15 * last_min > CFG["TIME_LIMIT_H"] * 60:
            log(f"skipping {name}: not enough session time left")
            continue
        rec = run(name, fit_rows, val_rows, seed)
        last_min = rec["minutes"]
        summary["folds"][name] = rec
        log(f"{name}:", {k: v for k, v in rec.items() if k != "train"})
        json.dump(summary, open(OUT / f"k13_summary_{tag}.json", "w"), indent=1, default=float)
    summary["minutes_total"] = (time.time() - t_start) / 60
    json.dump(summary, open(OUT / f"k13_summary_{tag}.json", "w"), indent=1, default=float)
    log("done", f"{summary['minutes_total']:.1f} min")


if __name__ == "__main__" and os.environ.get("K13_NO_MAIN") != "1":
    for override in (CFG["RUNS"] or [{}]):
        CFG.update(override)
        log("=== run", override)
        main()
