# %% [markdown]
# # K9 · Own GPT-2 "Storyteller" on a TPU v5e-8 (pure JAX)
#
# Chris Deotte's S6E10 recipe, written from scratch in JAX so it fits Kaggle's free TPU quota instead of ~60 GPU hours:
#
# 1. **Replica.** GPT-2 small fine-tuned GReaT-style on the 20k ORIGINAL rows only: every row written as
#    `col is value, col is value, ...` in a random field order, the label being just another field.
# 2. **Fold classifier.** From the replica, fine-tune on the fold's training rows written **label first**:
#    `is_fraud is 1, amount_usd is 61.16, ...` (features in a random order), loss on every token.
# 3. **Bayes readout.** Score each held-out / test row as `log p(row | 1)` and `log p(row | 0)` over K random field orders
#    (same orders for both labels). Prediction = log-likelihood ratio, pooled over orders.
#
# Own speed-ups: the vocabulary is cut to the ~600 GPT-2 tokens that ever occur (lm-head 50257 -> ~600 rows, the
# probabilities are renormalised over the tokens that can appear), texts are assembled from pre-tokenised fragments with
# numpy (no tokenizer in the loop), bf16 matmuls, data-parallel over the 8 TPU chips.
#
# Same split as every other own model: `StratifiedKFold(5, shuffle=True, random_state=42)`.

# %%
import os, sys, json, time, math, subprocess, importlib, urllib.request, struct
from pathlib import Path

CFG = dict(
    MODE="target_first",       # "target_first" (Storyteller) | "anywhere" (label is a field at a random position)
    BASE="gpt2",               # "gpt2" | "gpt2-medium" | "gpt-neo-125m"
    FOLDS=[0],                 # folds trained in this session
    REPLICA="train",           # "train" | path to a replica .npz | "none" (start from plain GPT-2)
    REPLICA_EPOCHS=60, REPLICA_BATCH=64, REPLICA_LR=1e-4,
    EPOCHS=8, BATCH=128, LR=1e-4, WARMUP=300,
    K_OOF=16, K_TEST=8, K_LAST=4, SCORE_BATCH=512,
    FIELD_K=4,                 # target-first: per-field LLR features averaged over this many orders (0 = off)
    FIELDS_FROM_PARAMS=[],     # folds whose saved fold params (attached input) are only re-read for field features
    PROBE_ROWS=20000, PROBE_K=2,  # quick AUC on a slice of the held-out fold after every epoch
    SAVE_FOLD_PARAMS=True,
    TIME_LIMIT_H=8.0,          # skip a fold that would not finish inside the session
    SMOKE=False,               # tiny random model on a few thousand rows (local CPU test)
    SEED=42,
)
if os.environ.get("K9_CFG"):
    CFG.update(json.loads(os.environ["K9_CFG"]))
print(CFG)

def ensure(mod, pip_name):
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=False)

ensure("tokenizers", "tokenizers")
ensure("jax", "jax[tpu]")

# %%
# === LIB START
import os, json, time, math, struct, urllib.request
from pathlib import Path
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
HF_REPO = {"gpt2": "openai-community/gpt2", "gpt2-medium": "openai-community/gpt2-medium",
           "gpt-neo-125m": "EleutherAI/gpt-neo-125m"}
N_HEAD = {"gpt2": 12, "gpt2-medium": 16, "gpt-neo-125m": 12}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_csv(name_hint, must_have_rows=None):
    hits = sorted(p for p in IN.rglob("*.csv") if name_hint in p.name)
    for p in hits:
        if must_have_rows is None:
            return p
        with open(p) as f:
            n = sum(1 for _ in f) - 1
        if n == must_have_rows:
            return p
    raise FileNotFoundError(name_hint)


def fetch(fname, base="gpt2"):
    """tokenizer.json is shared by every base (GPT-Neo uses GPT-2's BPE); weights are per base."""
    repo = HF_REPO["gpt2" if fname == "tokenizer.json" else base]
    dst = CACHE / f"{repo.replace('/', '__')}__{fname}"
    if not dst.exists():
        local = os.environ.get("K9_HF_DIR")                     # local test: <dir>/<repo with __>/<fname>
        if local and (Path(local) / repo.replace("/", "__") / fname).exists():
            return Path(local) / repo.replace("/", "__") / fname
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
        if dt is None:                                          # attention-mask buffers (U8/BOOL) are not weights
            continue
        a, b = v["data_offsets"]
        out[k.removeprefix("transformer.")] = np.frombuffer(data[a:b], dtype=dt).reshape(v["shape"]).astype(np.float32)
    return out


# ---------------------------------------------------------------- data as GReaT text fragments
def value_strings(s):
    """Exactly how GReaT writes a stored value: str() of the python value."""
    if s.dtype == bool:
        return np.where(s.to_numpy(), "True", "False").astype(object)
    if s.dtype.kind == "f":
        return np.array([str(float(v)) for v in s], dtype=object)
    if s.dtype.kind in "iu":
        return np.array([str(int(v)) for v in s], dtype=object)
    return s.astype(str).to_numpy(dtype=object)


class Texts:
    """Pre-tokenised '{col} is {val}' fragments in a compact vocabulary.

    gid_first[r, c] / gid_later[r, c]: global fragment id of row r, field c, written as the first field of the text
    ('col is v') or as a later field (', col is v'). Field 24 (the last) is the label for rows that have one."""

    def __init__(self, frame, labels, cols, tok):
        self.cols = list(cols) + [TARGET]
        n = len(frame)
        lab = np.where(labels < 0, "0", labels.astype(int).astype(str)).astype(object)  # unlabeled rows: dummy, never used
        strings = {c: value_strings(frame[c]) for c in cols}
        strings[TARGET] = lab
        frags, ids_first, ids_later = [], np.zeros((n, len(self.cols)), np.int32), np.zeros((n, len(self.cols)), np.int32)
        for j, c in enumerate(self.cols):
            codes, uniq = pd.factorize(strings[c], sort=False)
            base = len(frags)
            enc_f = tok.encode_batch([f"{c} is {v}" for v in uniq], add_special_tokens=False)
            enc_l = tok.encode_batch([f", {c} is {v}" for v in uniq], add_special_tokens=False)
            frags += [e.ids for e in enc_f] + [e.ids for e in enc_l]
            ids_first[:, j] = base + codes
            ids_later[:, j] = base + len(uniq) + codes
        self.eos_raw = 50256
        used = sorted({t for f in frags for t in f} | {self.eos_raw})
        self.vocab = np.array(used, np.int32)                    # compact id -> GPT-2 id
        remap = {t: i for i, t in enumerate(used)}
        self.eos = remap[self.eos_raw]
        self.fmax = max(len(f) for f in frags)
        self.G = np.full((len(frags), self.fmax), self.eos, np.int32)
        self.GL = np.array([len(f) for f in frags], np.int32)
        for i, f in enumerate(frags):
            self.G[i, :len(f)] = [remap[t] for t in f]
        self.first, self.later = ids_first, ids_later
        self.nf = len(cols)                                     # number of feature fields
        full = max(self.GL[self.later[:, :self.nf]].sum(1).max() + self.GL[self.first[:, self.nf]].max(),
                   self.GL[self.later].sum(1).max()) + 1               # label-first text / GReaT text, + EOS
        self.L = int(math.ceil((full + 1) / 8) * 8)
        log(f"Texts: {n} rows, {len(frags)} fragments, vocab {len(used)}, fmax {self.fmax}, max len {full} -> L {self.L}")

    def build(self, frag_ids, col_ids=None):
        """frag_ids [B, F] global fragment ids in reading order -> (ids [B, L] int32, length [B] int32), EOS appended.
        With col_ids [B, F] (the field index of each fragment) also returns fid [B, L]: field of every token, -1 elsewhere."""
        B = len(frag_ids)
        toks, lens = self.G[frag_ids], self.GL[frag_ids]
        valid = (np.arange(self.fmax)[None, None, :] < lens[..., None]).reshape(B, -1)
        flat = toks.reshape(B, -1)
        pos = np.cumsum(valid, axis=1) - 1
        out = np.full((B, self.L), self.eos, np.int32)
        r, c = np.nonzero(valid)
        out[r, pos[r, c]] = flat[r, c]
        total = lens.sum(1)
        out[np.arange(B), total] = self.eos
        if col_ids is not None:
            fid = np.full((B, self.L), -1, np.int32)
            fid[r, pos[r, c]] = np.repeat(col_ids, self.fmax, axis=1)[r, c]
            return out, (total + 1).astype(np.int32), fid
        return out, (total + 1).astype(np.int32)

    def label_first(self, rows, perm, label, with_fid=False):
        """'is_fraud is <label>, f_perm0 is v, ...' for rows (array) with per-row field permutation perm [B, nf]."""
        lab = np.broadcast_to(np.asarray(label), (len(rows),))
        lab_frag = np.where(lab == 1, self.lab_first_frag[1], self.lab_first_frag[0]).astype(np.int32)
        feats = np.take_along_axis(self.later[rows, :self.nf], perm, axis=1)
        cols = np.concatenate([np.full((len(rows), 1), self.nf, np.int32), perm], axis=1) if with_fid else None
        return self.build(np.concatenate([lab_frag[:, None], feats], axis=1), cols)

    def great(self, rows, perm):
        """GReaT text over all nf+1 fields (label included) in order perm [B, nf+1]."""
        first = np.take_along_axis(self.first[rows], perm[:, :1], axis=1)
        later = np.take_along_axis(self.later[rows], perm[:, 1:], axis=1)
        return self.build(np.concatenate([first, later], axis=1))

    def great_forced(self, rows, perm, label):
        """GReaT text over all nf+1 fields in order perm, with the label field set to `label` (0/1) for every row."""
        F = np.concatenate([np.take_along_axis(self.first[rows], perm[:, :1], axis=1),
                            np.take_along_axis(self.later[rows], perm[:, 1:], axis=1)], axis=1)
        is_lab = perm == self.nf
        lab_f = np.where(np.arange(perm.shape[1])[None] == 0, self.lab_first_frag[label], self.lab_later_frag[label])
        return self.build(np.where(is_lab, lab_f, F).astype(np.int32))

    def set_label_frags(self, labels):
        i0, i1 = np.flatnonzero(labels == 0)[0], np.flatnonzero(labels == 1)[0]
        self.lab_later_frag = {0: self.later[i0, self.nf], 1: self.later[i1, self.nf]}
        self.lab_first_frag = {0: self.first[i0, self.nf], 1: self.first[i1, self.nf]}
        self.lab_len = int(self.GL[self.lab_first_frag[0]])
        assert self.lab_len == self.GL[self.lab_first_frag[1]]


# ---------------------------------------------------------------- GPT-2 in JAX
def neo_to_gpt2(sd, n_head=12):
    """GPT-Neo state dict -> GPT-2 layout. q/k/v (Linear, no bias) are concatenated into c_attn (Conv1D [in, out]) with zero
    bias; GPT-Neo does not scale attention scores by 1/sqrt(head_dim), so q is pre-multiplied by sqrt(head_dim) to cancel the
    GPT-2 scaling. Its local-attention layers (window 256) equal full causal attention for texts shorter than 256 tokens."""
    out = {"wte.weight": sd["wte.weight"], "wpe.weight": sd["wpe.weight"], "ln_f.weight": sd["ln_f.weight"],
           "ln_f.bias": sd["ln_f.bias"]}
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


def load_base(base, vocab, L):
    sd = read_safetensors(fetch("model.safetensors", base))
    if base.startswith("gpt-neo"):
        sd = neo_to_gpt2(sd, N_HEAD[base])
    n_layer = sum(1 for k in sd if k.endswith(".ln_1.weight"))
    return gpt2_from_hf(sd, vocab, n_layer=n_layer, L=L)


def gpt2_from_hf(sd, vocab, n_layer=12, L=None):
    """HF GPT-2 state dict -> stacked params with the vocabulary cut to `vocab` (GPT-2 ids)."""
    def stack(fmt):
        return np.stack([sd[fmt.format(i)] for i in range(n_layer)])
    return {
        "wte": sd["wte.weight"][vocab], "wpe": sd["wpe.weight"][:L] if L else sd["wpe.weight"],
        "ln1_g": stack("h.{}.ln_1.weight"), "ln1_b": stack("h.{}.ln_1.bias"),
        "attn_w": stack("h.{}.attn.c_attn.weight"), "attn_b": stack("h.{}.attn.c_attn.bias"),
        "proj_w": stack("h.{}.attn.c_proj.weight"), "proj_b": stack("h.{}.attn.c_proj.bias"),
        "ln2_g": stack("h.{}.ln_2.weight"), "ln2_b": stack("h.{}.ln_2.bias"),
        "fc_w": stack("h.{}.mlp.c_fc.weight"), "fc_b": stack("h.{}.mlp.c_fc.bias"),
        "fc2_w": stack("h.{}.mlp.c_proj.weight"), "fc2_b": stack("h.{}.mlp.c_proj.bias"),
        "lnf_g": sd["ln_f.weight"], "lnf_b": sd["ln_f.bias"],
    }


def gpt2_random(V, L, n_layer=2, d=64, seed=0):
    rng = np.random.default_rng(seed)
    w = lambda *s: (rng.standard_normal(s) * 0.02).astype(np.float32)
    z = lambda *s: np.zeros(s, np.float32)
    o = lambda *s: np.ones(s, np.float32)
    return {"wte": w(V, d), "wpe": w(L, d), "ln1_g": o(n_layer, d), "ln1_b": z(n_layer, d),
            "attn_w": w(n_layer, d, 3 * d), "attn_b": z(n_layer, 3 * d), "proj_w": w(n_layer, d, d), "proj_b": z(n_layer, d),
            "ln2_g": o(n_layer, d), "ln2_b": z(n_layer, d), "fc_w": w(n_layer, d, 4 * d), "fc_b": z(n_layer, 4 * d),
            "fc2_w": w(n_layer, 4 * d, d), "fc2_b": z(n_layer, d), "lnf_g": o(d), "lnf_b": z(d)}


def _ln(x, g, b, eps=1e-5):
    x = x.astype(jnp.float32)
    m = x.mean(-1, keepdims=True)
    v = jnp.square(x - m).mean(-1, keepdims=True)
    return (x - m) * jax.lax.rsqrt(v + eps) * g.astype(jnp.float32) + b.astype(jnp.float32)


def forward(params, ids, n_head, dtype=jnp.bfloat16):
    """ids [B, L] -> logits [B, L, V] float32. Mixed precision: matmul inputs in `dtype`, fp32 accumulation,
    residual stream / layer norms / softmax / lm-head in fp32. Causal; right padding needs no extra mask."""
    B, L = ids.shape
    f32 = jnp.float32
    mm = lambda a, w: jnp.matmul(a.astype(dtype), w.astype(dtype), preferred_element_type=f32)
    x = params["wte"][ids].astype(f32) + params["wpe"][:L][None].astype(f32)
    D = x.shape[-1]
    hd = D // n_head
    causal = jnp.tril(jnp.ones((L, L), bool))

    def block(x, lp):
        h = _ln(x, lp["ln1_g"], lp["ln1_b"])
        qkv = mm(h, lp["attn_w"]) + lp["attn_b"]
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q, k, v = (t.reshape(B, L, n_head, hd).astype(dtype) for t in (q, k, v))
        att = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=f32) / math.sqrt(hd)
        att = jnp.where(causal[None, None], att, -1e9)
        att = jax.nn.softmax(att, axis=-1).astype(dtype)
        o = jnp.einsum("bhqk,bkhd->bqhd", att, v, preferred_element_type=f32).reshape(B, L, D)
        x = x + mm(o, lp["proj_w"]) + lp["proj_b"]
        h = _ln(x, lp["ln2_g"], lp["ln2_b"])
        h = jax.nn.gelu(mm(h, lp["fc_w"]) + lp["fc_b"], approximate=True)
        x = x + mm(h, lp["fc2_w"]) + lp["fc2_b"]
        return x, None

    layer_keys = ["ln1_g", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b", "ln2_g", "ln2_b", "fc_w", "fc_b", "fc2_w", "fc2_b"]
    x, _ = jax.lax.scan(block, x, {k: params[k] for k in layer_keys})
    x = _ln(x, params["lnf_g"], params["lnf_b"])
    return jnp.einsum("bld,vd->blv", x, params["wte"].astype(f32), preferred_element_type=f32)


def token_logprobs(params, ids, n_head, dtype=jnp.bfloat16):
    """log p(ids[:, t] | ids[:, :t]) for t >= 1 -> [B, L-1] float32."""
    logits = forward(params, ids, n_head, dtype)[:, :-1]
    lp = jax.nn.log_softmax(logits, axis=-1)
    return jnp.take_along_axis(lp, ids[:, 1:, None], axis=-1)[..., 0]


class Trainer:
    """Data-parallel AdamW (HF defaults: betas .9/.999, eps 1e-8, no weight decay, grad clip 1.0) over all devices."""

    def __init__(self, n_head, n_fields=1):
        self.n_head = n_head
        self.n_fields = n_fields
        self.mesh = Mesh(np.array(jax.devices()), ("d",))
        self.rep = NamedSharding(self.mesh, P())
        self.dat = NamedSharding(self.mesh, P("d"))
        nh = n_head

        def loss_fn(params, ids, length):
            lp = token_logprobs(params, ids, nh)
            pos = jnp.arange(1, ids.shape[1])[None]
            m = (pos < length[:, None]).astype(jnp.float32)
            return -(lp * m).sum() / m.sum()

        def step(params, opt, ids, length, lr):
            loss, g = jax.value_and_grad(loss_fn)(params, ids, length)
            gn = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(g)))
            g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g)
            t = opt["t"] + 1
            m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, opt["m"], g)
            v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, opt["v"], g)
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            params = jax.tree.map(lambda p, a, b: p - lr * (a / c1) / (jnp.sqrt(b / c2) + 1e-8), params, m, v)
            return params, {"t": t, "m": m, "v": v}, loss

        def make_score(dtype):
            def score(params, ids, length, start):
                """sum of token log-probs for positions start..length-1 (the text after the label prefix)."""
                lp = token_logprobs(params, ids, nh, dtype)
                pos = jnp.arange(1, ids.shape[1])[None]
                m = ((pos >= start) & (pos < length[:, None])).astype(jnp.float32)
                return (lp * m).sum(1)
            return score

        def fields(params, ids, fid, start):
            """ids [2B, L]: B rows with label 0 then the same rows with label 1; fid [B, L] field of each token.
            Returns [B, n_fields]: per-field sum of log p(token | label 1) - log p(token | label 0)."""
            lp = token_logprobs(params, ids, nh)
            B = fid.shape[0]
            d = lp[B:] - lp[:B]
            f = fid[:, 1:]
            pos = jnp.arange(1, ids.shape[1])[None]
            d = jnp.where((pos >= start) & (f >= 0), d, 0.0)
            return jnp.einsum("bl,blf->bf", d, jax.nn.one_hot(f, self.n_fields, dtype=jnp.float32))

        self._fields = jax.jit(fields, in_shardings=(self.rep, self.dat, self.dat, self.rep), out_shardings=self.dat)
        self._step = jax.jit(step, in_shardings=(self.rep, self.rep, self.dat, self.dat, self.rep),
                             out_shardings=(self.rep, self.rep, self.rep), donate_argnums=(0, 1))
        self._score = {d: jax.jit(make_score(d), in_shardings=(self.rep, self.dat, self.dat, self.rep), out_shardings=self.dat)
                       for d in (jnp.bfloat16, jnp.float32)}

    def put(self, params):
        return jax.device_put(params, self.rep)

    def init_opt(self, params):
        zeros = lambda: jax.tree.map(lambda a: np.zeros(np.shape(a), np.float32), params)
        return jax.device_put({"t": np.zeros((), np.float32), "m": zeros(), "v": zeros()}, self.rep)

    def step(self, params, opt, ids, length, lr):
        return self._step(params, opt, jax.device_put(ids, self.dat), jax.device_put(length, self.dat),
                          jax.device_put(np.float32(lr), self.rep))

    def fields(self, params, ids, fid, start):
        return self._fields(params, jax.device_put(ids, self.dat), jax.device_put(fid, self.dat),
                            jax.device_put(np.int32(start), self.rep))

    def score(self, params, ids, length, start, f32=False):
        return self._score[jnp.float32 if f32 else jnp.bfloat16](params, jax.device_put(ids, self.dat), jax.device_put(length, self.dat),
                           jax.device_put(np.int32(start), self.rep))


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * max(0.0, (total - step) / max(1, total - warmup))


def to_host(params):
    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
# === LIB END

# %%
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def pooled(scores):
    """scores [N, K, 2] (log p(x|0), log p(x|1)) -> (mean of per-order LLR, log-sum-exp pooled LLR)."""
    llr = scores[..., 1] - scores[..., 0]
    s0 = np.logaddexp.reduce(scores[..., 0], axis=1)
    s1 = np.logaddexp.reduce(scores[..., 1], axis=1)
    return llr.mean(1), s1 - s0


def fit(tr, params, make_batch, n_rows, epochs, batch, peak, warmup, seed, tag, probe=None):
    """Generic LM fine-tuning loop. make_batch(rows_idx, rng) -> (ids, length)."""
    rng = np.random.default_rng(seed)
    params, opt = tr.put(params), tr.init_opt(params)
    steps_per_epoch = n_rows // batch
    total = steps_per_epoch * epochs
    s, t0, tok = 0, time.time(), 0
    hist = []
    for ep in range(epochs):
        order = rng.permutation(n_rows)
        run = []
        for i in range(steps_per_epoch):
            ids, length = make_batch(order[i * batch:(i + 1) * batch], rng)
            params, opt, loss = tr.step(params, opt, ids, length, lr_at(s, total, peak, warmup))
            run.append(loss)
            tok += int(length.sum())
            s += 1
            if s % 500 == 0 or s == total:
                l = float(np.mean([float(x) for x in run[-100:]]))
                log(f"[{tag}] ep {ep} step {s}/{total} loss {l:.4f} | {tok / (time.time() - t0):,.0f} tok/s")
        rec = {"epoch": ep, "loss": float(np.mean([float(x) for x in run])), "min": (time.time() - t0) / 60}
        if probe is not None:
            rec.update(probe(params))
        hist.append(rec)
        log(f"[{tag}] epoch {ep} done", rec)
    return params, hist


def score_rows(tr, params, texts, rows, K, batch, seed, f32=False, readout="tf"):
    """[len(rows), K, 2] float32 scores of each row written with label 0 and with label 1, K random field orders (shared by
    both labels). readout "tf": label first, score = log p(features | label). "any": label at a random position, score =
    log p(whole text) (the tokens before the label cancel in the difference). "last": label last (the Detective), same."""
    out = np.zeros((len(rows), K, 2), np.float32)
    nf = texts.nf
    start = texts.lab_len if readout == "tf" else 1
    for k in range(K):
        rng = np.random.default_rng(seed * 1000 + k)
        perm_all = np.argsort(rng.random((len(rows), nf + (readout == "any"))), axis=1).astype(np.int32)
        if readout == "last":
            perm_all = np.concatenate([perm_all, np.full((len(rows), 1), nf, np.int32)], axis=1)
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]
            perm = perm_all[i:i + batch]
            pad = batch - len(r)
            if pad:
                r = np.concatenate([r, np.repeat(r[-1:], pad)])
                perm = np.concatenate([perm, np.repeat(perm[-1:], pad, axis=0)])
            if readout == "tf":
                ids0, len0 = texts.label_first(r, perm, 0)
                ids1, len1 = texts.label_first(r, perm, 1)
            else:
                ids0, len0 = texts.great_forced(r, perm, 0)
                ids1, len1 = texts.great_forced(r, perm, 1)
            s = np.asarray(tr.score(params, np.concatenate([ids0, ids1]), np.concatenate([len0, len1]), start, f32))
            out[i:i + batch - pad, k, 0] = s[:batch][:batch - pad]
            out[i:i + batch - pad, k, 1] = s[batch:][:batch - pad]
    return out


def score_fields(tr, params, texts, rows, K, batch, seed):
    """[len(rows), nf] per-field LLR of the label-first readout, averaged over K random field orders."""
    out = np.zeros((len(rows), texts.nf), np.float32)
    for k in range(K):
        rng = np.random.default_rng(seed * 1000 + k)
        perm_all = np.argsort(rng.random((len(rows), texts.nf)), axis=1).astype(np.int32)
        for i in range(0, len(rows), batch):
            r, perm = rows[i:i + batch], perm_all[i:i + batch]
            pad = batch - len(r)
            if pad:
                r = np.concatenate([r, np.repeat(r[-1:], pad)])
                perm = np.concatenate([perm, np.repeat(perm[-1:], pad, axis=0)])
            ids0, _, fid = texts.label_first(r, perm, 0, with_fid=True)
            ids1, _ = texts.label_first(r, perm, 1)
            f = np.asarray(tr.fields(params, np.concatenate([ids0, ids1]), fid, texts.lab_len))
            out[i:i + batch - pad] += f[:batch - pad, :texts.nf] / K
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
        keep = np.random.default_rng(0).choice(len(train), 6000, replace=False)
        keep.sort()
        train, y, folds = train.iloc[keep].reset_index(drop=True), y[keep], folds[keep]
        test = test.iloc[:1500].reset_index(drop=True)
        orig = orig.iloc[:2000].reset_index(drop=True)
        y_orig = y_orig[:2000]

    n_tr, n_te = len(train), len(test)
    frame = pd.concat([train[cols], test[cols], orig[cols]], ignore_index=True)
    labels = np.concatenate([y, -np.ones(n_te, int), y_orig])
    tok = Tokenizer.from_file(str(fetch("tokenizer.json")))
    texts = Texts(frame, labels, cols, tok)
    texts.set_label_frags(labels)
    TR, TE, OR = np.arange(n_tr), np.arange(n_tr, n_tr + n_te), np.arange(n_tr + n_te, len(frame))

    # tokenisation check: fragments joined == tokenizer on the full text
    rr = np.random.default_rng(1).choice(TR, 50, replace=False)
    perm = np.argsort(np.random.default_rng(2).random((50, texts.nf)), axis=1)
    ids, length = texts.label_first(rr, perm, 1)
    for j in range(50):
        s = f"{TARGET} is 1, " + ", ".join(f"{cols[c]} is {value_strings(frame[cols[c]].iloc[[rr[j]]])[0]}" for c in perm[j])
        ref = tok.encode(s, add_special_tokens=False).ids + [50256]
        got = texts.vocab[ids[j, :length[j]]].tolist()
        assert got == ref, (j, s)
    log("tokenisation check passed:", s[:160])

    if CFG["SMOKE"]:
        n_head = 2
        base = gpt2_random(len(texts.vocab), texts.L)
    else:
        n_head = N_HEAD[CFG["BASE"]]
        base = load_base(CFG["BASE"], texts.vocab, texts.L)
    tr = Trainer(n_head, texts.nf + 1)
    summary = {"cfg": CFG, "vocab": int(len(texts.vocab)), "L": texts.L, "folds": {}}

    # ---------------- replica on the original rows only
    if CFG["REPLICA"] == "train":
        def great_batch(idx, rng):
            rows = OR[idx]
            perm = np.argsort(rng.random((len(rows), texts.nf + 1)), axis=1).astype(np.int32)
            return texts.great(rows, perm)
        rep_params, hist = fit(tr, base, great_batch, len(OR), CFG["REPLICA_EPOCHS"] if not CFG["SMOKE"] else 2,
                               CFG["REPLICA_BATCH"], CFG["REPLICA_LR"], 100, CFG["SEED"], "replica")
        start_params = to_host(rep_params)
        np.savez(OUT / f"replica_{CFG['BASE']}.npz", vocab=texts.vocab, **start_params)
        summary["replica"] = hist
        del rep_params
    elif CFG["REPLICA"] == "none":
        start_params = base
    else:
        if Path(CFG["REPLICA"]).exists():
            rp = Path(CFG["REPLICA"])
        else:                                                    # from an attached run; the pilot wrote replica.npz (gpt2)
            hits = sorted(IN.rglob(f"replica_{CFG['BASE']}.npz")) or (sorted(IN.rglob("replica.npz")) if CFG["BASE"] == "gpt2" else [])
            rp = hits[0]
        log("replica from", rp)
        z = np.load(rp)
        assert np.array_equal(z["vocab"], texts.vocab), "replica vocab differs"
        start_params = {k: z[k] for k in z.files if k != "vocab"}
    log("start params ready", f"{(time.time() - t_start) / 60:.1f} min")

    # ---------------- fold classifiers
    anywhere = CFG["MODE"] == "anywhere"
    btag = {"gpt2": "gpt2", "gpt2-medium": "gpt2m", "gpt-neo-125m": "neo"}[CFG["BASE"]]
    main_ro, tag = ("any", btag + "any") if anywhere else ("tf", btag + "tf")
    last_fold_min = 0.0
    for fold in CFG["FOLDS"]:
        if (time.time() - t_start) / 60 + 1.15 * last_fold_min > CFG["TIME_LIMIT_H"] * 60:
            log(f"skipping fold {fold}: not enough session time left")
            continue
        t_fold = time.time()
        fit_rows, val_rows = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if fold in CFG["FIELDS_FROM_PARAMS"]:                        # saved fold model: only the field features
            z = np.load(sorted(IN.rglob(f"{tag}_f{fold}_params.npz"))[0])
            params = tr.put({k: z[k].astype(np.float32) for k in z.files})
            fo = score_fields(tr, params, texts, val_rows, CFG["FIELD_K"], CFG["SCORE_BATCH"], 50 + fold)
            ft = score_fields(tr, params, texts, TE, CFG["FIELD_K"], CFG["SCORE_BATCH"], 60 + fold)
            np.save(OUT / "parts" / f"{tag}fields_f{fold}_val_idx.npy", val_rows)
            np.save(OUT / "parts" / f"{tag}fields_f{fold}_oof.npy", fo)
            np.save(OUT / "parts" / f"{tag}fields_f{fold}_test.npy", ft)
            log(f"fold {fold}: field features from saved params in {(time.time() - t_fold) / 60:.1f} min,",
                f"sum-of-fields AUC {auc(y[val_rows], fo.sum(1)):.5f}")
            del params
            continue
        probe_rows = np.random.default_rng(fold).choice(val_rows, min(CFG["PROBE_ROWS"], len(val_rows)), replace=False)

        def lf_batch(idx, rng):
            rows = fit_rows[idx]
            if anywhere:                                             # GReaT text, real label as one more field
                perm = np.argsort(rng.random((len(rows), texts.nf + 1)), axis=1).astype(np.int32)
                return texts.great(rows, perm)
            perm = np.argsort(rng.random((len(rows), texts.nf)), axis=1).astype(np.int32)
            return texts.label_first(rows, perm, y[rows])

        def probe(params):
            sc = score_rows(tr, params, texts, probe_rows, CFG["PROBE_K"], CFG["SCORE_BATCH"], 999, readout=main_ro)
            m, l = pooled(sc)
            return {"probe_auc_mean": float(auc(y[probe_rows], m)), "probe_auc_lse": float(auc(y[probe_rows], l))}

        params, hist = fit(tr, start_params, lf_batch, len(fit_rows), CFG["EPOCHS"] if not CFG["SMOKE"] else 1,
                           CFG["BATCH"], CFG["LR"], CFG["WARMUP"], CFG["SEED"] + fold, f"fold{fold}", probe)
        # bf16 vs fp32 scoring on the probe rows (is bf16 noise costing AUC?)
        t_sc = time.time()
        pb = score_rows(tr, params, texts, probe_rows, 2, CFG["SCORE_BATCH"], 999, readout=main_ro)
        pf = score_rows(tr, params, texts, probe_rows, 2, CFG["SCORE_BATCH"], 999, f32=True, readout=main_ro)
        lb, lf = (pb[..., 1] - pb[..., 0]).mean(1), (pf[..., 1] - pf[..., 0]).mean(1)
        prec = {"probe_auc_bf16": float(auc(y[probe_rows], lb)), "probe_auc_f32": float(auc(y[probe_rows], lf)),
                "llr_corr": float(np.corrcoef(lb, lf)[0, 1]), "llr_absdiff": float(np.abs(lb - lf).mean()),
                "f32_minutes": (time.time() - t_sc) / 60}
        log(f"fold {fold} precision check:", prec)
        t_sc = time.time()
        oof_sc = score_rows(tr, params, texts, val_rows, CFG["K_OOF"], CFG["SCORE_BATCH"], 10 + fold, readout=main_ro)
        log(f"fold {fold}: OOF scored in {(time.time() - t_sc) / 60:.1f} min")
        test_sc = score_rows(tr, params, texts, TE, CFG["K_TEST"], CFG["SCORE_BATCH"], 20 + fold, readout=main_ro)
        log(f"fold {fold}: test scored in {(time.time() - t_sc) / 60:.1f} min total")
        for name, arr in ((f"{tag}_f{fold}_val_idx", val_rows), (f"{tag}_f{fold}_oof_scores", oof_sc),
                          (f"{tag}_f{fold}_test_scores", test_sc)):
            np.save(OUT / "parts" / f"{name}.npy", arr)
        extra = {}
        if anywhere:                                                 # the same model read target-last (Detective)
            lo = score_rows(tr, params, texts, val_rows, CFG["K_LAST"], CFG["SCORE_BATCH"], 30 + fold, readout="last")
            lt = score_rows(tr, params, texts, TE, CFG["K_LAST"], CFG["SCORE_BATCH"], 40 + fold, readout="last")
            np.save(OUT / "parts" / f"{btag}last_f{fold}_val_idx.npy", val_rows)
            np.save(OUT / "parts" / f"{btag}last_f{fold}_oof_scores.npy", lo)
            np.save(OUT / "parts" / f"{btag}last_f{fold}_test_scores.npy", lt)
            extra["auc_last"] = float(auc(y[val_rows], (lo[..., 1] - lo[..., 0]).mean(1)))
        if not anywhere and CFG["FIELD_K"]:                          # per-field evidence for a field-reweighting head
            fo = score_fields(tr, params, texts, val_rows, CFG["FIELD_K"], CFG["SCORE_BATCH"], 50 + fold)
            ft = score_fields(tr, params, texts, TE, CFG["FIELD_K"], CFG["SCORE_BATCH"], 60 + fold)
            np.save(OUT / "parts" / f"{tag}fields_f{fold}_val_idx.npy", val_rows)
            np.save(OUT / "parts" / f"{tag}fields_f{fold}_oof.npy", fo)
            np.save(OUT / "parts" / f"{tag}fields_f{fold}_test.npy", ft)
            extra["auc_sum_fields"] = float(auc(y[val_rows], fo.sum(1)))
        m, l = pooled(oof_sc)
        rec = {"auc_mean_llr": float(auc(y[val_rows], m)), "auc_lse": float(auc(y[val_rows], l)),
               "auc_by_k": {k: float(auc(y[val_rows], (oof_sc[:, :k, 1] - oof_sc[:, :k, 0]).mean(1)))
                            for k in (1, 2, 4, 8, 16) if k <= oof_sc.shape[1]},
               **extra, "precision": prec, "train": hist, "minutes": (time.time() - t_fold) / 60}
        summary["folds"][fold] = rec
        last_fold_min = rec["minutes"]
        log(f"fold {fold}:", {k: v for k, v in rec.items() if k != "train"})
        if CFG["SAVE_FOLD_PARAMS"] and not CFG["SMOKE"]:
            np.savez(OUT / f"{tag}_f{fold}_params.npz", **{k: v.astype(np.float16) for k, v in to_host(params).items()})
        del params
        json.dump(summary, open(OUT / "k9_summary.json", "w"), indent=1, default=float)
    summary["minutes_total"] = (time.time() - t_start) / 60
    json.dump(summary, open(OUT / "k9_summary.json", "w"), indent=1, default=float)
    log("done", f"{summary['minutes_total']:.1f} min")


if __name__ == "__main__" and os.environ.get("K9_NO_MAIN") != "1":
    main()
