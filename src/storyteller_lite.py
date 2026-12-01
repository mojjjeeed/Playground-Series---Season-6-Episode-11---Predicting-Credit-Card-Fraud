"""Storyteller-lite: a small transformer trained from scratch to read each row label-first, as GPT-2 tokens.

THE IDEA IN ONE PARAGRAPH
-------------------------
The competition rows were written by a language model (a GPT-2-style "writer"). It first picked the label
(fraud or legit), then wrote each "column is value" as text, in a random column order. So we train our own small
language model to imitate that writer, and then ask it two questions about every row:
    "If this row were FRAUD, how likely is it that the writer produced exactly these values?"
    "If this row were LEGIT, how likely is it?"
Bayes' rule turns the two answers into a fraud score:
    log-odds(fraud | row) = log P(fraud)/P(legit)            <- how common fraud is overall (~1.67%)
                          + log P(row | fraud)               <- how likely the row is as a "fraud story"
                          - log P(row | legit)               <- how likely the row is as a "legit story"
P(row | label) includes how each value depends on the label AND on the values written before it — something our
tree models (which see per-column target encodings) only approximate.

WORKED EXAMPLE (one row, three of its 24 columns)
-------------------------------------------------
    amount_usd = 61.16   merchant_category = Groceries   cvv_retry_count = 0
GPT-2 cuts each value into word-pieces ("tokens"):
    " 61.16" -> [' 61', '.', '16']      " Groceries" -> [' Gro', 'ceries']      " 0" -> [' 0']
Each column becomes a fixed-size BLOCK:  [COLUMN token] + value tokens + [END] + padding
    [amount_usd] [' 61'] ['.'] ['16'] [END] [pad] [pad]
A training "sentence" = the LABEL token first, then the 24 blocks in a random order:
    [LEGIT] [merchant_category] ' Gro' 'ceries' [END] [amount_usd] ' 61' '.' '16' [END] [cvv_retry_count] ' 0' [END] ...

FILE MAP
--------
1. build_blocks  : turn every row (train + test) into its 24 token blocks, once, and cache them on disk.
2. TinyLM        : a miniature GPT (4 layers, ~2M parameters) trained from scratch.
3. make_seq      : build sentences: label token + shuffled blocks; also says which tokens the model is graded on.
4. train_fold    : ordinary language-model training ("predict the next token").
5. score         : Bayes' rule over several column orders -> one fraud score per row.

LEAK CONTROL: for each CV fold the model trains only on that fold's training rows; validation and test rows are
only scored, never trained on. Building the token blocks uses no labels at all.
"""
import os, sys, time, math, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

TARGET = "is_fraud"

# Special token ids in our compact vocabulary (see build_blocks):
#   0 = PAD (filler), 1 = END of a value, 2 = LEGIT label, 3 = FRAUD label,
#   4 .. 4+C-1 = one token per column name (C = 24 columns), then all the GPT-2 value pieces we actually use.


# ============================================================================= 1. TOKENISATION (row-wise, no labels)
def build_blocks(train_csv, test_csv, cache):
    """Return (blocks, y, n_train, vocab_size, n_cols).

    blocks has shape [rows, 24 columns, 7 slots]: for every row and column, the block
    [COLUMN token, value tokens..., END, PAD...]. Train rows come first, then test rows.
    The result is cached to disk because tokenising ~1M rows takes a minute.
    """
    if os.path.exists(cache + ".npz"):                                # already built once -> just load it
        d = np.load(cache + ".npz", allow_pickle=True)
        return d["blocks"], d["y"], int(d["n_train"]), int(d["vocab"]), int(d["n_cols"])

    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")                  # the same word-piece cutter the writer used
    # read values as TEXT (dtype=str) so "61.16" stays exactly as written in the CSV
    tr = pd.read_csv(train_csv, dtype=str); te = pd.read_csv(test_csv, dtype=str)
    y = tr[TARGET].astype(float).astype(int).to_numpy()
    cols = [c for c in te.columns if c != "id"]                     # the 24 feature columns
    allr = pd.concat([tr[cols], te[cols]], ignore_index=True)

    # tokenise each DISTINCT value of each column once (much faster than tokenising 1M rows one by one)
    per_col = {}
    for c in cols:
        uniq = allr[c].unique()
        per_col[c] = {v: tok.encode(" " + v) for v in uniq}           # " " + value: the writer wrote "... is 61.16"
    lmax = max(len(t) for c in cols for t in per_col[c].values())   # longest value, in tokens (5 here)

    # GPT-2 has 50k tokens but our values use < 1000 of them -> renumber them into a small vocabulary
    used = sorted({i for c in cols for t in per_col[c].values() for i in t})
    n_cols = len(cols); base = 4 + n_cols                            # ids below `base` are the special tokens
    remap = {g: base + i for i, g in enumerate(used)}

    B = 1 + lmax + 1                                                 # block size: COLUMN + up to lmax pieces + END
    blocks = np.zeros((len(allr), n_cols, B), dtype=np.int32)        # zeros = PAD
    for j, c in enumerate(cols):
        # lookup table: value text -> its finished block, e.g. "61.16" -> [col_j, ' 61', '.', '16', END, PAD, PAD]
        lut = {v: [4 + j] + [remap[i] for i in t] + [1] + [0] * (lmax - len(t)) for v, t in per_col[c].items()}
        blocks[:, j, :] = np.array([lut[v] for v in allr[c].to_numpy()], dtype=np.int32)
    vocab = base + len(used)
    np.savez(cache, blocks=blocks, y=y, n_train=len(tr), vocab=vocab, n_cols=n_cols)
    return blocks, y, len(tr), vocab, n_cols


# ============================================================================= 2. THE MODEL: a miniature GPT
class Block(nn.Module):
    """One transformer layer: "look back at earlier tokens" (attention) + "think about it" (MLP)."""

    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)   # queries/keys/values for attention
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.h, self.drop = h, drop                                  # number of attention heads, dropout rate

    def forward(self, x):
        B, T, D = x.shape                                            # batch, sequence length, vector size
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        # is_causal=True: each token may only look at tokens BEFORE it — exactly like writing left to right
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))       # "+ x": residual connection (keeps training stable)
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    """Token ids in -> for every position, a score for every possible NEXT token out.

    Sizes: 192-number vectors, 4 layers, 6 attention heads -> ~2M parameters (real GPT-2 small has 124M).
    """

    def __init__(self, vocab, T, d=192, layers=4, heads=6, ff=768, drop=0.1):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(T, d)   # token meaning + position in the sentence
        self.blocks = nn.ModuleList([Block(d, heads, ff, drop) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight                           # "weight tying": reading and writing share one table
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # GPT-2 style init (small random weights). PyTorch's default N(0,1) embeddings combined with weight tying
        # made the first loss ~34 instead of ~7 and slowed learning — that is why this exists.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids):
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))                                 # "logits": unnormalised next-token scores


# ============================================================================= 3. BUILDING SENTENCES
def rand_order(Bsz, C, gen, device):
    """A random shuffle of the 24 columns for each row in the batch (shape [batch, 24])."""
    return torch.argsort(torch.rand(Bsz, C, generator=gen, device=device), dim=1)


def make_seq(blk, label, order):
    """Build sentences "[LABEL] + 24 blocks in the given column order".

    blk:   [batch, 24, 7]  token blocks of the rows
    label: [batch]         0 = legit, 1 = fraud   (becomes token 2 or 3)
    order: [batch, 24]     column shuffle to use
    Returns:
      ids  [batch, 1 + 24*7]  the token sentence
      mask [batch, 1 + 24*7]  True where the model is GRADED: value pieces and END tokens.
                              Not graded: PAD, column-name tokens (we chose the order) and the label (we gave it).
    """
    Bsz, C, L = blk.shape
    perm = torch.gather(blk, 1, order[:, :, None].expand(Bsz, C, L)).reshape(Bsz, C * L)   # shuffle the blocks
    ids = torch.cat([(2 + label).view(-1, 1), perm], dim=1)                               # label token goes first
    tgt_mask = (ids >= 1) & ~((ids >= 4) & (ids < 4 + C))     # not PAD and not a column token
    tgt_mask[:, 0] = False                                     # never grade the label position
    return ids, tgt_mask


def seq_logprob(model, ids, mask):
    """log P(all graded tokens | everything before them), summed per sentence = log P(row values | label, order)."""
    logits = model(ids[:, :-1]).float()                        # predictions made at positions 0 .. T-2 ...
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]   # ... for the actual tokens 1 .. T-1
    return (lp * mask[:, 1:]).sum(1)                           # keep graded tokens only, add them up


# ============================================================================= 5. SCORING WITH BAYES' RULE
@torch.no_grad()
def score(model, blk_np, prior_logodds, n_orders, device, bs=1024, seed=0):
    """Fraud score (log-odds) for each row in blk_np.

    For each row and each of n_orders random column orders:
        write the row as a FRAUD story and as a LEGIT story (same order!), and measure how likely each is.
    Combine the orders with log-sum-exp (an average in probability space), then apply Bayes' rule:
        score = log P(row|fraud) - log P(row|legit) + log P(fraud)/P(legit)
    """
    model.eval(); gen = torch.Generator(device=device).manual_seed(seed)
    out = np.zeros(len(blk_np), dtype=np.float64)
    for i in range(0, len(blk_np), bs):                                     # rows in batches (memory)
        blk = torch.as_tensor(blk_np[i:i + bs], device=device, dtype=torch.long)
        n = blk.shape[0]; per = torch.zeros(n, n_orders, 2, device=device)  # [row, order, label] log-likelihoods
        for o in range(n_orders):
            order = rand_order(n, blk.shape[1], gen, device)                # same order for both labels
            for lab in (0, 1):
                ids, m = make_seq(blk, torch.full((n,), lab, device=device), order)
                per[:, o, lab] = seq_logprob(model, ids, m)
        lo = torch.logsumexp(per[:, :, 1], 1) - torch.logsumexp(per[:, :, 0], 1) + prior_logodds
        out[i:i + n] = lo.cpu().numpy()
    return out


# ============================================================================= 4. TRAINING
def train_fold(blocks_tr, y_tr, vocab, epochs, device, bs=512, lr=2e-3, log=print, eval_fn=None, seed=0, **mkw):
    """Train a TinyLM on one fold's TRAINING rows (blocks_tr, y_tr) with "predict the next token".

    Every step: take a batch of rows, give each a fresh random column order, write "[LABEL] + blocks", and
    teach the model to predict each value piece from everything before it. The reported "loss" is the average
    surprise per graded token (lower = better imitation of the writer).
    eval_fn(model, epoch) is called after each epoch (the pilot uses it to print AUC on held-out rows).
    """
    torch.manual_seed(seed)
    C, L = blocks_tr.shape[1:]                                       # 24 columns, 7 slots per block
    model = TinyLM(vocab, 1 + C * L, **mkw).to(device)               # sentence length = 1 label + 24*7 = 169
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps = epochs * math.ceil(len(y_tr) / bs)
    # OneCycle: learning rate warms up quickly, then decays smoothly to ~0 by the last step
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    gen = torch.Generator(device=device).manual_seed(seed)
    B_all = torch.as_tensor(blocks_tr, dtype=torch.long); Y_all = torch.as_tensor(y_tr, dtype=torch.long)
    t = time.time(); step = 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(y_tr))              # new row order every epoch
        tot, cnt = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            blk, lab = B_all[idx].to(device), Y_all[idx].to(device)
            ids, m = make_seq(blk, lab, rand_order(blk.shape[0], C, gen, device))   # fresh column shuffle
            logits = model(ids[:, :-1])                              # predict token t+1 from tokens 0..t
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none")
            loss = (loss * m[:, 1:].reshape(-1)).sum() / m[:, 1:].sum()             # average over graded tokens only
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            tot += loss.item(); cnt += 1
            if step % 200 == 0:
                log(f"  ep {ep} step {step}/{steps} loss {tot/cnt:.4f} {time.time()-t:.0f}s")
        log(f"epoch {ep} done: loss {tot/cnt:.4f} ({time.time()-t:.0f}s)")
        if eval_fn is not None:
            eval_fn(model, ep)
    return model
