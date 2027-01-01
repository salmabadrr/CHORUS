# What we changed about EpiAgent, and why

Written 22 December 2026, after the encoder check and the first real forward pass
both passed.

**`EpiAgent/` itself is not modified.** It is an upstream clone and stays byte-identical
to `github.com/xy-chen16/EpiAgent`. (Note: `~/Salma/EpiAgent` has **no `.git`
directory**, so this cannot be confirmed with `git status` — it was unpacked rather
than cloned. Nothing in this session wrote to it; only read. If you want that
verifiable in future, re-clone it properly.) Everything below is done from outside it, by our own
code in this repo. That is a deliberate constraint: an edited clone silently diverges
from upstream and cannot be re-pulled, and anyone reproducing this work would get
different behaviour from the same repo URL.

Two changes were needed. The first is the reason this whole detour exists. The second
was found only by running the thing.

---

## Modification 1 — a replacement for FlashAttention

### The original

`EpiAgent/epiagent/model.py`, line 5:

```python
from flash_attn.models.bert import BertEncoder
```

and line 54, inside `EpiAgent.__init__`:

```python
self.config = BertConfig(..., use_flash_attn=use_flash_attn)
self.EpiAgent_transformer = BertEncoder(self.config)
```

The import is **unconditional and at module scope**. This matters more than it looks:
`use_flash_attn=False` is read at line 52, long after Python has already executed line 5
and failed. So the documented switch cannot help. There is no supported way to run
`epiagent.model` at all without an importable `flash_attn`.

And `flash_attn` cannot be imported on this machine. FlashAttention 2 ships CUDA kernels
built for Ampere (sm_80) and newer; this GPU is a **Quadro RTX 5000, sm_75 (Turing)**,
and flash-attn's own `setup.py` has the sm_75 build flag commented out. The package
cannot be built here, let alone run.

### Our modification

A package at `src/compat/flash_attn/` that **shadows** the real one. Putting
`src/compat` at the front of `sys.path` before importing anything from `epiagent` makes
Python resolve `import flash_attn` to our copy:

```python
import sys; sys.path.insert(0, 'src/compat')   # must come BEFORE importing epiagent
from epiagent.model import EpiAgent
model = EpiAgent(..., use_flash_attn=False)
```

Verified at runtime in both scripts:

```
flash_attn  ->  .../AIVC-Chromatin-as-Context/src/compat/flash_attn/__init__.py
```

`src/compat/flash_attn/models/bert.py` provides a `BertEncoder` that EpiAgent cannot
tell apart from the real one. Two things had to match exactly.

**(a) Parameter names.** In PyTorch an attribute name *is* the state-dict key, so the
module tree has to be named identically or the pretrained weights will not load. The
real flash-attn produces, per layer:

```
layers.N.mixer.Wqkv.weight      [1536, 512]   q, k, v fused into one matrix
layers.N.mixer.out_proj.weight  [512, 512]
layers.N.mlp.fc1.weight         [2048, 512]
layers.N.mlp.fc2.weight         [512, 2048]
layers.N.norm1.weight           [512]
layers.N.norm2.weight           [512]
```

so our attributes are named `layers` / `mixer` / `Wqkv` / `out_proj` / `mlp` / `fc1` /
`fc2` / `norm1` / `norm2` too. Phase 1 (`scripts/check_encoder.py`) compares all of them
against the checkpoint: **216 of 216 tensors matched by name and shape, 0 missing,
0 unexpected, 0 shape mismatches**, on the first run.

**(b) Order of operations.** flash-attn builds these blocks with `prenorm=False`, i.e.
original BERT **post-norm** — the LayerNorm comes *after* the residual add:

```python
hidden_states = self.norm1(self.dropout1(mixer_out) + hidden_states)
hidden_states = self.norm2(self.dropout2(mlp_out)   + hidden_states)
```

This is not checkable from the state dict, because pre-norm and post-norm have
identically named and shaped parameters. Get it backwards and the weights load cleanly
and the model returns plausible-looking garbage. It was taken from reading
FlashAttention v2.5.8's source, not from memory.

### The one real difference: how attention is computed

This is the only mathematical departure, and it is about *how* the result is reached,
not *what* the result is.

flash-attn's own pure-PyTorch fallback computes:

```python
scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)
```

which **materialises the whole `[batch, heads, seq, seq]` score matrix**. For our cells
that is fatal. At 8192 tokens with 8 heads in fp16:

```
8192 × 8192 × 8 × 2 bytes = exactly 1.00 GiB
```

per cell, per layer. Across 18 layers, with a backward pass needing them retained, a
batch of **one** does not fit in 16 GB. So the obvious fallback is not merely slow here;
it is unusable.

Ours instead calls:

```python
out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                     dropout_p=..., is_causal=False)
```

`scaled_dot_product_attention` computes the same mathematical quantity but never builds
that matrix — its memory-efficient backend tiles the computation — **and it runs on
Turing.** That is why it is the correct choice rather than merely a convenient one.

`is_causal=False` because a cell sentence is a *ranked set* of cCREs, not a left-to-right
sequence; there is no "future" to mask.

**The measurement bears this out.** Phase 2, one cell at the full 8192 tokens:

```
weights on GPU  2.70 GiB  (fp16)
peak VRAM       2.83 GiB
```

Activations therefore cost about **0.13 GiB**. The einsum path would have needed roughly
1 GiB per layer on top of the weights. This is the single clearest evidence the
replacement is doing what it was built to do.

---

## Modification 2 — two loss buffers, so `strict=True` can be honest

Found by running Phase 2. Not predicted by any of the handover notes.

### The original

`epiagent/model.py` lines 27–38 default these to `False`:

```python
pos_weight_for_RLM=False,
pos_weight_for_CCA=False,
```

and lines 77–81 turn that into:

```python
self.criterion_RLM = nn.BCEWithLogitsLoss() if not pos_weight_for_RLM \
    else nn.BCEWithLogitsLoss(pos_weight=pos_weight_for_RLM)
self.criterion_CCA = nn.BCEWithLogitsLoss() if not pos_weight_for_CCA \
    else nn.BCEWithLogitsLoss(pos_weight=pos_weight_for_CCA)
```

`BCEWithLogitsLoss` registers a `pos_weight` **buffer** only when one is supplied. With
the defaults, no buffer exists.

But the authors pretrained *with* weights, so the released checkpoint carries them.
Building the model with the documented defaults and loading with `strict=True` gives:

```
RuntimeError: Error(s) in loading state_dict for EpiAgent:
  Unexpected key(s) in state_dict: "criterion_RLM.pos_weight", "criterion_CCA.pos_weight".
```

Inspecting the checkpoint (235 keys) shows what they actually are:

```
criterion_RLM.pos_weight : shape=() float32  value 1.0
criterion_CCA.pos_weight : shape=() float32  value 1.0
criterion_SR.pos_weight  : shape=() int64    value 100
```

`criterion_SR.pos_weight` is present in both, because `pos_weight_signals` defaults to
`torch.tensor(100)` — which is exactly why only *two* keys complained and not three.

### Our modification

Recreate the buffers so the load is exact:

```python
model = EpiAgent(
    ...,
    pos_weight_for_RLM=torch.tensor(1.0),
    pos_weight_for_CCA=torch.tensor(1.0),
    use_flash_attn=False,
)
```

`strict=True` then loads with no errors.

**Why not just use `strict=False`.** It would have worked, and it would have been wrong.
`strict=False` silences *every* mismatch, including a genuinely missing weight matrix —
which is the failure mode that produces a model that runs, trains, and is quietly
useless. The right move is to find out what the mismatch is rather than route around
it, and the answer here is reassuring: these two tensors are loss weights used only during
pretraining, inert for a forward pass. Nothing about the *model* was mismatched. Keeping
`strict=True` means the next mismatch, which might be real, still gets caught.

---

## Not a modification, but worth recording: three naming traps

`BertConfig` naming would suggest `hidden_size=512`, 18 layers,
`intermediate_size=2048`. EpiAgent's constructor does not use those names:

| BertConfig name | EpiAgent's constructor |
|---|---|
| `hidden_size` | `embedding_dim` |
| `num_hidden_layers` | `num_layers` |
| `intermediate_size` | **not an argument at all** |

`intermediate_size` is hardcoded at line 50 as `4 * embedding_dim`, which is 2048 — so
the requested value is what you get, but you cannot pass it and must not try.

Also: `epiagent/model.py` line 6 imports `torch_geometric`, a **second** unconditional
dependency that Phase 1 never exercised, because Phase 1 imports only our
`flash_attn.models.bert` and never `epiagent.model` itself. It was missing from this
machine. Installed with `python -m pip install torch_geometric` → 2.8.1, torch untouched
at 2.5.1+cu121.

One trap there too: plain `pip` on this machine resolves to `/usr/bin/python3` (3.10),
**not** the conda `python` (3.11.4) that owns torch. `python -m pip` is required, or the
package lands in an interpreter that nothing uses.

`torch_geometric` is needed only for `SGConv`, used by the GNN that smooths perturbation
embeddings over a Gene Ontology graph, which this project does not use. The dependency
exists purely to satisfy the import and is expected to stay unused.
