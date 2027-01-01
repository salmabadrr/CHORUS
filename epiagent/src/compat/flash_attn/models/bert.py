"""
A BertEncoder that behaves like flash-attn's, but runs on any GPU.

WHAT THIS HAS TO MATCH
----------------------
Two things must be identical to the real flash-attn, or the pretrained weights
will not load (or will load and give wrong answers):

1. PARAMETER NAMES. In PyTorch, an attribute name IS the state-dict key. The
   real package produces keys like:

       layers.0.mixer.Wqkv.weight     [1536, 512]   q, k and v fused
       layers.0.mixer.out_proj.weight [512, 512]
       layers.0.mlp.fc1.weight        [2048, 512]
       layers.0.mlp.fc2.weight        [512, 2048]
       layers.0.norm1.weight          [512]
       layers.0.norm2.weight          [512]

   so our attributes are named layers / mixer / Wqkv / out_proj / mlp / fc1 /
   fc2 / norm1 / norm2 too. Verify against the real checkpoint before trusting
   this -- see check_against_checkpoint() at the bottom.

2. THE ORDER OF OPERATIONS. flash-attn builds these blocks with prenorm=False,
   i.e. original BERT post-norm:

       h = norm1(dropout(attention(h)) + h)
       h = norm2(dropout(mlp(h))       + h)

   Note the norm comes AFTER the residual add, not before. Getting this
   backwards is a classic way to load weights successfully and still get
   garbage out.

WHAT IS DIFFERENT, AND WHY
--------------------------
flash-attn's own pure-PyTorch fallback computes attention like this:

    scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)

which builds the whole [batch, heads, seq, seq] score matrix. For our cells
that is fatal: at 8192 tokens with 8 heads in fp16 it is about 1 GB per cell
per layer, so even a batch of one will not fit in 16-24 GB.

We use F.scaled_dot_product_attention instead. It computes the same thing but
never materialises that matrix, and its memory-efficient backend runs on
Turing. This is the only mathematical difference, and it is a difference in
how the result is computed, not in what the result is.

STATUS: written from reading flash-attn v2.5.8 source, then verified against the
real weights. check_against_checkpoint() on pretrained_EpiAgent.pth reports
216/216 encoder tensors matching by name and shape (18 layers x 12 tensors:
Wqkv, out_proj, fc1, fc2, norm1, norm2, each with weight and bias) -- 0 missing,
0 unexpected, 0 shape mismatches, so the weights load with strict=True. This
file has since produced every zero-shot embedding in results/.

That check covers names and shapes only. It cannot see the post-norm ordering,
the qkv axis order or the GELU variant, because those have no parameters to
compare; they were verified by reading flash-attn's source and by the
embeddings behaving sensibly downstream.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MHA(nn.Module):
    """Multi-head self-attention. Named `mixer` inside each block.

    in:  x    [batch, seqlen, 512]
         key_padding_mask [batch, seqlen] bool, True = real token, False = padding
    out: y    [batch, seqlen, 512]
    """

    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads          # 512 / 8 = 64
        self.dropout_p = dropout
        # One matrix producing q, k and v at once: 512 -> 3 * 512.
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x, key_padding_mask=None, **kwargs):
        batch, seqlen, _ = x.shape

        # [B, S, 1536] -> [B, S, 3, H, D]. The real package reshapes with
        # "... (three h d) -> ... three h d", so `three` is the outer axis:
        # the first 512 columns are q, the next 512 k, the last 512 v.
        qkv = self.Wqkv(x).view(batch, seqlen, 3, self.num_heads, self.head_dim)

        # SDPA wants [B, H, S, D], so pull the head axis in front of seqlen.
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))

        attn_mask = None
        if key_padding_mask is not None:
            # [B, S] -> [B, 1, 1, S] so it broadcasts over heads and queries.
            # A boolean mask means "True = attend here".
            attn_mask = key_padding_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,                 # a cell sentence has no left-to-right order
        )

        # [B, H, S, D] -> [B, S, H*D] -> [B, S, 512]
        out = out.transpose(1, 2).reshape(batch, seqlen, self.embed_dim)
        return self.out_proj(out)


class Mlp(nn.Module):
    """Position-wise feed-forward. 512 -> 2048 -> 512."""

    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    """One transformer layer, post-norm (flash-attn builds these prenorm=False)."""

    def __init__(self, dim, num_heads, mlp_hidden, dropout=0.1,
                 attn_dropout=0.1, layer_norm_eps=1e-12):
        super().__init__()
        self.mixer = MHA(dim, num_heads, dropout=attn_dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.mlp = Mlp(dim, mlp_hidden)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim, eps=layer_norm_eps)

    def forward(self, hidden_states, mixer_kwargs=None):
        mixer_kwargs = mixer_kwargs or {}
        # residual add FIRST, then normalise -- this is post-norm
        mixer_out = self.mixer(hidden_states, **mixer_kwargs)
        hidden_states = self.norm1(self.dropout1(mixer_out) + hidden_states)
        mlp_out = self.mlp(hidden_states)
        hidden_states = self.norm2(self.dropout2(mlp_out) + hidden_states)
        return hidden_states


class BertEncoder(nn.Module):
    """The class EpiAgent actually imports.

    EpiAgent calls it in exactly one way (epiagent/model.py line 118):

        self.EpiAgent_transformer(ccre_embeddings + rank_embeddings,
                                  key_padding_mask=(input_ids != 0))

    in:  hidden_states    [batch, seqlen, 512]
         key_padding_mask [batch, seqlen] bool
    out: hidden_states    [batch, seqlen, 512]

    Row 0 of the output is the cell embedding EpiAgent uses downstream.
    """

    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            Block(
                dim=config.hidden_size,
                num_heads=config.num_attention_heads,
                mlp_hidden=config.intermediate_size,
                dropout=getattr(config, "hidden_dropout_prob", 0.1),
                attn_dropout=getattr(config, "attention_probs_dropout_prob", 0.1),
                layer_norm_eps=getattr(config, "layer_norm_eps", 1e-12),
            )
            for _ in range(config.num_hidden_layers)
        ])

    def forward(self, hidden_states, key_padding_mask=None, subset_mask=None):
        mixer_kwargs = ({"key_padding_mask": key_padding_mask}
                        if key_padding_mask is not None else None)
        for layer in self.layers:
            hidden_states = layer(hidden_states, mixer_kwargs=mixer_kwargs)
        if subset_mask is not None:
            hidden_states = hidden_states[subset_mask]
        return hidden_states


def check_against_checkpoint(checkpoint_path):
    """Compare our parameter names with the real pretrained checkpoint.

    Run this FIRST, before trusting anything above:

        python -c "import sys; sys.path.insert(0,'src/compat'); \
                   from flash_attn.models.bert import check_against_checkpoint; \
                   check_against_checkpoint('pretrained_EpiAgent.pth')"

    Any name printed under MISSING or UNEXPECTED means this file is wrong and
    needs fixing before going further.
    """
    from transformers import BertConfig

    sd = torch.load(checkpoint_path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]

    prefix = "EpiAgent_transformer."
    theirs = {k[len(prefix):]: tuple(v.shape)
              for k, v in sd.items() if k.startswith(prefix)}

    cfg = BertConfig(vocab_size=1355449, num_hidden_layers=18, hidden_size=512,
                     num_attention_heads=8, intermediate_size=2048,
                     max_position_embeddings=8192)
    ours = {k: tuple(v.shape) for k, v in BertEncoder(cfg).state_dict().items()}

    missing = sorted(set(theirs) - set(ours))
    unexpected = sorted(set(ours) - set(theirs))
    mismatched = sorted(k for k in set(theirs) & set(ours) if theirs[k] != ours[k])

    print(f"checkpoint encoder tensors : {len(theirs)}")
    print(f"ours                       : {len(ours)}")
    for label, items in (("MISSING (in checkpoint, not in ours)", missing),
                         ("UNEXPECTED (in ours, not in checkpoint)", unexpected)):
        print(f"\n{label}: {len(items)}")
        for k in items[:10]:
            print("   ", k)
    print(f"\nSHAPE MISMATCHES: {len(mismatched)}")
    for k in mismatched[:10]:
        print(f"    {k}: checkpoint {theirs[k]} vs ours {ours[k]}")

    if not (missing or unexpected or mismatched):
        print("\nPERFECT MATCH - the weights will load with strict=True")
    return not (missing or unexpected or mismatched)
