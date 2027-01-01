"""Zero-shot embedding test: run frozen EpiAgent over a sample of real cells.

No training, no conditioning, no fine-tuning -- just the pretrained encoder,
to see whether the embeddings carry biological signal or mainly batch effect.

    python scripts/zeroshot_embed.py --n 6000
    python scripts/zeroshot_embed.py --n 6000 --sampling truncate   # the 22 Dec run

Writes to results/zeroshot/:
    embeddings.npy   float32 [n_cells, 512]   row 0 of transformer_outputs
    metadata.csv     one row per cell, same order as embeddings.npy

The UMAP is done separately (scripts/zeroshot_umap.py) so that this script
needs only torch, and umap-learn can live in its own environment.

CELLS OVER 8192 -- READ THIS
----------------------------
rank_embedding has 8192 rows, so [CLS] + cCREs + [SEP] must be <= 8192, which
leaves 8190 for content. About 53% of cells have more cCREs than that.

Default is --sampling random: random sampling WITHOUT replacement, re-sorted
to preserve TF-IDF order. That is what the paper specifies and what
EpiAgent/epiagent/dataset.py line 64 does. See make_sentence() below.

--sampling truncate keeps the top-ranked 8190 instead. That is what the
22 December run did, and it is kept so that run stays reproducible -- but it
is EpiAgent's is_random=False fallback, not the paper's method.

The two are not equivalent. Under truncation a 50,000-cCRE cell contributes
only its most distinctive 16%, while an 8,500-cCRE cell contributes nearly
everything, so the INPUT COMPOSITION varies with sequencing depth. The 22 Dec
run found UMAP axis 1 correlating +0.891 with n_tokens, and +0.938 within the
truncated cells alone -- where every input is the same length, so length was
never the mechanism. Re-running with random sampling tests how much of that
survives.

`n_tokens` is carried into metadata.csv either way, so the UMAP can always be
coloured by it. If the embedding separates by n_tokens, depth is driving the
picture rather than biology.
"""

import argparse #to handle the terminal commands
import os #work with files
import sys #control modules in python
import time #measure time

#---handle the path, why? when we import flash_attn it imports our empty file and not theirs
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src", "compat"))
###
import numpy as np
import pandas as pd
import torch #for pytorch sdpa
#checkpoint has the model weights
CHECKPOINT = os.path.expanduser("~/Salma/pretrained_EpiAgent.pth")
#the preporcessed data, fragments and compounds, etc
TRAINING = os.path.expanduser("~/Salma/training")
#the output directory is our output file
OUTDIR = os.path.join(REPO, "results", "zeroshot")
###############
#this match exactly epiagent implemintation
CLS_TOKEN = 1
PAD_TOKEN = 0
SEP_TOKEN = 2
MAX_RANK = 8192
# EpiAgent's own CellDataset uses max_length - 2: one slot for [CLS] at the
# front and one for [SEP] at the end. Matching that matters because the model
# was pretrained on sentences shaped that way.
MAX_TOKENS = MAX_RANK - 2


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

#why this is written not imported? we will need to reuse the whole CellDataset (class) as there is no seperate function for this, and we cant because our data is numpy array and this takes python instances which takes much higher space  (50k cells make up to 1.8 GB, in python it is around 16, and our dataset is around 457 million cells)
def make_sentence(cell, mode, rng):
    """One cell's cCRE tokens -> one input sentence of at most MAX_RANK tokens.

    This mirrors EpiAgent/epiagent/dataset.py CellDataset.__getitem__ exactly:

        if len(cell) > max_length - 2:
            if is_random:
                index = np.sort(np.random.choice(len(cell), max_length - 2,
                                                 replace=False))
                cell = cell[index]
            else:
                cell = cell[:max_length - 2]
        cell = [1] + cell.tolist() + [2]

    Two details that are easy to get wrong:

    * np.sort AFTER sampling. The cell sentence is ordered by TF-IDF, and
      EpiAgent's rank_embedding uses POSITION as the rank. Sampling without
      re-sorting would hand the model a shuffled ranking and wreck it.
    * replace=False. The paper specifies sampling without replacement, and
      their code does this correctly. (The replace=True calls elsewhere in
      dataset.py sample INACCESSIBLE cCREs for the loss -- unrelated.)

    mode: "random"   -- the paper's method; re-drawn on every call
          "truncate" -- keep the top-ranked ones; what the 22 Dec run did
    """
    #it is random sampling without replacement
    if len(cell) > MAX_TOKENS:
        if mode == "random":
            idx = np.sort(rng.choice(len(cell), MAX_TOKENS, replace=False))
            cell = cell[idx]
        else:
            cell = cell[:MAX_TOKENS]
    return np.concatenate([[CLS_TOKEN], cell, [SEP_TOKEN]])


def build_model():
    import flash_attn
    assert "src/compat" in flash_attn.__file__, "not our replacement encoder"
    sys.path.insert(0, os.path.expanduser("~/Salma/EpiAgent"))
    from epiagent.model import EpiAgent

    model = EpiAgent(
        #ٍSome of those arguments are actually redundant and already defined in the model but it is written here as a documentation for the architecture
        vocab_size=1355449, num_layers=18, embedding_dim=512,
        num_attention_heads=8, max_rank_embeddings=MAX_RANK,
        # see docs/epiagent-modifications.md -- needed for strict=True
        pos_weight_for_RLM=torch.tensor(1.0),
        pos_weight_for_CCA=torch.tensor(1.0),
        use_flash_attn=False,#default = true but we cant use it 
    ) #those other two are pretrining tasks buffers in the model they are defualted to false but here we want them true cause we will use same values in the checkpoints (already chosen weight, so we first defaulted to 1 and it will change)
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    del sd
    return model.eval().half().cuda()
#we return the evaluating model not training

def choose_cells(n_total, seed):
    """Spread the sample over every library, and keep all the controls we can.

    Sampling evenly per library rather than at random across the whole file is
    deliberate: library is the batch variable we most want to SEE in the UMAP,
    so every library has to be represented.
    """
    cells = pd.read_csv(os.path.join(TRAINING, "cells.csv.gz"))
    cells["compound"] = cells["compound"].astype(str).str.strip()
    rng = np.random.RandomState(seed)

    # Controls are the biologically important reference, and they are rare
    # (Vehicle 5,570 and No stim 4,555 of 297,448). Take a fixed slice of the
    # budget for them so they do not vanish into rounding.
    is_ctrl = cells["compound"].isin(["Vehicle", "No stim"])
    n_ctrl = min(int(n_total * 0.15), int(is_ctrl.sum()))
    ctrl = cells[is_ctrl].sample(n=n_ctrl, random_state=rng)

    treated = cells[~is_ctrl]
    per_lib = max(1, (n_total - n_ctrl) // treated["library_no"].nunique())
    #max(1, 100-20/4)
    #whether take per_lib or all cells in the library if it smaller than per_leb
    picks = [
        grp.sample(n=min(per_lib, len(grp)), random_state=rng)
        #library is library name, grp the cells themselves
        for library, grp in treated.groupby("library_no")
    ]
    out = pd.concat([ctrl] + picks, ignore_index=True)
    return out.sample(frac=1.0, random_state=rng).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling", choices=("random", "truncate"), default="random",
                    help="random = the paper's method (default). "
                         "truncate = top-ranked only, reproduces the 22 Dec run.")
    ap.add_argument("--repeats", type=int, default=1,
                    help="draws per cell, averaged. Only meaningful with "
                         "--sampling random; >1 reduces draw-to-draw noise.")
    ap.add_argument("--outdir", default=None,
                    help="where to write. Defaults to results/zeroshot_<mode>, "
                         "so a new run never overwrites an old one.")
    args = ap.parse_args()

    global OUTDIR
    OUTDIR = args.outdir or os.path.join(REPO, "results", f"zeroshot_{args.sampling}")
    if os.path.exists(os.path.join(OUTDIR, "embeddings.npy")):
        sys.exit(f"{OUTDIR}/embeddings.npy already exists -- move it aside or "
                 f"pass --outdir, so an earlier run is not overwritten")

    os.makedirs(OUTDIR, exist_ok=True)
    log("building model and loading weights (strict=True)")
    #we call the model and cgoose the cells
    model = build_model()
    log(f"weights on GPU: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    meta = choose_cells(args.n, args.seed)
    log(f"sampled {len(meta):,} cells from {meta['library_no'].nunique()} libraries, "
        f"{meta['donor'].nunique()} donors, {meta['compound'].nunique()} compounds")
    n_over = int((meta["n_tokens"] > MAX_TOKENS).sum())
    verb = "randomly sampled down to" if args.sampling == "random" else "truncated to"
    log(f"sampling mode: {args.sampling.upper()}"
        + (f", {args.repeats} draws averaged" if args.repeats > 1 else ""))
    log(f"{n_over:,} of {len(meta):,} ({100*n_over/len(meta):.1f}%) exceed the "
        f"limit and will be {verb} {MAX_TOKENS}")

    # Sort by length so each batch pads as little as possible, then undo the
    # ordering at the end so rows line up with metadata.csv.
    order = np.argsort(meta["n_tokens"].values, kind="stable")
    meta_sorted = meta.iloc[order].reset_index(drop=True)

    token_cache = {}
    embeddings = np.zeros((len(meta_sorted), 512), dtype=np.float32)
    # One RNG for the whole run, seeded, so the draws are reproducible.
    rng = np.random.RandomState(args.seed + 1)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for start in range(0, len(meta_sorted), args.batch):
        chunk = meta_sorted.iloc[start:start + args.batch]
        cells_raw = []
        for _, row in chunk.iterrows():
            lib = int(row["library_no"])
            if lib not in token_cache:
                token_cache[lib] = (
                    np.load(os.path.join(TRAINING, "tokens", f"{lib:02d}_tokens.npy"),
                            mmap_mode="r"),
                    np.load(os.path.join(TRAINING, "tokens", f"{lib:02d}_offsets.npy")),
                )
            tok, off = token_cache[lib]
            i = int(row["row_in_library"])
            cells_raw.append(np.asarray(tok[off[i]:off[i + 1]], dtype=np.int64))

        # With --repeats k each cell is embedded k times with independent
        # draws and the embeddings averaged. One draw is a sample of the cell;
        # the average of several is a better estimate of the cell itself.
        acc = np.zeros((len(cells_raw), 512), dtype=np.float32)
        for _ in range(args.repeats):
            seqs = [make_sentence(c, args.sampling, rng) for c in cells_raw]
            width = max(len(s) for s in seqs)
            batch_ids = np.full((len(seqs), width), PAD_TOKEN, dtype=np.int64)
            for j, s in enumerate(seqs):
                batch_ids[j, :len(s)] = s

            with torch.no_grad():
                out = model(torch.from_numpy(batch_ids).cuda(),
                            return_transformer_output=True)
            acc += out["transformer_outputs"][:, 0, :].float().cpu().numpy()

        embeddings[start:start + len(cells_raw)] = (
            acc / args.repeats
        )

        done = start + len(seqs)
        if done % (args.batch * 50) == 0 or done == len(meta_sorted):
            rate = done / (time.time() - t0)
            log(f"  {done:,}/{len(meta_sorted):,} cells  "
                f"({rate:.1f}/s, eta {(len(meta_sorted)-done)/rate/60:.1f} min, "
                f"peak {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB)")

    elapsed = time.time() - t0
    log(f"done in {elapsed/60:.1f} min ({len(meta_sorted)/elapsed:.1f} cells/s)")

    bad = (~np.isfinite(embeddings)).sum()
    log(f"non-finite values: {bad}")
    log(f"embedding stats: mean {embeddings.mean():+.5f} std {embeddings.std():.5f}")

    np.save(os.path.join(OUTDIR, "embeddings.npy"), embeddings)
    meta_sorted.to_csv(os.path.join(OUTDIR, "metadata.csv"), index=False)
    log(f"wrote {OUTDIR}/embeddings.npy {embeddings.shape} and metadata.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
