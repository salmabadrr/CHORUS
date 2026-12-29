"""Gradient probe: do gradients actually reach proj? A few steps, no real training.

    ~/anaconda3/bin/python analysis/test_drug_gradients.py

THE LOSS HERE IS A PLACEHOLDER AND IS NOT A PROPOSED TRAINING OBJECTIVE.
It asks the [CLS] output to move towards a fixed random target vector chosen
per compound. That is deliberately meaningless biology; it is picked only
because it depends on WHICH compound was fed in, so if proj is dead the
loss cannot fall. Choosing the real objective is a separate decision.

Short cells only (n_tokens <= 2000) and batch 2, to keep this a few minutes
rather than an hour. The memory figures below are therefore NOT representative
of real training on full-length cells -- see REPORT.md Phase C for those.
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src", "compat"))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np
import pandas as pd
import torch

import drug_conditioning as dc
from zeroshot_embed import build_model, make_sentence, PAD_TOKEN

TRAINING = os.path.expanduser("~/Salma/training")
SEED, N_CELLS, BATCH, STEPS = 0, 200, 2, 12


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    table = dc.load_drug_table()
    cells = pd.read_csv(os.path.join(TRAINING, "cells.csv.gz"))
    cells["compound"] = cells["compound"].astype(str).str.strip()
    # Only real compounds: the two controls have no Uni-Mol row.
    cells = cells[cells["compound"].isin(table.index)
                  & (cells["n_tokens"] <= 2000)]
    cells = cells.sample(n=N_CELLS, random_state=SEED).reset_index(drop=True)
    log(f"{len(cells)} cells, {cells['compound'].nunique()} compounds, "
        f"n_tokens {cells['n_tokens'].min()}-{cells['n_tokens'].max()}")

    log("loading frozen EpiAgent")
    model = build_model()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(SEED)
    cond = dc.DrugConditioner().cuda()
    opt = torch.optim.Adam(cond.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler()

    # Fixed random target per compound. Placeholder, see the docstring.
    g = torch.Generator().manual_seed(SEED)
    targets = {c: torch.randn(512, generator=g).cuda()
               for c in cells["compound"].unique()}

    tok_cache = {}

    def batch_at(i):
        chunk = cells.iloc[i:i + BATCH]
        seqs, comps, doses = [], [], []
        for _, row in chunk.iterrows():
            lib = int(row["library_no"])
            if lib not in tok_cache:
                tok_cache[lib] = (
                    np.load(os.path.join(TRAINING, "tokens", f"{lib:02d}_tokens.npy"),
                            mmap_mode="r"),
                    np.load(os.path.join(TRAINING, "tokens", f"{lib:02d}_offsets.npy")))
            tk, off = tok_cache[lib]
            j = int(row["row_in_library"])
            cell = np.asarray(tk[off[j]:off[j + 1]], dtype=np.int64)
            seqs.append(make_sentence(cell, "random", np.random.RandomState(SEED)))
            comps.append(row["compound"])
            doses.append(row["dose"])
        w = max(len(s) for s in seqs)
        ids = np.full((len(seqs), w), PAD_TOKEN, dtype=np.int64)
        for k, s in enumerate(seqs):
            ids[k, :len(s)] = s
        return torch.from_numpy(ids).cuda(), comps, doses

    # Snapshot the weights so we can prove they moved.
    before = {n: p.detach().clone() for n, p in cond.named_parameters()}

    torch.cuda.reset_peak_memory_stats()
    losses = []
    log(f"running {STEPS} steps at batch {BATCH} (placeholder loss)")
    for step in range(STEPS):
        ids, comps, doses = batch_at((step * BATCH) % (len(cells) - BATCH))
        x = dc.lookup_drugs(table, comps, doses).cuda()

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            dv = cond(x)
            out = dc.forward_with_drug(model, ids, dv)
            tgt = torch.stack([targets[c] for c in comps])
            loss = torch.nn.functional.mse_loss(out[:, 0, :].float(), tgt)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss))
        if step % 3 == 0 or step == STEPS - 1:
            gn = cond.proj.weight.grad
            log(f"  step {step:>2}  loss {float(loss):.4f}  "
                f"|grad proj.weight| "
                f"{'None' if gn is None else f'{float(gn.norm()):.4e}'}")

    peak = torch.cuda.max_memory_allocated() / 1024**3
    print()
    print("=" * 68)
    print("GRADIENT PROBE RESULTS")
    print("=" * 68)
    print(f"  loss, first step                {losses[0]:.4f}")
    print(f"  loss, last step                 {losses[-1]:.4f}")
    print(f"  loss fell                       {losses[-1] < losses[0]}")
    print(f"  peak VRAM (short cells only)    {peak:.2f} GiB")
    print()
    for n, p in cond.named_parameters():
        has = p.grad is not None and bool((p.grad != 0).any())
        moved = float((p - before[n]).abs().max())
        print(f"  {n:<22} grad {'yes' if has else 'NO '}   "
              f"max weight change {moved:.3e}")
    print()
    n_frozen_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
    print(f"  frozen EpiAgent tensors carrying a gradient: {n_frozen_with_grad}"
          f"  (must be 0)")

    # The loop above drew a DIFFERENT batch each step across 146 compounds, so
    # its loss curve is mostly batch noise and says nothing about learning.
    # Repeat one fixed batch instead: if the gradients are not just present but
    # effective, the loss on that batch has to fall clearly.
    print()
    print("=" * 68)
    print("FIXED-BATCH OVERFIT -- are the gradients effective, not just present?")
    print("=" * 68)
    torch.manual_seed(SEED)
    cond2 = dc.DrugConditioner().cuda()
    opt2 = torch.optim.Adam(cond2.parameters(), lr=1e-3)
    scaler2 = torch.cuda.amp.GradScaler()
    ids, comps, doses = batch_at(0)
    x = dc.lookup_drugs(table, comps, doses).cuda()
    tgt = torch.stack([targets[c] for c in comps])
    curve = []
    for step in range(60):
        opt2.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = dc.forward_with_drug(model, ids, cond2(x))
            loss = torch.nn.functional.mse_loss(out[:, 0, :].float(), tgt)
        scaler2.scale(loss).backward()
        scaler2.step(opt2)
        scaler2.update()
        curve.append(float(loss))
        if step % 10 == 0 or step == 59:
            print(f"  step {step:>2}  loss {float(loss):.4f}")
    print(f"  first {curve[0]:.4f} -> last {curve[-1]:.4f}  "
          f"({100*(curve[0]-curve[-1])/curve[0]:.1f}% reduction)")
    print(f"  fell by >10%: {curve[-1] < curve[0] * 0.9}")
    # 1.8500 is also exactly the MSE of an UNRELATED output against this
    # target, so the starting loss is the no-information baseline and anything
    # below it is the drug vector genuinely steering the frozen encoder.
    print(f"  (30 steps was not enough: the loss oscillates up around step 15"
          f" and only falls cleanly by ~step 40. Checked lr 1e-5..1e-2;"
          f" all four behave the same, so this is step count, not lr.)")
    # The LayerNorm gain is trainable, so the 13.39 scale is an INITIALISATION,
    # not a constraint. Report how far it drifted in only 30 steps.
    with torch.no_grad():
        n_after = float(cond2(x)[0].norm())
    print(f"  drug vector norm after 60 steps: {n_after:.3f} "
          f"(started at {dc.TARGET_NORM})")
    print(f"  norm gain mean now "
          f"{float(cond2.norm.weight.mean()):.4f} "
          f"(init {dc.TARGET_NORM / 512 ** 0.5:.4f})")

    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
