"""Confirm gradients actually reach DrugConditioner.proj. NOT a training run.

A placeholder loss over 200 cells for one pass. The only question is whether
drug_proj receives gradient and moves; the loss value means nothing
biologically.

    ~/anaconda3/bin/python analysis/grad_check_drug.py
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np, pandas as pd, torch
from zeroshot_embed import build_model, make_sentence, PAD_TOKEN
import drug_conditioning as dc

TRAINING = os.path.expanduser("~/Salma/training")
SEED, N_CELLS, BATCH = 0, 200, 2


def load_cell(lib, row):
    tok = np.load(f"{TRAINING}/tokens/{lib:02d}_tokens.npy", mmap_mode="r")
    off = np.load(f"{TRAINING}/tokens/{lib:02d}_offsets.npy")
    return np.asarray(tok[off[int(row)]:off[int(row) + 1]], dtype=np.int64)


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    table = dc.load_drug_table()
    model = build_model()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(SEED)
    cond = dc.DrugConditioner().cuda().train()
    opt = torch.optim.AdamW(cond.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler()

    cells = pd.read_csv(f"{TRAINING}/cells.csv.gz")
    cells["compound"] = cells["compound"].astype(str).str.strip()
    cells = cells[cells["compound"].isin(table.index)]
    sample = cells.sample(n=N_CELLS, random_state=SEED).reset_index(drop=True)

    # Placeholder target: one fixed random 512-d vector per compound. Pushing
    # each cell toward its compound's target is an arbitrary objective that
    # nonetheless requires the compound to reach the output, so gradient must
    # flow through drug_proj for the loss to fall at all.
    g = torch.Generator().manual_seed(SEED)
    comps = sorted(sample["compound"].unique())
    targets = {c: torch.randn(512, generator=g).cuda() for c in comps}
    print(f"{len(sample)} cells, {len(comps)} compounds, batch {BATCH}")

    w0 = cond.proj.weight.detach().clone()
    n0 = cond.norm.weight.detach().clone()
    rng = np.random.RandomState(SEED + 1)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for step in range(len(sample) // BATCH):
        chunk = sample.iloc[step * BATCH:(step + 1) * BATCH]
        seqs = [make_sentence(load_cell(int(r["library_no"]), r["row_in_library"]),
                              "random", rng) for _, r in chunk.iterrows()]
        width = max(len(s) for s in seqs)
        ids = np.full((len(seqs), width), PAD_TOKEN, dtype=np.int64)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = s
        ids = torch.from_numpy(ids).cuda()

        x = dc.lookup_drugs(table, chunk["compound"].tolist(),
                            chunk["dose"].tolist()).cuda()
        tgt = torch.stack([targets[c] for c in chunk["compound"]])

        with torch.autocast("cuda", dtype=torch.float16):
            out = dc.forward_with_drug(model, ids, cond(x))
            loss = torch.nn.functional.mse_loss(out[:, 0, :].float(), tgt)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if step == 0:
            scaler.unscale_(opt)
            gp = cond.proj.weight.grad
            gn = cond.norm.weight.grad
            print(f"\nSTEP 0 GRADIENTS")
            print(f"  proj.weight.grad is None: {gp is None}")
            print(f"  proj.weight.grad  L2 {gp.norm().item():.6e}  "
                  f"non-zero {int((gp != 0).sum()):,}/{gp.numel():,}")
            print(f"  norm.weight.grad  L2 {gn.norm().item():.6e}  "
                  f"non-zero {int((gn != 0).sum()):,}/{gn.numel():,}")
            frozen = [n for n, p in model.named_parameters() if p.grad is not None]
            print(f"  frozen model params with a .grad: {len(frozen)} (want 0)")
        scaler.step(opt); scaler.update()
        losses.append(loss.item())
        if step % 20 == 0 or step == len(sample) // BATCH - 1:
            print(f"  step {step:3d}  loss {loss.item():.5f}  "
                  f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

    print(f"\nloss first 10 mean {np.mean(losses[:10]):.5f} -> "
          f"last 10 mean {np.mean(losses[-10:]):.5f}")
    print(f"proj.weight moved L2 {(cond.proj.weight.detach()-w0).norm().item():.6f}")
    print(f"norm.weight moved L2 {(cond.norm.weight.detach()-n0).norm().item():.6f}")
    print(f"norm gain now {cond.norm.weight.mean().item():.6f} (init 0.591760)")
    with torch.no_grad():
        v = cond(dc.lookup_drugs(table, ["Panobinostat"], ["1uM"]).cuda())
    print(f"drug vector norm after training: {v.norm().item():.4f} (target 13.39)")
    print(f"{len(losses)} steps in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
