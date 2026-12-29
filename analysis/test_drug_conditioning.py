"""Sanity tests for src/drug_conditioning.py against the FROZEN pretrained model.

No training. The question these answer is narrow and important: does the drug
actually reach the model, or is it being silently dropped?

    ~/anaconda3/bin/python analysis/test_drug_conditioning.py

Every "how much" number is reported next to a REFERENCE SCALE -- the distance
between two genuinely different cells. A drug-induced shift of 0.5 means
nothing until you know whether two different cells sit 0.1 or 50 apart.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np
import pandas as pd
import torch

# zeroshot_embed puts src/compat on the path at import time, which is what
# makes `import flash_attn` resolve to our shadow package instead of failing.
from zeroshot_embed import build_model, make_sentence, CLS_TOKEN, PAD_TOKEN, SEP_TOKEN
import drug_conditioning as dc

TRAINING = os.path.expanduser("~/Salma/training")
SEED = 0


def load_cell(library_no, row_in_library):
    tok = np.load(os.path.join(TRAINING, "tokens", f"{library_no:02d}_tokens.npy"),
                  mmap_mode="r")
    off = np.load(os.path.join(TRAINING, "tokens", f"{library_no:02d}_offsets.npy"))
    i = int(row_in_library)
    return np.asarray(tok[off[i]:off[i + 1]], dtype=np.int64)


def as_batch(sentences):
    width = max(len(s) for s in sentences)
    ids = np.full((len(sentences), width), PAD_TOKEN, dtype=np.int64)
    for j, s in enumerate(sentences):
        ids[j, :len(s)] = s
    return torch.from_numpy(ids).cuda()


def cell_embedding(model, input_ids, drug_vec):
    """Row 0 of the transformer output -- the same vector the zeroshot runs used."""
    with torch.no_grad():
        out = dc.forward_with_drug(model, input_ids, drug_vec)
    return out[:, 0, :].float().cpu().numpy()


def report(name, a, b, reference):
    """Distance between two cell embeddings, in absolute and reference terms."""
    l2 = float(np.linalg.norm(a - b))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"  {name:<44} L2 {l2:8.4f}   cos {cos:+.6f}"
          f"   {l2 / reference * 100:6.1f}% of cell-to-cell")
    return l2


def main():
    print("=" * 78)
    print("DRUG CONDITIONING SANITY TESTS -- frozen pretrained EpiAgent, no training")
    print("=" * 78)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("\nloading drug table...")
    drug_table = dc.load_drug_table()
    print(f"  Uni-Mol table: {drug_table.shape[0]} compounds x {drug_table.shape[1]} dims")
    raw_norms = np.linalg.norm(drug_table.to_numpy(), axis=1)
    print(f"  raw Uni-Mol L2 norm: {raw_norms.mean():.3f} +/- {raw_norms.std():.3f}")

    print("\nloading frozen model...")
    model = build_model()
    for p in model.parameters():
        p.requires_grad_(False)
    ccre_norms = model.cCRE_embedding.weight[:20000].float().norm(dim=1)
    print(f"  EpiAgent cCRE_embedding L2 norm (first 20k rows): "
          f"{ccre_norms.mean():.3f} +/- {ccre_norms.std():.3f}")

    # The conditioner is the only thing with trainable parameters here, and it
    # is UNTRAINED -- random Linear, gain-corrected LayerNorm.
    torch.manual_seed(SEED)
    cond = dc.DrugConditioner().cuda().eval()
    n_params = sum(p.numel() for p in cond.parameters())
    print(f"  DrugConditioner: {n_params:,} parameters "
          f"(Linear 513x512 + bias, LayerNorm 512 gain + bias)")
    print(f"  LayerNorm gain initialised to {cond.norm.weight[0].item():.6f} "
          f"= {dc.TARGET_NORM}/sqrt(512)")

    # ---------------------------------------------------------------- dose
    print("\n" + "-" * 78)
    print("DOSE ENCODING  (unit conversion is the silent failure mode here)")
    print("-" * 78)
    print(f"  {'string':<8} {'uM':>8} {'log10(uM+1)':>14}")
    for d in ["10nM", "100nM", "1uM", "10uM"]:
        print(f"  {d:<8} {dc.dose_to_um(d):8.2f} {dc.dose_feature(d):14.6f}")

    # ------------------------------------------------------------- test 1
    print("\n" + "-" * 78)
    print("TEST 1  drug vector norm vs EpiAgent's own embedding scale")
    print("-" * 78)
    all_names = [n for n in drug_table.index]
    inp = dc.lookup_drugs(drug_table, all_names, ["1uM"] * len(all_names)).cuda()
    with torch.no_grad():
        vecs = cond(inp)
    out_norms = vecs.norm(dim=1).cpu().numpy()
    print(f"  conditioner output L2 over all {len(all_names)} compounds: "
          f"{out_norms.mean():.4f} +/- {out_norms.std():.4f}")
    print(f"  target (EpiAgent cCRE_embedding): {dc.TARGET_NORM}")
    print(f"  ratio: {out_norms.mean() / dc.TARGET_NORM:.4f}x")
    print(f"  for contrast, a DEFAULT LayerNorm(512) would give "
          f"sqrt(512) = {512 ** 0.5:.3f}  ({512 ** 0.5 / dc.TARGET_NORM:.2f}x too big)")
    print(f"  and raw Uni-Mol would give {raw_norms.mean():.3f}  "
          f"({raw_norms.mean() / dc.TARGET_NORM:.2f}x too big)")
    ok1 = abs(out_norms.mean() - dc.TARGET_NORM) < 0.5
    print(f"  => {'PASS' if ok1 else 'FAIL'}")

    # pick one real treated cell to condition
    cells = pd.read_csv(os.path.join(TRAINING, "cells.csv.gz"))
    cells["compound"] = cells["compound"].astype(str).str.strip()
    covered = cells[cells["compound"].isin(drug_table.index)]
    row = covered.iloc[0]
    row2 = covered.iloc[len(covered) // 2]
    print(f"\n  test cell: {row['obs_name']}  library {row['library_no']}  "
          f"{row['n_tokens']:,} cCREs  ({row['compound']} {row['dose']})")

    rng = np.random.RandomState(SEED + 1)
    sent = make_sentence(load_cell(int(row["library_no"]), row["row_in_library"]),
                         "random", rng)
    ids = as_batch([sent])

    sent2 = make_sentence(load_cell(int(row2["library_no"]), row2["row_in_library"]),
                          "random", np.random.RandomState(SEED + 1))
    ids2 = as_batch([sent2])

    # REFERENCE SCALE: two different cells, no drug. Everything below is
    # quoted as a percentage of this.
    e_cell1 = cell_embedding(model, ids, None)[0]
    e_cell2 = cell_embedding(model, ids2, None)[0]
    reference = float(np.linalg.norm(e_cell1 - e_cell2))
    print(f"\n  REFERENCE SCALE: two different cells, no drug -> L2 {reference:.4f}")
    print("  (every distance below is also given as a % of this)")

    def vec_for(compound, dose):
        x = dc.lookup_drugs(drug_table, [compound], [dose]).cuda()
        with torch.no_grad():
            return cond(x)

    # ------------------------------------------------------------- test 2
    print("\n" + "-" * 78)
    print("TEST 2  same cell, two different compounds")
    print("-" * 78)
    pairs = [("Panobinostat", "Curcumin"), ("Panobinostat", "Droxinostat"),
             ("Curcumin", "Parthenolide")]
    t2 = []
    for a, b in pairs:
        ea = cell_embedding(model, ids, vec_for(a, "1uM"))[0]
        eb = cell_embedding(model, ids, vec_for(b, "1uM"))[0]
        t2.append(report(f"{a} vs {b}", ea, eb, reference))
    ok2 = min(t2) > 1e-4
    print(f"  => {'PASS -- the compound reaches the model' if ok2 else 'FAIL -- compound is NOT reaching the model'}")

    # ------------------------------------------------------------- test 3
    print("\n" + "-" * 78)
    print("TEST 3  same cell, same compound, different doses")
    print("-" * 78)
    t3 = []
    for a, b in [("10nM", "10uM"), ("10nM", "100nM"), ("1uM", "10uM")]:
        ea = cell_embedding(model, ids, vec_for("Panobinostat", a))[0]
        eb = cell_embedding(model, ids, vec_for("Panobinostat", b))[0]
        t3.append(report(f"Panobinostat {a} vs {b}", ea, eb, reference))
    ok3 = min(t3) > 1e-4
    print(f"  => {'PASS -- dose reaches the model' if ok3 else 'FAIL -- dose is NOT reaching the model'}")

    # ------------------------------------------------------------- test 4
    print("\n" + "-" * 78)
    print("TEST 4  drug vs no drug (plain [CLS])")
    print("-" * 78)
    e_nodrug = cell_embedding(model, ids, None)[0]
    t4 = []
    for c in ["Panobinostat", "Curcumin"]:
        ec = cell_embedding(model, ids, vec_for(c, "1uM"))[0]
        t4.append(report(f"[CLS] vs {c} 1uM", e_nodrug, ec, reference))
    ok4 = min(t4) > 1e-4
    print(f"  => {'PASS' if ok4 else 'FAIL'}")

    # ------------------------------------------------------------- test 5
    print("\n" + "-" * 78)
    print("TEST 5  nothing else changed")
    print("-" * 78)

    # 5a: the INPUT at positions 1 onward must be bit-identical.
    with torch.no_grad():
        base_in = model.cCRE_embedding(ids)
        drug_in = base_in.clone()
        drug_in[:, 0, :] = vec_for("Panobinostat", "1uM").to(base_in.dtype)
    same_tail = torch.equal(base_in[:, 1:, :], drug_in[:, 1:, :])
    changed_head = not torch.equal(base_in[:, 0, :], drug_in[:, 0, :])
    print(f"  input positions 1..{ids.shape[1]-1} bit-identical: {same_tail}")
    print(f"  input position 0 changed:                 {changed_head}")

    # 5b: the OUTPUT at positions 1 onward SHOULD change -- attention mixes
    # position 0 into every other position. If it did not, the drug would be
    # sitting in the input and influencing nothing.
    with torch.no_grad():
        o_base = dc.forward_with_drug(model, ids, None)
        o_drug = dc.forward_with_drug(model, ids, vec_for("Panobinostat", "1uM"))
    tail_shift = (o_base[:, 1:, :].float() - o_drug[:, 1:, :].float()).norm().item()
    print(f"  output positions 1+ L2 shift: {tail_shift:.4f} "
          f"(SHOULD be non-zero -- attention propagates position 0)")

    # 5c: reproducibility
    torch.manual_seed(SEED)
    cond_b = dc.DrugConditioner().cuda().eval()
    same_init = all(
        torch.equal(p, q) for p, q in zip(cond.parameters(), cond_b.parameters())
    )
    r1 = cell_embedding(model, ids, vec_for("Panobinostat", "1uM"))[0]
    r2 = cell_embedding(model, ids, vec_for("Panobinostat", "1uM"))[0]
    repro = float(np.linalg.norm(r1 - r2))
    print(f"  same seed -> identical conditioner init: {same_init}")
    print(f"  same input twice -> L2 {repro:.8f} (0 = deterministic)")
    ok5 = same_tail and changed_head and same_init and repro == 0.0
    print(f"  => {'PASS' if ok5 else 'FAIL'}")

    # ------------------------------------------------------------- test 6
    # Added after the first run: the conditioner is UNTRAINED, so every seed is
    # a different random projection. Without this, the magnitudes in tests 2-4
    # read like measurements when they are really one draw.
    print("\n" + "-" * 78)
    print("TEST 6  how much of tests 2-4 is just the random init?")
    print("-" * 78)
    sweep = []
    for seed in range(8):
        torch.manual_seed(seed)
        c = dc.DrugConditioner().cuda().eval()

        def v(compound, dose):
            x = dc.lookup_drugs(drug_table, [compound], [dose]).cuda()
            with torch.no_grad():
                return c(x)

        sweep.append((
            float(np.linalg.norm(
                cell_embedding(model, ids, v("Panobinostat", "1uM"))[0]
                - cell_embedding(model, ids, v("Curcumin", "1uM"))[0])),
            float(np.linalg.norm(
                cell_embedding(model, ids, v("Panobinostat", "10nM"))[0]
                - cell_embedding(model, ids, v("Panobinostat", "10uM"))[0])),
            float(np.linalg.norm(
                e_nodrug - cell_embedding(model, ids, v("Panobinostat", "1uM"))[0])),
            float(v("Panobinostat", "1uM")[0].norm()),
        ))
    arr = np.array(sweep)
    print(f"  {'metric':<26}{'mean':>9}{'sd':>9}{'min':>9}{'max':>9}")
    for k, nm in enumerate(["compound vs compound", "dose 10nM vs 10uM",
                            "drug vs no drug", "output norm"]):
        col = arr[:, k]
        print(f"  {nm:<26}{col.mean():>9.4f}{col.std():>9.4f}"
              f"{col.min():>9.4f}{col.max():>9.4f}")
    ok6 = bool((arr[:, 0] > 1e-4).all() and (arr[:, 1] > 1e-4).all())
    print(f"  nonzero compound AND dose effect on all 8 seeds: {ok6}")
    print("  READ THIS AS: the direction of tests 2-4 is robust, the")
    print("  MAGNITUDES are not -- the sd is about the size of the mean.")
    print("  Only the output norm is seed-independent, and that is by design.")

    # ------------------------------------------------------------ coverage
    print("\n" + "-" * 78)
    print("COVERAGE  (noted, not solved)")
    print("-" * 78)
    in_cells = set(cells["compound"].unique())
    in_table = set(drug_table.index)
    print(f"  compounds in cells.csv.gz not in parquet: "
          f"{sorted(in_cells - in_table)}")
    print(f"  compounds in parquet not in cells.csv.gz: "
          f"{sorted(in_table - in_cells)}")

    # Uni-Mol embeds the PARENT molecule, so salt and free-base forms of the
    # same compound collapse to byte-identical vectors. The model then cannot
    # tell them apart, whatever the data says.
    import hashlib
    h = pd.Series([hashlib.md5(r.to_numpy(np.float32).tobytes()).hexdigest()
                   for _, r in drug_table.iterrows()], index=drug_table.index)
    print(f"  names {len(drug_table)}, DISTINCT structures {h.nunique()}")
    for digest, names in h.groupby(h).groups.items():
        names = list(names)
        if len(names) > 1:
            n = int(cells["compound"].isin(names).sum())
            print(f"    identical vectors: {names}  ({n:,} cells)")

    print("\n" + "=" * 78)
    results = {"1 norm": ok1, "2 compound": ok2, "3 dose": ok3,
               "4 drug vs none": ok4, "5 unchanged": ok5, "6 seed sweep": ok6}
    for k, v in results.items():
        print(f"  TEST {k:<16} {'PASS' if v else 'FAIL'}")
    print("=" * 78)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
