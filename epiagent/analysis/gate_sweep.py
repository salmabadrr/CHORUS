"""How much drug can the [CLS] slot take before it breaks?

A gate that starts closed means the conditioned model begins exactly where
the unconditioned one does. But training will open it, and the question
nobody has answered yet is what happens on the way up. This sweeps the gate
by hand, WITHOUT TRAINING, and measures the damage at each setting.

    gate 0.00   the slot is pure [CLS]. Identical to no_drug, by construction.
    gate 1.00   the drug at full strength.

The conditioner is untrained, so the vector it emits carries no information.
Every point below 0 on this curve is therefore pure cost: what substitution
takes away before anything is given back. Training has to beat that curve,
and where the curve falls off tells you how much room there is.

THE FOUR SHAPES, AND WHY THEY DIFFER
------------------------------------
    tanh          slot = cls + tanh(g) * drug          Flamingo's form
    linear        slot = cls + g * drug                no squashing
    sigmoid       slot = (1-a) * cls + a * drug        interpolation
    tanh_per_dim  per-dimension tanh gate              512 gates, not 1

The additive modes (tanh, linear, tanh_per_dim) grow the norm of the slot:
[CLS] and the drug are both at 13.39, so at full strength the sum can reach
26.8, which is twice anything the transformer saw in pretraining. The
sigmoid mode is a convex combination and stays at or below 13.39.

So the prediction worth testing is that sigmoid degrades more gracefully at
high gate values, because it never leaves the distribution, while the
additive modes fall off faster once the gate passes roughly 0.5. If that
holds, it is an argument for interpolation. If the additive modes hold up,
the norm argument was theoretical and the extra freedom is free.

At a given strength, tanh and linear produce IDENTICAL slots, since
set_strength inverts each activation to hit the same effective gate. They
differ only in how training moves, not in what they compute here. Both are
run anyway, as a check that the inversion is right: their curves must match
exactly, and if they do not, something is wrong with set_strength.

    ~/anaconda3/bin/python analysis/gate_sweep.py --smoke
    ~/anaconda3/bin/python analysis/gate_sweep.py \
        --split ~/thesis-data/.../exp2_dogma_compounds_compounds.csv
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import torch

import predict_treated_atac as pt
import drug_conditioning as dc

log = pt.log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", help="the split CSV; test compounds are used")
    ap.add_argument("--modes", default="tanh,linear,sigmoid,tanh_per_dim",
                    help="comma-separated, from DrugGate.MODES")
    ap.add_argument("--strengths", default="0,0.05,0.1,0.25,0.5,1.0",
                    help="comma-separated effective gate values to try")
    ap.add_argument("--conditions", type=int, default=12,
                    help="how many held-out conditions to average over")
    ap.add_argument("--peaks", type=int, default=50000)
    ap.add_argument("--top-diff", type=int, default=1000)
    ap.add_argument("--cells", type=int, default=16,
                    help="control cells per donor; fewer than the main run, "
                         "because this does many passes over the same cells")
    ap.add_argument("--min-treated", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "gate_sweep.csv"))
    args = ap.parse_args()
    if args.smoke:
        args.cells, args.peaks, args.conditions = 8, 5000, 2
        args.modes, args.strengths = "tanh,sigmoid", "0,1.0"

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    strengths = [float(s) for s in args.strengths.split(",") if s.strip()]
    for m in modes:
        if m not in dc.DrugGate.MODES:
            raise SystemExit(f"unknown mode {m!r}; expected from {dc.DrugGate.MODES}")

    rng = np.random.RandomState(args.seed)
    tokens = pt.Tokens()

    cells = pd.read_csv(os.path.join(pt.TRAINING, "cells.csv.gz"))
    cells["compound"] = cells["compound"].astype(str).str.strip()
    log(f"{len(cells):,} cells, {cells.compound.nunique()} compound labels")

    # ---- held-out compounds, exactly as predict_treated_atac picks them
    if args.split:
        sp = pd.read_csv(args.split)
        ccol = next(c for c in sp.columns if str(c).lower() in ("drug", "compound"))
        scol = next(c for c in sp.columns if str(c).lower() in ("subset", "split"))
        test_compounds = set(sp[sp[scol].astype(str).str.lower() == "test"][ccol]
                             .astype(str).str.strip())
    else:
        test_compounds = set(cells.compound.unique()) - {pt.CONTROL, pt.EXCLUDE}
    drug_table = dc.load_drug_table()
    test_compounds &= set(drug_table.index)
    log(f"{len(test_compounds)} held-out compounds with a structure embedding")

    treated = cells[cells.compound.isin(test_compounds)]
    conditions = [
        (c, d, donor, grp)
        for (c, d, donor), grp in treated.groupby(["compound", "dose", "donor"])
        if len(grp) >= args.min_treated
    ]
    if not conditions:
        raise SystemExit("nothing to score; lower --min-treated")
    # An evenly spaced subset rather than the first N, so the compounds are
    # not all from the start of the alphabet.
    if len(conditions) > args.conditions:
        idx = np.linspace(0, len(conditions) - 1, args.conditions).astype(int)
        conditions = [conditions[i] for i in idx]
    log(f"{len(conditions)} conditions in the sweep")

    log(f"choosing the {args.peaks:,} most common cCREs")
    counts = {}
    for _, r in cells.sample(n=min(3000, len(cells)), random_state=0).iterrows():
        for t in tokens(r["library_no"], r["row_in_library"]):
            counts[int(t)] = counts.get(int(t), 0) + 1
    peak_ids = np.array(sorted([t for t, _ in sorted(counts.items(),
                                                     key=lambda kv: -kv[1])][:args.peaks]),
                        dtype=np.int64)
    peak_pos = {int(t): i for i, t in enumerate(peak_ids)}
    log(f"{len(peak_ids):,} peaks kept")

    ctrl_rows, ctrl_observed = {}, {}
    for donor, grp in cells[cells.compound == pt.CONTROL].groupby("donor"):
        take = grp.sample(n=min(args.cells, len(grp)), random_state=args.seed)
        ctrl_rows[donor] = take
        ctrl_observed[donor] = pt.pseudobulk(take, tokens, peak_pos)
    log("control cells per donor: "
        + ", ".join(f"{d} {len(v)}" for d, v in ctrl_rows.items()))

    log("loading EpiAgent (frozen)")
    model = pt.build_model()
    decoder_w = model.signal_decoder.weight[peak_ids - pt.SPECIALS].float()
    decoder_b = model.signal_decoder.bias[peak_ids - pt.SPECIALS].float()
    conditioner = dc.DrugConditioner(seed=args.seed).cuda().eval()
    log(f"weights on GPU: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    sentences = {
        donor: [pt.make_sentence(tokens(r["library_no"], r["row_in_library"]), rng)
                for _, r in rows.iterrows()]
        for donor, rows in ctrl_rows.items()
    }

    def run(donor, drug_vec, gate):
        seqs = sentences[donor]
        acc = np.zeros(len(peak_ids), dtype=np.float64)
        for s in range(0, len(seqs), args.batch):
            chunk = seqs[s:s + args.batch]
            width = max(len(x) for x in chunk)
            ids = np.full((len(chunk), width), pt.PAD_TOKEN, dtype=np.int64)
            for j, x in enumerate(chunk):
                ids[j, :len(x)] = x
            acc += pt.predict(model, ids, decoder_w, decoder_b,
                              drug_vec, gate=gate).sum(axis=0)
        return acc / len(seqs)

    # ---- the drug vector per condition, computed once and reused by every
    #      (mode, strength). Only the gate changes between arms.
    vecs, moved, observed = {}, {}, {}
    for compound, dose, donor, grp in conditions:
        key = (compound, dose, donor)
        x = dc.lookup_drugs(drug_table, [compound], [dose])
        with torch.no_grad():
            vecs[key] = conditioner(x.cuda())[0]
        obs = pt.pseudobulk(grp, tokens, peak_pos)
        observed[key] = obs
        moved[key] = np.argsort(-np.abs(obs - ctrl_observed[donor]))[:args.top_diff]

    # ---- references: no drug at all, and the old replace behaviour
    log("reference pass: no drug, and the original replace mode")
    no_drug = {d: run(d, None, None) for d in ctrl_rows}
    rows_out = []
    for compound, dose, donor, grp in conditions:
        key = (compound, dose, donor)
        m = moved[key]
        rows_out.append({
            "mode": "no_drug", "strength": 0.0,
            "compound": compound, "dose": dose, "donor": donor,
            "r": pt.pearson(no_drug[donor][m], observed[key][m]),
        })

    replace_gate = dc.DrugGate(mode="replace").cuda().eval()
    for compound, dose, donor, grp in conditions:
        key = (compound, dose, donor)
        m = moved[key]
        pred = run(donor, vecs[key], replace_gate)
        rows_out.append({
            "mode": "replace", "strength": 1.0,
            "compound": compound, "dose": dose, "donor": donor,
            "r": pt.pearson(pred[m], observed[key][m]),
        })

    # ---- the sweep
    total = len(modes) * len(strengths)
    done, t0 = 0, time.time()
    for mode in modes:
        gate = dc.DrugGate(mode=mode).cuda().eval()
        for strength in strengths:
            gate.set_strength(strength)
            for compound, dose, donor, grp in conditions:
                key = (compound, dose, donor)
                m = moved[key]
                pred = run(donor, vecs[key], gate)
                rows_out.append({
                    "mode": mode, "strength": strength,
                    "compound": compound, "dose": dose, "donor": donor,
                    "r": pt.pearson(pred[m], observed[key][m]),
                })
            done += 1
            rate = done / (time.time() - t0)
            log(f"  {mode} gate {strength:g} done "
                f"({done}/{total}, eta {(total-done)/rate/60:.1f} min)")

    df = pd.DataFrame(rows_out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    base = df[df["mode"] == "no_drug"].r.mean()
    table = (df[~df["mode"].isin(["no_drug"])]
             .groupby(["mode", "strength"]).r.mean().reset_index())
    table["vs_no_drug"] = table.r - base

    print("\n" + "=" * 68)
    print(f"  gate sweep, {len(conditions)} held-out conditions, nothing trained")
    print("=" * 68)
    print(f"  no_drug reference                      r = {base:+.4f}")
    print()
    print(f"  {'mode':<14}{'gate':>8}{'r':>12}{'vs no_drug':>14}")
    for mode in ["replace"] + modes:
        part = table[table["mode"] == mode]
        if part.empty:
            continue
        for _, row in part.sort_values("strength").iterrows():
            print(f"  {row['mode']:<14}{row['strength']:>8.2f}"
                  f"{row['r']:>12.4f}{row['vs_no_drug']:>+14.4f}")
        print()
    print("  A gate of 0 must reproduce no_drug exactly, +0.0000. Anything")
    print("  else means the gate is not doing what it claims.")
    print("  tanh and linear must agree at every strength; they differ only")
    print("  in how training moves them, not in what they compute here.")
    print("=" * 68)
    print(f"\nper-condition scores written to {args.out}")


if __name__ == "__main__":
    main()
