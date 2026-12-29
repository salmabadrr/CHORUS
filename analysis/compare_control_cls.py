"""Plain [CLS], or the null vector? The control-handling comparison.

Vehicle cells have no molecule, so there is no Uni-Mol row to look up for
them. Two ways to handle that, and this script measures both:

  plain cls     leave position 0 alone. The cell keeps EpiAgent's own [CLS]
                embedding, exactly as in the unmodified model.
  null vector   substitute DrugConditioner's learnable null_compound, so a
                control cell goes through the same code path as a treated
                one.

THE THIRD ARM, AND WHY IT IS THE IMPORTANT ONE
----------------------------------------------
The null vector is UNTRAINED here. A random direction in the [CLS] slot
destroys the summary the model was pretrained to read, so the null vector
will almost certainly lose. That on its own would say nothing about the
design, only that random vectors are bad.

So a third arm is scored: a random vector at the same norm, 13.390, with
several seeds. Read the three together:

  null ~= random      the null vector is behaving like any random direction,
                      which is what an untrained parameter should do. The gap
                      from plain cls is then the COST OF SUBSTITUTION, the
                      thing training would have to earn back.
  null << random      something is wrong with the null vector specifically.
  null >> random      it landed somewhere useful by luck, worth a look.

So this run does not crown a winner. It measures the size of the hole that
training has to climb out of, and that number is what makes the design
choice afterwards.

WHAT IS PREDICTED, AND AGAINST WHAT
-----------------------------------
Control cells go in, the signal decoder predicts accessibility, and the
prediction is scored against the observed profile of a DISJOINT set of
Vehicle cells from the same donor. Disjoint matters: scoring against the
very cells whose tokens went in would reward copying the input.

Two peak sets are reported:

  all peaks     the full subset kept, a broad reconstruction score.
  moved peaks   the peaks that drugs actually shift in this donor, which is
                where predict_treated_atac.py is scored. The same region of
                the genome, so the two experiments can be read together.

Nothing is trained. EpiAgent is frozen, the conditioner is at its
initialisation.

    ~/anaconda3/bin/python analysis/compare_control_cls.py --smoke
    ~/anaconda3/bin/python analysis/compare_control_cls.py
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import torch

# Everything shared with the treated-prediction run is imported rather than
# copied, so the two experiments cannot drift apart: same tokenizer, same
# sentence construction, same pseudobulk, same model build, same forward.
import predict_treated_atac as pt
import drug_conditioning as dc

CONTROL = pt.CONTROL
EXCLUDE = pt.EXCLUDE
log = pt.log


def most_common_peaks(cells, tokens, n_peaks, n_sample=3000):
    """The n_peaks most commonly accessible cCREs, as predict_treated does."""
    counts = {}
    for _, r in cells.sample(n=min(n_sample, len(cells)), random_state=0).iterrows():
        for t in tokens(r["library_no"], r["row_in_library"]):
            counts[int(t)] = counts.get(int(t), 0) + 1
    peak_ids = [t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])][:n_peaks]
    peak_ids = np.array(sorted(peak_ids), dtype=np.int64)
    return peak_ids, {int(t): i for i, t in enumerate(peak_ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peaks", type=int, default=50000,
                    help="how many of the most common cCREs to score over")
    ap.add_argument("--top-diff", type=int, default=1000,
                    help="peaks drugs move most, where predict_treated is scored")
    ap.add_argument("--cells", type=int, default=32,
                    help="control cells fed to the model, per donor")
    ap.add_argument("--target-cells", type=int, default=64,
                    help="DISJOINT control cells used as the target, per donor")
    ap.add_argument("--random-seeds", type=int, default=3,
                    help="how many random vectors to average the third arm over")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="8 cells and 5,000 peaks, to check it runs at all")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "control_cls.csv"))
    args = ap.parse_args()
    if args.smoke:
        args.cells, args.target_cells, args.peaks, args.random_seeds = 8, 16, 5000, 1

    rng = np.random.RandomState(args.seed)
    tokens = pt.Tokens()

    cells = pd.read_csv(os.path.join(pt.TRAINING, "cells.csv.gz"))
    cells["compound"] = cells["compound"].astype(str).str.strip()
    log(f"{len(cells):,} cells, {cells.compound.nunique()} compound labels")

    log(f"choosing the {args.peaks:,} most common cCREs")
    peak_ids, peak_pos = most_common_peaks(cells, tokens, args.peaks)
    log(f"{len(peak_ids):,} peaks kept")

    # ---- per donor: input cells, disjoint target cells, and the moved peaks
    donors = {}
    for donor, grp in cells[cells.compound == CONTROL].groupby("donor"):
        need = args.cells + args.target_cells
        if len(grp) < need:
            log(f"  donor {donor}: only {len(grp)} Vehicle cells, need {need}, skipped")
            continue
        shuffled = grp.sample(frac=1.0, random_state=args.seed)
        fed = shuffled.iloc[:args.cells]
        held = shuffled.iloc[args.cells:args.cells + args.target_cells]

        observed = pt.pseudobulk(held, tokens, peak_pos)

        # Where drugs actually act in this donor. Pooled over every treated
        # cell, so the peak choice does not depend on any one compound and
        # nothing about the control arms influences it.
        treated = cells[(cells.donor == donor)
                        & (~cells.compound.isin([CONTROL, EXCLUDE]))]
        if args.smoke:
            treated = treated.sample(n=min(400, len(treated)), random_state=0)
        treated_profile = pt.pseudobulk(treated, tokens, peak_pos)
        moved = np.argsort(-np.abs(treated_profile - observed))[:args.top_diff]

        donors[donor] = {
            "fed": fed, "observed": observed, "moved": moved,
            "n_treated": len(treated),
        }
        log(f"  donor {donor}: {len(fed)} cells in, {len(held)} held out as target, "
            f"{len(treated):,} treated cells define the moved peaks")
    if not donors:
        raise SystemExit("no donor had enough Vehicle cells")

    log("loading EpiAgent (frozen)")
    model = pt.build_model()
    decoder_w = model.signal_decoder.weight[peak_ids - pt.SPECIALS].float()
    decoder_b = model.signal_decoder.bias[peak_ids - pt.SPECIALS].float()
    conditioner = dc.DrugConditioner(seed=args.seed).cuda().eval()
    log(f"weights on GPU: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    # The sentences, built once per donor and reused by every arm, so the
    # arms differ in position 0 and in nothing else.
    sentences = {
        donor: [pt.make_sentence(tokens(r["library_no"], r["row_in_library"]), rng)
                for _, r in d["fed"].iterrows()]
        for donor, d in donors.items()
    }

    def run(donor, drug_vec):
        seqs = sentences[donor]
        acc = np.zeros(len(peak_ids), dtype=np.float64)
        for s in range(0, len(seqs), args.batch):
            chunk = seqs[s:s + args.batch]
            width = max(len(x) for x in chunk)
            ids = np.full((len(chunk), width), pt.PAD_TOKEN, dtype=np.int64)
            for j, x in enumerate(chunk):
                ids[j, :len(x)] = x
            acc += pt.predict(model, ids, decoder_w, decoder_b, drug_vec).sum(axis=0)
        return acc / len(seqs)

    # ---- the three kinds of vector
    drug_table = dc.load_drug_table()
    x, mask = dc.lookup_drugs(drug_table, [CONTROL], ["1uM"], return_control_mask=True)
    with torch.no_grad():
        null_vec = conditioner(x.cuda(), mask.cuda())[0]
    log(f"null vector norm {null_vec.norm().item():.3f}, "
        f"target {dc.TARGET_NORM:.3f}")

    def random_vec(seed):
        """A random direction at EpiAgent's own embedding scale.

        Matched in norm to the null vector so the only difference between the
        two arms is direction, not size.
        """
        gen = torch.Generator().manual_seed(1000 + seed)
        v = torch.randn(dc.EMBED_DIM, generator=gen)
        return (v * (dc.TARGET_NORM / v.norm())).cuda()

    # ---- score every arm
    rows = []
    for donor, d in donors.items():
        observed, moved = d["observed"], d["moved"]

        arms = [("plain_cls", None), ("null_vector", null_vec)]
        arms += [(f"random_{k}", random_vec(k)) for k in range(args.random_seeds)]

        for name, vec in arms:
            predicted = run(donor, vec)
            rows.append({
                "donor": donor,
                "arm": name,
                "r_all_peaks": pt.pearson(predicted, observed),
                "r_moved_peaks": pt.pearson(predicted[moved], observed[moved]),
            })
            log(f"  {donor} {name:<12} "
                f"all {rows[-1]['r_all_peaks']:+.4f}  "
                f"moved {rows[-1]['r_moved_peaks']:+.4f}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    # ---- summary: random arms collapse into one line with their spread
    df["group"] = np.where(df.arm.str.startswith("random_"), "random", df.arm)
    summary = df.groupby("group")[["r_all_peaks", "r_moved_peaks"]].agg(["mean", "std"])

    print("\n" + "=" * 66)
    print(f"  control handling, {len(donors)} donor(s), frozen model, nothing trained")
    print("=" * 66)
    print(f"  {'arm':<14}{'all peaks':>22}{'moved peaks':>22}")
    for group in ("plain_cls", "null_vector", "random"):
        if group not in summary.index:
            continue
        a = summary.loc[group, ("r_all_peaks", "mean")]
        b = summary.loc[group, ("r_moved_peaks", "mean")]
        sa = summary.loc[group, ("r_all_peaks", "std")]
        sb = summary.loc[group, ("r_moved_peaks", "std")]
        sa = 0.0 if pd.isna(sa) else sa
        sb = 0.0 if pd.isna(sb) else sb
        print(f"  {group:<14}{a:>+14.4f} +/- {sa:.4f}{b:>+14.4f} +/- {sb:.4f}")

    if {"plain_cls", "null_vector"} <= set(summary.index):
        cost = (summary.loc["null_vector", ("r_moved_peaks", "mean")]
                - summary.loc["plain_cls", ("r_moved_peaks", "mean")])
        print()
        print(f"  cost of substituting, on moved peaks: {cost:+.4f}")
        if "random" in summary.index:
            gap = (summary.loc["null_vector", ("r_moved_peaks", "mean")]
                   - summary.loc["random", ("r_moved_peaks", "mean")])
            print(f"  null vector vs a random one        : {gap:+.4f}")
            print()
            print("  A gap near zero is the expected result: an untrained null")
            print("  vector is a random direction. The line above it is what")
            print("  training the null vector would have to earn back.")
    print("=" * 66)
    print(f"\nper-donor scores written to {args.out}")


if __name__ == "__main__":
    main()
