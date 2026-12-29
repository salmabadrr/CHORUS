"""Predict the treated ATAC profile from control cells plus a drug, frozen.

This is the real question: take cells that were never treated, tell the model
which drug to imagine, and see whether what it predicts matches the cells that
really did get that drug. No fine-tuning. EpiAgent's own weights, unchanged.

    control cell tokens ---> EpiAgent ---> signal_decoder ---> predicted peaks
            ^
            |
      drug vector in the [CLS] slot

THE THREE NUMBERS
-----------------
A correlation alone says nothing, so every run reports three:

  no change     use the observed CONTROL profile as the prediction. Chromatin
                is mostly unchanged by a drug, so this scores high and is the
                honest bar to clear.
  no drug       run the same control cells through the model with the [CLS]
                slot left alone. This is the model with no drug information.
                It isolates what the drug vector adds.
  with drug     the real prediction.

"with drug" has to beat "no drug" or the conditioning does nothing, and it has
to beat "no change" or the whole model does nothing.

WHY IT IS HONEST
----------------
Test compounds come from the held-out split, so the model has never seen them.
Nothing is trained here at all, so there is no way for the test set to leak in
through fitting. Control cells are matched by donor.

The conditioner's weights are random and untrained, so expect this to be a
floor, not a win. It tells you what the pretrained model gives you for free,
which is the thing any training later has to beat.

    ~/anaconda3/bin/python analysis/predict_treated_atac.py --smoke
    ~/anaconda3/bin/python analysis/predict_treated_atac.py \
        --split ~/thesis-data/.../exp2_dogma_compounds_compounds.csv
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src", "compat"))
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np
import pandas as pd
import torch

import drug_conditioning as dc

CHECKPOINT = os.path.expanduser("~/Salma/pretrained_EpiAgent.pth")
TRAINING = os.path.expanduser("~/Salma/training")

CLS_TOKEN, PAD_TOKEN, SEP_TOKEN = 1, 0, 2
MAX_RANK = 8192
MAX_TOKENS = MAX_RANK - 2
SPECIALS = 4          # tokenization.py adds +4, so decoder column = token - 4
CONTROL = "Vehicle"
EXCLUDE = "No stim"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------- tokens


class Tokens:
    """Reads one cell's accessible cCREs out of the per-library token files."""

    def __init__(self):
        self.cache = {}

    def __call__(self, library, row):
        library = int(library)
        if library not in self.cache:
            self.cache[library] = (
                np.load(os.path.join(TRAINING, "tokens", f"{library:02d}_tokens.npy"),
                        mmap_mode="r"),
                np.load(os.path.join(TRAINING, "tokens", f"{library:02d}_offsets.npy")),
            )
        tok, off = self.cache[library]
        i = int(row)
        return np.asarray(tok[off[i]:off[i + 1]], dtype=np.int64)


def make_sentence(cell, rng):
    """Same as scripts/zeroshot_embed.py: random sample, then re-sort."""
    if len(cell) > MAX_TOKENS:
        cell = cell[np.sort(rng.choice(len(cell), MAX_TOKENS, replace=False))]
    return np.concatenate([[CLS_TOKEN], cell, [SEP_TOKEN]])


def pseudobulk(rows, tokens, peak_pos):
    """Fraction of these cells in which each peak of interest is accessible.

    peak_pos maps a token id to its slot in the output vector. A cCRE that is
    not in our peak subset is skipped.
    """
    out = np.zeros(len(peak_pos), dtype=np.float64)
    for _, r in rows.iterrows():
        for t in tokens(r["library_no"], r["row_in_library"]):
            slot = peak_pos.get(int(t))
            if slot is not None:
                out[slot] += 1.0
    return out / max(len(rows), 1)


# ----------------------------------------------------------------- model


def build_model():
    import flash_attn
    assert "src/compat" in flash_attn.__file__, "not our replacement encoder"
    sys.path.insert(0, os.path.expanduser("~/Salma/EpiAgent"))
    from epiagent.model import EpiAgent

    model = EpiAgent(
        vocab_size=1355449, num_layers=18, embedding_dim=512,
        num_attention_heads=8, max_rank_embeddings=MAX_RANK,
        pos_weight_for_RLM=torch.tensor(1.0),
        pos_weight_for_CCA=torch.tensor(1.0),
        use_flash_attn=False,
    )
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd.get("state_dict", sd), strict=True)
    del sd
    return model.eval().half().cuda()


@torch.no_grad()
def predict(model, batch_ids, decoder_w, decoder_b, drug_vec=None, gate=None):
    """One forward pass, optionally with the drug in the [CLS] slot.

    This repeats EpiAgent.forward by hand because we need to reach inside and
    swap position 0 before the transformer runs, which its forward() gives no
    way to do. Everything else is identical, the inverted key_padding_mask
    included, because that is their convention and the weights expect it.
    """
    ids = torch.from_numpy(batch_ids).cuda()
    ccre = model.cCRE_embedding(ids)

    if drug_vec is not None:
        # Replace the [CLS] slot, exactly as EpiAgent_PT does. The rank
        # embedding for position 0 is still added on top afterwards.
        #
        # With a gate (dc.DrugGate), the slot becomes a mix of [CLS] and the
        # drug instead. gate=None keeps the original behaviour exactly, so
        # every result produced before gates existed still reproduces.
        if gate is None:
            ccre[:, 0, :] = drug_vec.to(ccre.dtype)
        else:
            if drug_vec.dim() == 1:
                drug_vec = drug_vec.unsqueeze(0).expand(ccre.shape[0], -1)
            ccre[:, 0, :] = gate(ccre[:, 0, :].clone(), drug_vec)

    rank_idx = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand_as(ids)
    h = model.EpiAgent_transformer(ccre + model.rank_embedding(rank_idx),
                                   key_padding_mask=(ids != 0))[:, 0, :]

    # Only the peaks we care about. The full decoder is 512 -> 1,355,445, and
    # materialising that per cell would be 2.7 GB a cell. Taking the rows we
    # want out of its weight matrix gives the same numbers for a fraction.
    return (h.float() @ decoder_w.T + decoder_b).cpu().numpy()


# ----------------------------------------------------------------- scoring


def pearson(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", help="the split CSV; test compounds are used")
    ap.add_argument("--peaks", type=int, default=50000,
                    help="how many of the most common cCREs to score over")
    ap.add_argument("--top-diff", type=int, default=1000,
                    help="peaks per condition, the most changed ones, as EpiAgent does")
    ap.add_argument("--cells", type=int, default=32,
                    help="control cells per donor, reused for every condition")
    ap.add_argument("--min-treated", type=int, default=20,
                    help="skip conditions with fewer real treated cells than this")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="2 conditions and 8 cells, to check it runs at all")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "predict_treated.csv"))
    args = ap.parse_args()
    if args.smoke:
        args.cells, args.peaks = 8, 5000

    rng = np.random.RandomState(args.seed)
    tokens = Tokens()

    cells = pd.read_csv(os.path.join(TRAINING, "cells.csv.gz"))
    cells["compound"] = cells["compound"].astype(str).str.strip()
    log(f"{len(cells):,} cells, {cells.compound.nunique()} compound labels")

    # ---- which compounds are held out
    if args.split:
        sp = pd.read_csv(args.split)
        ccol = next(c for c in sp.columns if str(c).lower() in ("drug", "compound"))
        scol = next(c for c in sp.columns if str(c).lower() in ("subset", "split"))
        test_compounds = set(sp[sp[scol].astype(str).str.lower() == "test"][ccol]
                             .astype(str).str.strip())
    else:
        test_compounds = set(cells.compound.unique()) - {CONTROL, EXCLUDE}
    drug_table = dc.load_drug_table()
    test_compounds &= set(drug_table.index)
    log(f"{len(test_compounds)} held-out compounds with a structure embedding")

    # ---- the conditions to score
    treated = cells[cells.compound.isin(test_compounds)]
    conditions = [
        (c, d, donor, grp)
        for (c, d, donor), grp in treated.groupby(["compound", "dose", "donor"])
        if len(grp) >= args.min_treated
    ]
    if args.smoke:
        conditions = conditions[:2]
    log(f"{len(conditions)} conditions with at least {args.min_treated} treated cells")
    if not conditions:
        raise SystemExit("nothing to score; lower --min-treated")

    # ---- the peak subset: the most commonly accessible cCREs
    log(f"choosing the {args.peaks:,} most common cCREs")
    counts = {}
    for _, r in cells.sample(n=min(3000, len(cells)), random_state=0).iterrows():
        for t in tokens(r["library_no"], r["row_in_library"]):
            counts[int(t)] = counts.get(int(t), 0) + 1
    peak_ids = [t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])][:args.peaks]
    peak_ids = np.array(sorted(peak_ids), dtype=np.int64)
    peak_pos = {int(t): i for i, t in enumerate(peak_ids)}
    log(f"{len(peak_ids):,} peaks kept")

    # ---- control cells, one set per donor, reused everywhere
    ctrl_rows, ctrl_observed = {}, {}
    for donor, grp in cells[cells.compound == CONTROL].groupby("donor"):
        take = grp.sample(n=min(args.cells, len(grp)), random_state=args.seed)
        ctrl_rows[donor] = take
        ctrl_observed[donor] = pseudobulk(take, tokens, peak_pos)
    log(f"control cells per donor: "
        + ", ".join(f"{d} {len(v)}" for d, v in ctrl_rows.items()))

    # ---- model
    log("loading EpiAgent (frozen)")
    model = build_model()
    decoder_w = model.signal_decoder.weight[peak_ids - SPECIALS].float()
    decoder_b = model.signal_decoder.bias[peak_ids - SPECIALS].float()
    conditioner = dc.DrugConditioner(seed=args.seed).cuda().eval()
    log(f"weights on GPU: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    # ---- the sentences for the control cells, built once
    sentences = {}
    for donor, rows in ctrl_rows.items():
        sentences[donor] = [
            make_sentence(tokens(r["library_no"], r["row_in_library"]), rng)
            for _, r in rows.iterrows()
        ]

    def run(donor, drug_vec):
        """Decode every control cell of this donor, then average them."""
        seqs = sentences[donor]
        acc = np.zeros(len(peak_ids), dtype=np.float64)
        for s in range(0, len(seqs), args.batch):
            chunk = seqs[s:s + args.batch]
            width = max(len(x) for x in chunk)
            ids = np.full((len(chunk), width), PAD_TOKEN, dtype=np.int64)
            for j, x in enumerate(chunk):
                ids[j, :len(x)] = x
            acc += predict(model, ids, decoder_w, decoder_b, drug_vec).sum(axis=0)
        return acc / len(seqs)

    # ---- the no-drug baseline: same cells, [CLS] untouched. Donor-level, so
    #      it is computed once rather than once per condition.
    log("baseline pass: control cells with no drug")
    no_drug = {d: run(d, None) for d in ctrl_rows}

    # ---- score each held-out condition
    rows_out = []
    t0 = time.time()
    for i, (compound, dose, donor, grp) in enumerate(conditions, 1):
        if donor not in ctrl_rows:
            continue
        observed = pseudobulk(grp, tokens, peak_pos)
        control = ctrl_observed[donor]

        # EpiAgent scores over the peaks that actually moved, so that the
        # score is not dominated by the bulk of peaks the drug never touched.
        moved = np.argsort(-np.abs(observed - control))[:args.top_diff]

        x = dc.lookup_drugs(drug_table, [compound], [dose])
        with torch.no_grad():
            vec = conditioner(x.cuda())[0]
        predicted = run(donor, vec)

        rows_out.append({
            "compound": compound, "dose": dose, "donor": donor,
            "n_treated": len(grp),
            "no_change": pearson(control[moved], observed[moved]),
            "no_drug": pearson(no_drug[donor][moved], observed[moved]),
            "with_drug": pearson(predicted[moved], observed[moved]),
        })
        if i % 10 == 0 or i == len(conditions):
            rate = i / (time.time() - t0)
            log(f"  {i}/{len(conditions)} conditions "
                f"({rate*60:.1f}/min, eta {(len(conditions)-i)/rate/60:.1f} min)")

    df = pd.DataFrame(rows_out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n" + "=" * 62)
    print(f"  {len(df)} held-out conditions, frozen model, nothing trained")
    print("=" * 62)
    for name in ("no_change", "no_drug", "with_drug"):
        print(f"  {name:<12} r = {df[name].mean():+.4f} +/- {df[name].std():.4f}")
    print()
    print(f"  drug adds over no drug : {df.with_drug.mean() - df.no_drug.mean():+.4f}")
    print(f"  model adds over nothing: {df.with_drug.mean() - df.no_change.mean():+.4f}")
    print()
    print("  The conditioner is untrained, so this is the floor: what the")
    print("  pretrained model gives before any fitting. Training has to beat it.")
    print("=" * 62)
    print(f"\nper-condition scores written to {args.out}")


if __name__ == "__main__":
    main()
