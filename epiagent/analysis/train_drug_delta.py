"""Does knowing WHICH drug was applied help predict what a cell becomes?

One experiment, one number, with two baselines to make the number honest.

THE SETUP
---------
We never see the same cell before and after a drug, so there is nothing to
predict cell by cell. We work per CONDITION instead: a condition is one
(compound, dose, donor). For each condition we take

    delta = mean(treated embeddings) - mean(control embeddings)

the average direction the drug moved cells in the 512-d embedding space.
Controls are the Vehicle cells of the SAME donor, so donor differences
cancel out of the subtraction.

The model is the drug conditioner: 513 numbers in (512 Uni-Mol + 1 dose),
512 out. It is asked to produce that delta from the drug alone.

WHY TWO BASELINES
-----------------
A number on its own proves nothing. Two things must be beaten:

  no change     predict a delta of zero. If the drug does nothing
                measurable, this is unbeatable and we learn that.
  mean effect   predict the SAME average delta for every drug, computed
                from the training compounds. This is the one that matters:
                it beats the model unless the model is really using the
                identity of the compound rather than just learning that
                "drugs move cells in roughly this direction".

Compounds are held out, so no test compound is ever seen in training.

    ~/anaconda3/bin/python analysis/train_drug_delta.py \
        --run results/zeroshot_random_50k \
        --split /path/to/exp2_dogma_compounds_compounds.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import drug_conditioning as dc

CONTROL = "Vehicle"
EXCLUDE = "No stim"


def load_run(run_dir):
    emb = np.load(os.path.join(run_dir, "embeddings.npy"))
    meta = pd.read_csv(os.path.join(run_dir, "metadata.csv"))
    meta["compound"] = meta["compound"].astype(str).str.strip()
    if len(meta) != len(emb):
        raise ValueError(f"{len(emb)} embeddings but {len(meta)} metadata rows")
    return emb, meta


def build_deltas(emb, meta):
    """One row per (compound, dose, donor): the mean shift from its controls."""
    control_mean = {}
    for donor, grp in meta[meta.compound == CONTROL].groupby("donor"):
        control_mean[donor] = emb[grp.index.to_numpy()].mean(axis=0)
    if not control_mean:
        raise ValueError("no Vehicle cells in this run")

    rows = []
    treated = meta[(meta.compound != CONTROL) & (meta.compound != EXCLUDE)]
    for (compound, dose, donor), grp in treated.groupby(
            ["compound", "dose", "donor"]):
        if donor not in control_mean:
            continue
        idx = grp.index.to_numpy()
        rows.append({
            "compound": compound,
            "dose": dose,
            "donor": donor,
            "n_cells": len(idx),
            "delta": emb[idx].mean(axis=0) - control_mean[donor],
        })
    return pd.DataFrame(rows)


def read_split(path):
    df = pd.read_csv(path)
    ccol = next(c for c in df.columns
                if str(c).strip().lower() in ("drug", "compound"))
    scol = next(c for c in df.columns
                if str(c).strip().lower() in ("subset", "split"))
    df[ccol] = df[ccol].astype(str).str.strip()
    df[scol] = df[scol].astype(str).str.strip().str.lower()
    return dict(zip(df[ccol], df[scol]))


class PCA:
    """Plain PCA, fitted on the TRAINING rows only.

    Fitting on train alone matters. If the test compounds helped choose the
    axes, they would not really be held out any more.
    """

    def __init__(self, x, k):
        self.mean = x.mean(axis=0, keepdims=True)
        # SVD of the centred data. The rows of Vt are the principal axes,
        # ordered by how much of the spread each one explains.
        _, sv, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.axes = vt[:k]
        var = sv ** 2
        self.kept = float(var[:k].sum() / var.sum())

    def to_small(self, x):
        return (x - self.mean) @ self.axes.T

    def to_full(self, z):
        return z @ self.axes + self.mean


def row_correlation(pred, true):
    """Pearson r per condition, then the mean. One number per held-out row."""
    out = []
    for p, t in zip(pred, true):
        if p.std() < 1e-12 or t.std() < 1e-12:
            out.append(0.0)
        else:
            out.append(float(np.corrcoef(p, t)[0, 1]))
    return np.array(out)


def report(name, pred, true):
    r = row_correlation(pred, true)
    mse = float(((pred - true) ** 2).mean())
    print(f"  {name:<14} r = {r.mean():+.4f} +/- {r.std():.4f}    MSE {mse:.4f}")
    return r.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a results/zeroshot_* directory")
    ap.add_argument("--split", required=True, help="the split CSV")
    ap.add_argument("--epochs", type=int, default=400,
                    help="the MOST epochs to run; early stopping usually ends sooner")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="pulls the weights toward zero; another brake on overfitting")
    ap.add_argument("--patience", type=int, default=25,
                    help="stop after this many epochs with no improvement on val")
    ap.add_argument("--compact", type=int, default=0, metavar="K",
                    help="squeeze both sides to K dimensions with PCA before "
                         "fitting, which cuts the parameter count enormously")
    ap.add_argument("--seeds", type=int, default=5,
                    help="reruns with different inits, as in test 6")
    args = ap.parse_args()

    emb, meta = load_run(args.run)
    print(f"{len(emb)} cells, {emb.shape[1]} dims, "
          f"{meta.compound.nunique()} compound labels")

    deltas = build_deltas(emb, meta)
    print(f"{len(deltas)} conditions (compound x dose x donor), "
          f"{deltas.n_cells.min()}-{deltas.n_cells.max()} cells each")

    split = read_split(args.split)
    deltas["subset"] = deltas.compound.map(split)
    unknown = deltas[deltas.subset.isna()].compound.unique()
    if len(unknown):
        print(f"  {len(unknown)} compounds not in the split file, dropped")
    deltas = deltas.dropna(subset=["subset"])

    table = dc.load_drug_table()
    deltas = deltas[deltas.compound.isin(table.index)]
    for s in ("train", "val", "test"):
        n = (deltas.subset == s).sum()
        print(f"  {s:<6} {n:>4} conditions")

    def tensors(subset):
        d = deltas[deltas.subset == subset]
        x = dc.lookup_drugs(table, d.compound.tolist(), d.dose.tolist())
        y = torch.from_numpy(np.stack(d.delta.to_numpy()).astype(np.float32))
        return x, y

    xtr, ytr = tensors("train")
    xval, yval = tensors("val")
    xte, yte = tensors("test")
    if len(yval) == 0:
        raise SystemExit("no val conditions; early stopping needs them")
    if len(yte) == 0:
        raise SystemExit("no test conditions; check the split file")

    print(f"\nheld-out test conditions: {len(yte)}")
    print("\nBASELINES")
    zero = np.zeros_like(yte.numpy())
    report("no change", zero, yte.numpy())
    mean_effect = np.repeat(ytr.numpy().mean(axis=0, keepdims=True),
                            len(yte), axis=0)
    base = report("mean effect", mean_effect, yte.numpy())

    # --------------------------------------------------------------
    # Optional: squeeze both sides down with PCA.
    #
    # 264,704 parameters fitted to 1,749 examples is about 150 parameters
    # per example, which is far too much freedom. But the information was
    # never 512-dimensional: there are only 231 distinct training compounds,
    # and drugs move chromatin along a handful of shared axes. Keeping K
    # components on each side throws away very little and takes the model
    # from 264,704 parameters to under a thousand.
    # --------------------------------------------------------------
    pca_y = None
    if args.compact:
        k = args.compact
        pca_x = PCA(xtr[:, :dc.EMBED_DIM].numpy(), k)
        pca_y = PCA(ytr.numpy(), k)

        def squeeze_x(x):
            small = pca_x.to_small(x[:, :dc.EMBED_DIM].numpy())
            dose = x[:, dc.EMBED_DIM:].numpy()
            return torch.from_numpy(
                np.hstack([small, dose]).astype(np.float32))

        yte_full = yte.numpy()
        xtr, xval, xte = squeeze_x(xtr), squeeze_x(xval), squeeze_x(xte)
        ytr = torch.from_numpy(pca_y.to_small(ytr.numpy()).astype(np.float32))
        yval = torch.from_numpy(pca_y.to_small(yval.numpy()).astype(np.float32))

        n_par = (k + 1) * k + k
        print(f"\nCOMPACT  {k} components each side, {n_par:,} parameters "
              f"(was {sum(p.numel() for p in dc.DrugConditioner().parameters()):,})")
        print(f"  the drug axes keep {pca_x.kept:>5.1%} of the compound spread")
        print(f"  the effect axes keep {pca_y.kept:>5.1%} of the response spread")
        # Nothing predicted through these axes can beat this: it is what you
        # get by squeezing the TRUE answers through them and back.
        report("ceiling", pca_y.to_full(pca_y.to_small(yte_full)), yte_full)

    print(f"\nMODEL  ({args.seeds} seeds, early stopping on {len(yval)} val conditions)")
    scores, stops = [], []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        if args.compact:
            model = torch.nn.Linear(args.compact + 1, args.compact)
        else:
            model = dc.DrugConditioner(seed=seed)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay)

        # Keep the weights from the epoch that was best on VAL, not the last
        # epoch. The test set is never consulted while choosing.
        best_val, best_epoch = float("inf"), 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

        for epoch in range(1, args.epochs + 1):
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(xtr), ytr).backward()
            opt.step()

            with torch.no_grad():
                val = float(torch.nn.functional.mse_loss(model(xval), yval))
            if val < best_val - 1e-7:
                best_val, best_epoch = val, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= args.patience:
                break

        model.load_state_dict(best_state)
        stops.append(best_epoch)
        with torch.no_grad():
            pred = model(xte).numpy()
        truth = yte.numpy()
        if pca_y is not None:
            pred, truth = pca_y.to_full(pred), yte_full
        scores.append(report(f"seed {seed} (ep {best_epoch:>3})", pred, truth))

    scores = np.array(scores)
    print(f"\n  best epoch was {int(np.mean(stops))} on average "
          f"(range {min(stops)}-{max(stops)}, ceiling {args.epochs})")
    print("\n" + "=" * 62)
    print(f"  model        r = {scores.mean():+.4f} +/- {scores.std():.4f}")
    print(f"  mean effect  r = {base:+.4f}")
    gap = scores.mean() - base
    print(f"  difference   {gap:+.4f}")
    print()
    if gap > 0.02:
        print("  The compound identity helps: the model beats a single average")
        print("  effect applied to every drug.")
    else:
        print("  The compound identity does NOT help yet. The model is no better")
        print("  than predicting the same average effect for every drug.")
    print("=" * 62)


if __name__ == "__main__":
    main()
