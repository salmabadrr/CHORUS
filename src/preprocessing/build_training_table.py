"""Build the compact training files from the tokenized libraries.

Each tokenized .h5ad also holds the full count matrix, which the model does not need. From each library
we keep only what training needs:
  - the ranked cCRE token list of every cell (stored as plain integers, not text)
  - the authors' labels of that cell (compound, dose, donor, target class, plate, ...)

Output folder:
  cells.csv.gz        one row per cell: labels + library + position of its tokens
  tokens/XX_tokens.npy   all token lists of library XX, one after another (int32)
  tokens/XX_offsets.npy  cell i of library XX owns tokens[offsets[i]:offsets[i+1]]
  compounds.csv       one row per compound: target class, number of cells, doses

Row order of cells.csv.gz inside a library = order of the offsets, so cell i <-> offsets[i].

Example:
  python build_training_table.py --processed dogmaplex/processed --labels dogmaplex/labels/dogmaplex_cell_labels.csv.gz \
      --out dogmaplex/training
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd


def read_library(h5ad_path):
    """Cell names and token lists of one tokenized file (only these two columns are read)."""
    with h5py.File(h5ad_path, "r") as f:
        names = [x.decode() for x in f["obs/_index"][:]]
        sentences = f["obs/cell_sentences"][:]               # text like "[12,7,99,...]"
    return names, sentences


def parse_sentence(text):
    """'[12,7,99]' -> array([12, 7, 99])."""
    return np.fromstring(text.decode().strip("[]"), sep=",", dtype=np.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed", required=True, help="folder with XX_tokenized.h5ad files")
    p.add_argument("--labels", required=True, help="dogmaplex_cell_labels.csv.gz")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--libraries", type=int, nargs="+", default=list(range(1, 29)))
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, "tokens"), exist_ok=True)
    labels = pd.read_csv(args.labels)
    labels["library_no"] = labels["library"].str.replace("DP_", "").astype(int)
    labels["barcode"] = labels["obs_name"].str.split("#").str[1].str.rsplit("-", n=1).str[0]

    tables = []
    for n in args.libraries:
        names, sentences = read_library(os.path.join(args.processed, f"{n:02d}_tokenized.h5ad"))
        lab = labels[labels["library_no"] == n].set_index("barcode")
        assert lab.index.is_unique, f"library {n}: repeated barcodes in the label file"

        # keep only the cells the authors kept (older files also hold other called cells)
        barcodes = [x.split("-")[0] for x in names]
        keep = [i for i, b in enumerate(barcodes) if b in lab.index]
        assert len(keep) == len(lab), f"library {n}: {len(keep)} cells found, {len(lab)} labelled"

        arrays = [parse_sentence(sentences[i]) for i in keep]
        offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
        np.save(os.path.join(args.out, "tokens", f"{n:02d}_tokens.npy"), np.concatenate(arrays))
        np.save(os.path.join(args.out, "tokens", f"{n:02d}_offsets.npy"), offsets)

        table = lab.loc[[barcodes[i] for i in keep]].reset_index()
        table["n_tokens"] = [len(a) for a in arrays]
        table["row_in_library"] = np.arange(len(keep))
        tables.append(table)
        print(f"library {n:02d}: {len(keep)} cells, {offsets[-1]} tokens", flush=True)

    cells = pd.concat(tables, ignore_index=True)
    cells = cells.rename(columns={"treatment": "treatment_dose", "ct_label": "compound",
                                  "dosage": "dose", "target": "target_class", "Donor": "donor",
                                  "Celltag": "celltag"})
    cells = cells[["obs_name", "library_no", "row_in_library", "barcode", "donor", "compound", "dose",
                   "treatment_dose", "target_class", "plate", "celltag", "n_tokens"]]
    cells.to_csv(os.path.join(args.out, "cells.csv.gz"), index=False)

    compounds = (cells.groupby("compound")
                 .agg(target_class=("target_class", "first"), n_cells=("obs_name", "size"),
                      doses=("dose", lambda d: ",".join(sorted(d.unique()))))
                 .sort_values("n_cells", ascending=False))
    compounds.to_csv(os.path.join(args.out, "compounds.csv"))
    print(f"total {len(cells)} cells, {len(compounds)} compounds (including controls)")


if __name__ == "__main__":
    main()
