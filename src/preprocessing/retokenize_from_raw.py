"""Rebuild the tokenized file of one library from its raw counts file (no fragment files needed).

Steps:
  1. keep only the cells the DOGMA-plex authors kept, and add their labels (compound, dose, donor, ...)
  2. drop cells with fewer than --min-ccres accessible cCREs (100, as for EpiAgent's pretraining corpus)
  3. EpiAgent's TF-IDF and tokenization

Example:
  python retokenize_from_raw.py --raw 01_raw_counts.h5ad --labels dogmaplex_cell_labels.csv.gz \
      --library 1 --epiagent-dir EpiAgent --out 01_tokenized_min100.h5ad
"""
import argparse
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="*_raw_counts.h5ad from fragments_to_ccre.py")
    p.add_argument("--labels", required=True, help="dogmaplex_cell_labels.csv.gz")
    p.add_argument("--library", type=int, required=True, help="library number 1-28 (label table calls it DP_<n>)")
    p.add_argument("--epiagent-dir", required=True, help="folder of the cloned EpiAgent repo")
    p.add_argument("--out", required=True, help="output .h5ad")
    p.add_argument("--min-ccres", type=int, default=100)
    args = p.parse_args()

    sys.path.insert(0, args.epiagent_dir)          # use EpiAgent's code as it is
    from epiagent.preprocessing import global_TFIDF
    from epiagent.tokenization import tokenization

    # labels of this library, indexed by the bare barcode ("all#ACGT...-3" -> "ACGT...")
    labels = pd.read_csv(args.labels)
    labels = labels[labels["library"] == f"DP_{args.library}"].copy()
    labels.index = labels["obs_name"].str.split("#").str[1].str.rsplit("-", n=1).str[0]
    assert len(labels) > 0 and labels.index.is_unique, "no labels, or repeated barcodes"

    adata = ad.read_h5ad(args.raw)
    barcodes = adata.obs_names.str.split("-").str[0]
    keep = barcodes.isin(labels.index)
    print(f"cells in raw file: {adata.n_obs} | kept by authors: {keep.sum()} of {len(labels)} labelled")
    adata = adata[keep].copy()
    matched = labels.loc[barcodes[keep]]
    for col in ["Donor", "treatment", "ct_label", "dosage", "target", "plate", "Celltag"]:
        adata.obs[col] = matched[col].astype(str).values

    n_ccres = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    adata.obs["n_ccres"] = n_ccres
    adata = adata[n_ccres >= args.min_ccres].copy()
    print(f"kept {adata.n_obs} cells with at least {args.min_ccres} cCREs")

    doc_freq = np.load(os.path.join(args.epiagent_dir, "data", "cCRE_document_frequency.npy"))
    adata = global_TFIDF(adata, doc_freq)
    tokenization(adata)
    adata.write(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
