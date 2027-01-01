"""Turn one ATAC library (a 10x fragment file) into a cell x cCRE matrix for EpiAgent.

Steps, one short function each:
  1. get_cell_barcodes   cells called by cellranger-arc (read from the RNA matrix of the same library)
  2. split_fragments     one pass over the fragment file; keep fragments of those cells and
                         write them in small groups of cells (keeps memory low)
  3. build_group_matrix  bedtools finds which cCRE each fragment overlaps; EpiAgent's own function
                         turns that into a cell x cCRE matrix
  4. QC and save         count cCREs per cell, drop poor cells, then TF-IDF and tokenize (EpiAgent)

Run inside the WSL environment that has bedtools, for example:
  python fragments_to_ccre.py --fragments FRAG.tsv.gz --labels dogmaplex_cell_labels.csv.gz --ccre CCRE.bed \
      --epiagent-dir EPIAGENT_REPO --out OUT_DIR --library 01
"""
import argparse
import os
import shutil
import subprocess
import sys

import anndata as ad
import h5py
import numpy as np


def get_cell_barcodes(rna_h5):
    """Barcodes of cells that cellranger-arc kept (they passed both RNA and ATAC calling)."""
    with h5py.File(rna_h5, "r") as f:
        return [b.decode() for b in f["matrix/barcodes"][:]]


def get_labelled_barcodes(labels_csv, library):
    """Barcodes of the cells the DOGMA-plex authors kept for this library (no RNA file needed)."""
    import pandas as pd
    lab = pd.read_csv(labels_csv, usecols=["obs_name", "library"])
    lab = lab[lab["library"] == f"DP_{int(library)}"]
    bare = lab["obs_name"].str.split("#").str[1].str.rsplit("-", n=1).str[0]
    return [b + "-1" for b in bare]                # fragment files write barcodes as ACGT...-1


def split_fragments(fragments_gz, barcodes, group_size, tmp_dir):
    """One pass over the fragment file. Fragments of our cells go to tmp_dir/group<i>.bed."""
    os.makedirs(tmp_dir, exist_ok=True)
    map_file = os.path.join(tmp_dir, "barcode_to_group.tsv")
    with open(map_file, "w") as f:
        for i, bc in enumerate(barcodes):
            f.write(f"{bc}\t{i // group_size}\n")
    # zcat -> skip comment lines -> keep rows whose 4th column (barcode) is one of our cells
    cmd = (f"zcat '{fragments_gz}' | awk -v d='{tmp_dir}' 'BEGIN{{FS=OFS=\"\\t\"}} "
           f"NR==FNR{{g[$1]=$2; next}} !/^#/ && ($4 in g){{print > (d \"/group\" g[$4] \".bed\")}}' "
           f"'{map_file}' -")
    subprocess.run(["bash", "-c", cmd], check=True)
    n_groups = (len(barcodes) + group_size - 1) // group_size
    return [os.path.join(tmp_dir, f"group{i}.bed") for i in range(n_groups)]


def build_group_matrix(group_bed, ccre_bed):
    """Overlap fragments with cCREs (bedtools), then build the matrix with EpiAgent's function."""
    from epiagent.preprocessing import construct_cell_by_ccre_matrix
    intersect_file = group_bed.replace(".bed", ".intersect.tsv")
    cmd = f"bedtools intersect -a '{group_bed}' -b '{ccre_bed}' -wa -wb > '{intersect_file}'"
    subprocess.run(["bash", "-c", cmd], check=True)
    adata = construct_cell_by_ccre_matrix(intersect_file, ccre_bed)
    os.remove(intersect_file)
    os.remove(group_bed)
    return adata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fragments", required=True, help="10x fragments .tsv.gz")
    p.add_argument("--rna-h5", help="filtered_feature_bc_matrix.h5 of the same library (all called cells)")
    p.add_argument("--labels", help="dogmaplex_cell_labels.csv.gz: use the authors' cells instead of an RNA file")
    p.add_argument("--ccre", required=True, help="EpiAgent data/cCRE.bed (hg38)")
    p.add_argument("--epiagent-dir", required=True, help="folder of the cloned EpiAgent repo")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--library", required=True, help="library name, stored in adata.obs")
    p.add_argument("--group-size", type=int, default=300, help="cells per group (lower it if memory is tight)")
    p.add_argument("--max-cells", type=int, default=None, help="use only the first N cells (for a quick test)")
    # 100 is the filter used for EpiAgent's pretraining corpus (Chen et al., bioRxiv 10.1101/2024.12.19.629312)
    p.add_argument("--min-ccres", type=int, default=100, help="drop cells with fewer accessible cCREs")
    args = p.parse_args()

    sys.path.insert(0, args.epiagent_dir)          # use EpiAgent's code as it is
    from epiagent.preprocessing import global_TFIDF
    from epiagent.tokenization import tokenization

    os.makedirs(args.out, exist_ok=True)
    tmp_dir = os.path.join(args.out, f"tmp_{args.library}")

    if args.labels:
        barcodes = get_labelled_barcodes(args.labels, args.library)
    elif args.rna_h5:
        barcodes = get_cell_barcodes(args.rna_h5)
    else:
        sys.exit("give --labels (authors' cells) or --rna-h5 (all called cells)")
    if args.max_cells:
        barcodes = barcodes[: args.max_cells]
    print(f"library {args.library}: {len(barcodes)} called cells")

    groups = split_fragments(args.fragments, barcodes, args.group_size, tmp_dir)
    parts = []
    for i, g in enumerate(groups):
        if not os.path.exists(g):                  # a group with no fragments at all
            continue
        parts.append(build_group_matrix(g, args.ccre))
        print(f"  group {i + 1}/{len(groups)}: {parts[-1].n_obs} cells")
    adata = ad.concat(parts, axis=0, join="outer")
    adata.var_names = parts[0].var_names
    adata.obs["library"] = args.library
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # QC: how many cCREs is each cell accessible at?
    n_ccres = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    n_frag = np.asarray(adata.X.sum(axis=1)).ravel()
    adata.obs["n_ccres"], adata.obs["n_fragments"] = n_ccres, n_frag
    q = [1, 5, 25, 50, 75, 95, 99]
    print("cCREs per cell, percentiles", dict(zip(q, np.percentile(n_ccres, q).astype(int))))
    print(f"cells above EpiAgent's 8190-token limit: {(n_ccres > 8190).sum()}")
    adata.write(os.path.join(args.out, f"{args.library}_raw_counts.h5ad"))

    adata = adata[n_ccres >= args.min_ccres].copy()
    print(f"kept {adata.n_obs} cells with at least {args.min_ccres} cCREs")

    # EpiAgent's own steps: TF-IDF with its reference frequencies, then cell sentences
    doc_freq = np.load(os.path.join(args.epiagent_dir, "data", "cCRE_document_frequency.npy"))
    adata = global_TFIDF(adata, doc_freq)
    tokenization(adata)
    adata.write(os.path.join(args.out, f"{args.library}_tokenized.h5ad"))
    print("done")


if __name__ == "__main__":
    main()
