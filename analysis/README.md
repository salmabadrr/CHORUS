# Analysis scripts: not in the repo

These three produced numbers quoted in `REPORT.md` and `decisions.md`. They lived
only in the session scratchpad, which is cleared on reboot, so they are included
here. Run with the UMAP venv, which has scipy and sklearn:

    ~/Salma/.venv-umap/bin/python -I analysis/phaseB.py

- `phaseB.py`        Phase B side-by-side: spearman(umap_N, n_tokens) and the six
                     silhouettes for both runs, using zeroshot_umap.py's exact
                     silhouette parameters. Also asserts both runs drew the same
                     cells in the same order.
- `nostim_check.py`  Is `No stim` confounded with depth, library, donor or plate?
                     Reads cells.csv.gz (all 297,448) plus the 5,996-cell run.
- `depth_matched.py` The decisive test: 1:1 depth matching, then silhouette
                     matched vs random-matched. Paths are hardcoded to
                     results/zeroshot_random.
- `inspect_drug_embeddings.py`
                     The Uni-Mol drug embedding: join coverage against
                     cells.csv.gz, whether the space encodes target_class
                     (silhouette + kNN), PCA concentration, and the dose
                     conversion table. Numbers are in
                     docs/thesis-data-inventory.md.
                     NOTE: run with the CONDA python, not the UMAP venv --
                     the venv has no pyarrow/fastparquet, so read_parquet fails:
                         python -I analysis/inspect_drug_embeddings.py
