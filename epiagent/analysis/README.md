# Analysis scripts

Six scripts. Each one produced a number that appears in the write-up.

Most need the conda python, which has torch and pyarrow:

    ~/anaconda3/bin/python epiagent/analysis/<script>.py

`depth_matched.py` needs the UMAP venv instead, which has scipy and sklearn:

    ~/Salma/.venv-umap/bin/python -I epiagent/analysis/depth_matched.py

## Measurements the design rests on

- `measure_embedding_norms.py`
  The L2 norm of every row of EpiAgent's pretrained embedding tables, over the
  full 1,355,449 cCREs. This is the script behind `TARGET_NORM = 13.390` in
  `src/drug_conditioning.py`, and therefore behind the LayerNorm gain of
  `13.390 / sqrt(512) = 0.5918`.
  Result: cCRE 13.390 +/- 0.437, rank 12.992 +/- 0.419.

- `check_split_leakage.py`
  Checks a train/val/test split for leakage that comparing compound names
  would miss. Several names in this dataset are the same molecule, so their
  Uni-Mol vectors are byte-identical and the split would leak silently.

## Experiments

- `predict_treated_atac.py`
  The main experiment. Take control cells, put a drug in the [CLS] slot, run
  frozen EpiAgent, and compare the predicted chromatin against cells that
  really got that drug. Reports three numbers so the result is honest:
  `no_change`, `no_drug`, `with_drug`.
  Result over 208 held-out conditions: 0.5504, 0.7373, 0.7213. The pretrained
  model adds +0.1709; the untrained drug vector costs -0.0161.
  Writes `results/predict_treated.csv`.

- `gate_sweep.py`
  Opens the gate from 0 to 1 by hand, without training, to find out what
  happens on the way up. Imports `predict_treated_atac` rather than copying it.
  Result: replacing the [CLS] slot costs -0.0282, adding to it costs nothing.
  This is why CHORUS follows the EpiAgent paper, which adds, rather than their
  released code, which overwrites.
  Writes `results/gate_sweep.csv`.

- `train_drug_delta.py`
  Does knowing which drug was applied help predict what a cell becomes? Trains
  a small model outside EpiAgent, with two baselines.
  Result: 0.3020 +/- 0.0093 against a drug-blind baseline of 0.3139. It ties
  the baseline, so structure alone did not predict the average effect.

## Zero-shot follow-up

- `depth_matched.py`
  The decisive test for the one biological signal the frozen encoder sees.
  Unactivated (`No stim`) cells separate from the rest, but they also have
  fewer reads, so the separation could be a sequencing-depth artifact. This
  pairs each No stim cell 1:1 with a cell of similar depth and recomputes the
  silhouette.
  Result: +0.3825 depth-matched against +0.3858 random-matched, a difference
  smaller than the +/- 0.0067 spread across draws. Depth is not the
  explanation. Paths are hardcoded to `results/zeroshot_random`.
