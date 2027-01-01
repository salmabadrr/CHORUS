# Sample output

Full result files live in `results/` on the workstation and are not committed,
because they are regenerable from `analysis/` and some are large. This folder
records the **schema** each script writes and the **aggregate figures** those
files produced, so the numbers quoted in the write-up have a stated source.

No per-row data is reproduced here. To regenerate a file, run the script named
against it.

---

## `results/predict_treated.csv`

Written by `analysis/predict_treated_atac.py`. One row per held-out condition,
a condition being a (compound, dose, donor) triple.

```csv
compound,dose,donor,n_treated,no_change,no_drug,with_drug
```

| column | meaning |
|---|---|
| `compound` | compound name |
| `dose` | dose string, one of `10nM`, `100nM`, `1uM`, `10uM` |
| `donor` | donor identifier |
| `n_treated` | number of treated cells in this condition |
| `no_change` | Pearson r of the unchanged control profile against observed |
| `no_drug` | Pearson r of the model's prediction with no drug information |
| `with_drug` | Pearson r with the drug vector substituted into `[CLS]` |

Correlations are computed over the 1,000 peaks that moved most between control
and treated, out of 50,000 scored.

**Aggregate over 208 conditions, nothing trained:**

| setting | mean Pearson r | sd |
|---|---|---|
| `no_change` | +0.5504 | 0.1266 |
| `no_drug` | +0.7373 | 0.0237 |
| `with_drug` | +0.7213 | 0.0272 |

Model over control baseline: **+0.1709**.
Untrained drug vector over no drug: **-0.0161**, worse in 92% of conditions
(192 of 208).

---

## `results/gate_sweep.csv`

Written by `analysis/gate_sweep.py`. One row per (mode, strength, condition),
sweeping how strongly the drug vector enters position 0.

```csv
mode,strength,compound,dose,donor,r
```

| column | meaning |
|---|---|
| `mode` | `tanh`, `linear`, `tanh_per_dim`, `sigmoid`, `additive` |
| `strength` | gate value, 0.00 to 1.00 |
| `r` | Pearson r for that condition at that gate setting |

**Aggregate over 12 held-out conditions**, reference `no_drug` = 0.7525:

| position 0 contains | r | vs no drug |
|---|---|---|
| `cls + drug` (additive, full strength) | 0.7537 | +0.0012 |
| `drug` alone (= sigmoid at 1.00) | 0.7243 | -0.0282 |

The three additive modes return identical values at every gate setting, which
is the built-in correctness check: at a fixed gate they compute the same slot
and differ only in how training would move them.

---

## `logs/embedding_norms.log`

Written by `analysis/measure_embedding_norms.py`, over all 1,355,449 rows of
the pretrained checkpoint.

```
cCRE_embedding    13.390  +/- 0.437    (min 11.392, max 17.030)
rank_embedding    12.992  +/- 0.419
Uni-Mol drugs     25.03   +/- 0.26     1.87x too long
```

This is the measurement behind the LayerNorm gain of `13.390 / sqrt(512) =
0.5918`. See `docs/design-decisions.md`, section 4.

---

## Regenerating

```bash
python analysis/measure_embedding_norms.py
python analysis/predict_treated_atac.py
python analysis/gate_sweep.py
```

Each writes its CSV to `results/` and its log to `logs/`.
