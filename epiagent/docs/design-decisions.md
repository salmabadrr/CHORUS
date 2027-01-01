# Design decisions

Why the chromatin arm is built the way it is. Every number quoted here was
measured by a script in `analysis/`, and the script is named next to it.

## 1. Architecture

### Repository layout

![epiagent repository structure](figures/repo-structure.png)

### Data flow

```
compound (SMILES)  ──►  Uni-Mol  ──►  512-d structure vector  ──┐
                                                                ├──► DrugConditioner ──► 512-d
dose (10nM..10uM)  ──►  log10(uM + 1)  ──►  1 scalar  ──────────┘                          │
                                                                                           ▼
ATAC fragments ──► cCRE overlap ──► TF-IDF rank ──► cell sentence ──► [CLS] slot ◄──────────┘
                                                                          │
                                                                          ▼
                                                            EpiAgent encoder (frozen)
                                                                          │
                                                                          ▼
                                                        predicted accessibility profile
```

Three components, of which only the middle one is trainable:

| component | parameters | state |
|---|---|---|
| Uni-Mol | pretrained | frozen |
| `DrugConditioner` | 263,168 | trainable, **not yet trained** |
| EpiAgent | 1.45 B | frozen |

## 2. Why compose frozen models instead of training one

The human genome carries over 1.3 million candidate regulatory elements
(cCREs) and a single cell shows fewer than 1% of them as accessible. A model
trained from scratch would have to learn what those regions are and how they
co-occur before it could learn anything about drugs. EpiAgent has already done
that, over a large scATAC atlas. Keeping it frozen preserves that knowledge
and spends no compute relearning it.

The cost of composition is that the two models were trained independently and
agree on nothing numerically. Sections 4 and 5 are about reconciling them.

## 3. Why EpiAgent specifically

EpiAgent provides a place to put the drug. It encodes a cell as an *ordered*
sentence of cCREs with position 0 reserved as a `[CLS]` summary slot, and its
own perturbation and batch-correction modules already write a conditioning
vector into that slot. A pretrained pathway therefore exists that has learned
to read a vector from position 0, and it can be reused.

Models that encode a cell as an unordered bag of regions have no equivalent
slot, so a conditioning mechanism would have to be invented and trained with
no pretrained pathway to attach to.

## 4. Scale matching: why the LayerNorm gain is 0.5918

Measured by `analysis/measure_embedding_norms.py` over all 1,355,449 rows of
the checkpoint:

| vector | mean L2 norm | sd |
|---|---|---|
| EpiAgent `cCRE_embedding` | 13.390 | 0.437 |
| EpiAgent `rank_embedding` | 12.992 | 0.419 |
| Uni-Mol compound vector | 25.03 | 0.26 |

Uni-Mol vectors are 1.87x longer than what the encoder was pretrained to
receive. A default `nn.LayerNorm(512)` does **not** fix this: after
standardisation any 512-vector has length `sqrt(512) = 22.63`, which is still
too long. Setting the gain to

```
13.390 / sqrt(512) = 0.5918
```

lands the output at 13.390. Measured output: **13.3898 +/- 0.0000**.

LayerNorm is applied *after* the linear projection, not before, so the linear
layer cannot undo it.

## 5. Add or replace the `[CLS]` token

EpiAgent's paper says the perturbation embedding is *added* to the summary
slot. Its released code *overwrites* it: `EpiAgent_PT` assigns, while
`EpiAgent_BC` in the same file adds. Measured by `analysis/gate_sweep.py`
over 12 held-out conditions, against a no-drug reference of 0.7525:

| content of position 0 | Pearson r | vs no drug |
|---|---|---|
| `cls + drug` | 0.7537 | +0.0012 |
| `drug` alone | 0.7243 | -0.0282 |

**Adding is the correct choice here.** Overwriting works for the original
authors only because the entire model was trained with it in place, so the
encoder learned to read a perturbation from that position. With a frozen
encoder, overwriting destroys the summary and supplies nothing in return.

The +0.0012 is not evidence that the drug helps: the vector is untrained, so
it cannot carry information.

## 6. Dose encoding

`log10(dose_uM + 1)`, one scalar appended to the 512-d structure vector, which
is why the conditioner's input is 513-dimensional. The `+1` keeps the feature
finite and positive at every dose and makes a dose of zero representable, as
`log10(1) = 0`. This follows UniCure's convention, so the two arms encode dose
identically.

Vehicle controls return 0.0 regardless of their dose string, because that
string records solvent volume rather than a concentration of anything active.
Unknown dose strings raise rather than defaulting to 0.0, so a typo stops the
run instead of silently becoming a valid-looking low dose.

## 7. The 8,192 region window

EpiAgent reads at most 8,192 tokens and 52.3% of cells exceed this. Those
cells are **downsampled, not discarded**: 8,190 positions are drawn without
replacement and then re-sorted, because the rank embedding depends on where a
region sits in the sequence, so the TF-IDF order must survive the sampling.
Sampling is seeded (`RandomState(0)`) and therefore reproducible.

This is a real limitation. Regions beyond the sampled window are never seen,
and with a single forward pass there is no second draw in which a different
subset would be presented.

## 8. Evaluation at pseudobulk level

Measuring a cell destroys it, so no paired before-and-after exists for any
individual cell, and a single cell covers under 1% of the cCRE vocabulary. A
per-cell correlation would therefore measure dropout rather than biology.
Predictions are aggregated per condition and compared against the real treated
cells of that condition.

Caveat worth stating: the scoring peaks are those that changed most between
control and treated, which uses the answer. This depresses the
control-unchanged baseline. It does not affect the drug versus no-drug
comparison, since both are scored on identical peaks.

## 9. The flash_attn shim

EpiAgent imports `flash_attn` unguarded, and FlashAttention 2 requires Ampere
or newer. The workstation GPU is Turing (compute capability 7.5), so the
import fails and the package cannot be loaded at all.
`src/compat/flash_attn/` satisfies the import with PyTorch native attention.
It is a compatibility shim, not a reimplementation, and it changes no maths.

## 10. Dependencies

See `requirements.txt`. In short: PyTorch and Transformers for the model,
NumPy, pandas, SciPy and scikit-learn for analysis, PyArrow for the Uni-Mol
parquet, AnnData and h5py for single-cell containers. EpiAgent is installed
from source with `--no-deps`. `flash-attn` must **not** be installed.

## 11. What is not done

The `DrugConditioner` has not been trained. Every result in this repository
characterises the mechanism and its boundary conditions, and none of it
demonstrates drug-specific prediction. The measured floor an untrained vector
produces is **-0.0161**, which is what training has to beat.
