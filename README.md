# CHORUS: Fusing Chromatin and Transcriptome Foundation Models to Predict Single-Cell Drug Response

**CHORUS** stands for **CH**romatin-conditi**O**ned drug **R**espon**S**e.

Predicting single-cell drug response from a cell's chromatin accessibility and transcriptome, using paired RNA + ATAC data. The question is whether chromatin state, as context, improves prediction of the post-treatment cell.

## Architecture

![CHORUS overview](docs/figures/chorus-overview.png)

*Paired RNA and ATAC from DOGMA-plex are encoded by frozen foundation models,
fused through a gate that starts at zero, and evaluated on drugs and doses
held out from training.*

```
Control ATAC ──► EpiAgent (frozen + LoRA) ──┐
                                            ├──► fusion ──► treated RNA   (UniCure decoder)
Control RNA  ──► UniCure encoder ───────────┤              └► treated ATAC (EpiAgent signal decoder)
Drug + dose  ──► Uni-Mol embedding ─────────┘
```

- **ATAC branch:** EpiAgent as a frozen pretrained backbone, adapted with LoRA (parameter-efficient fine-tuning). The drug embedding plus dose is projected into a perturbation token for EpiAgent.
- **RNA branch:** UniCure, which predicts the treated transcriptome from control RNA, drug and dose.
- **Fusion:** a zero-start gated addition and cross-attention, compared in both directions (ATAC into the RNA branch, RNA into the ATAC branch).
- **Outputs:** predicted treated RNA and predicted treated ATAC, each evaluated against the real treated cells.
- **Comparisons:** RNA only, ATAC only, simple baselines, and fusion with the gate at zero.

## Data

DOGMA-plex (GEO accession GSE309834), a public single-cell drug-perturbation
screen.

After preprocessing, the ATAC side gives **297,448 cells** across 28 libraries
and 2 donors, covering **287 compounds at 4 doses** (1,092 compound x dose
combinations). Treatment arms: 287,323 treated cells (96.6%), 5,570 Vehicle
controls (1.9%) and 4,555 unstimulated controls (1.5%).

## Installation

Tested on Ubuntu 22.04 with Python 3.10, an NVIDIA Quadro RTX 5000 (16 GB) and
CUDA 12.2.

```bash
git clone https://github.com/salmabadrr/CHORUS.git
cd CHORUS/epiagent

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

EpiAgent itself is installed from source and is not on PyPI:

```bash
git clone https://github.com/xy-chen16/EpiAgent.git
pip install -e EpiAgent --no-deps
```

`--no-deps` matters. EpiAgent's own requirements pull in `flash-attn`, which
needs an Ampere or newer GPU. On Turing hardware the import fails and the
package cannot be loaded at all. `src/compat/flash_attn/` is a shim that
satisfies the import using PyTorch native attention, so put it on the path
before importing EpiAgent:

```bash
export PYTHONPATH="$PWD/src/compat:$PWD/src:$PYTHONPATH"
```

The pretrained checkpoint (`pretrained_EpiAgent.pth`) is downloaded from the
EpiAgent repository and is not included here. Confirm the environment works
before anything else:

```bash
python scripts/check_encoder.py
```

## Usage

The pipeline runs in three stages. Paths are set at the top of each script.

**1. Obtain and preprocess the data.** Downloads the ATAC fragment files for
GSE309834 (around 95 GB) and converts them into EpiAgent cell sentences:

```bash
bash src/preprocessing/download_dogmaplex.sh
bash src/preprocessing/run_libraries.sh          # fragments to cCRE counts
python src/preprocessing/build_training_table.py # cells.csv.gz
```

**2. Produce embeddings.** Runs the frozen encoder over the tokenized cells:

```bash
python scripts/zeroshot_embed.py
```

**3. Run the experiments.** Each writes to `results/` and `logs/`:

```bash
python analysis/measure_embedding_norms.py   # embedding scale, Section 4.1
python analysis/check_split_leakage.py       # no cell in two splits
python analysis/predict_treated_atac.py      # main prediction, Section 4.2
python analysis/gate_sweep.py                # add vs replace, Section 4.3
python analysis/train_drug_delta.py          # structure to mean effect
python analysis/depth_matched.py             # depth is not the confounder
```

Conditioning a cell on a compound takes three lines:

```python
from drug_conditioning import DrugConditioner, dose_feature

conditioner = DrugConditioner()                     # Linear(513, 512) + LayerNorm
drug_vec = conditioner(unimol_vec, dose_feature("1uM", compound="Vorinostat"))
ccre_embeddings[:, 0, :] = drug_vec                 # the [CLS] slot
```

See `docs/design-decisions.md` for why the vector goes in that slot and why
the LayerNorm gain is 0.5918.

## Repository

```
epiagent/                    the chromatin arm: EpiAgent plus drug conditioning
  src/drug_conditioning.py   the conditioning module (imported by everything)
  src/compat/                flash_attn shim so EpiAgent imports without it
  src/preprocessing/         download, cell selection, ATAC tokenization
  scripts/                   pipeline steps that produce data
  analysis/                  the six experiments and measurements
  docs/                      notes and results
unicure/                     the transcriptomic arm (planned)
```

Raw data is kept outside the repository. 
