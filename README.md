# CHORUS: Fusing Chromatin and Transcriptome Foundation Models to Predict Single-Cell Drug Response

**CHORUS** stands for **CH**romatin-conditi**O**ned drug **R**espon**S**e.

Predicting single-cell drug response from a cell's chromatin accessibility and transcriptome, using paired RNA + ATAC data. The question is whether chromatin state, as context, improves prediction of the post-treatment cell.

## Architecture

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

A subset of a public paired RNA + ATAC drug-perturbation screen is used for development. It will be extended later.

## Repository

```
src/preprocessing/   download, cell selection and ATAC tokenization scripts (current)
src/                 models, training, evaluation (planned)
configs/             paths and parameters (planned)
docs/                notes and results (planned)
```

Raw data is kept outside the repository.
