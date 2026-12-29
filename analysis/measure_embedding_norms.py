"""Measure the L2 norm of every row of EpiAgent's pretrained embedding tables.

This is the script behind TARGET_NORM = 13.390 in src/drug_conditioning.py.
That figure previously existed only as a line in logs/embedding_norms.log with
no code behind it, so it could not be rechecked. This recomputes it over the
FULL table and prints enough detail to compare against any earlier run.

    ~/anaconda3/bin/python analysis/measure_embedding_norms.py

Does NOT build the model. It only reads the checkpoint file, so it needs no
GPU, no flash_attn shim, and no EpiAgent import. Runs on CPU in about a minute,
mostly spent loading the 5.4 GB file.
"""

import os

import torch

CHECKPOINT = os.path.expanduser("~/Salma/pretrained_EpiAgent.pth")

# The two tables whose rows are fed to the transformer as input embeddings.
TABLES = ["cCRE_embedding.weight", "rank_embedding.weight"]


def main():
    print(f"loading {CHECKPOINT}")
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]

    missing = [k for k in TABLES if k not in sd]
    if missing:
        raise KeyError(
            f"not in checkpoint: {missing}. Keys that look like embeddings: "
            f"{[k for k in sd if 'embedding' in k]}"
        )

    for key in TABLES:
        w = sd[key].float()
        norms = w.norm(dim=1)
        print()
        print(f"{key}  {tuple(w.shape)}")
        print(f"  rows        {norms.numel()}")
        print(f"  L2 mean     {norms.mean().item():.4f}")
        print(f"  L2 sd       {norms.std().item():.4f}")
        print(f"  min / max   {norms.min().item():.4f} / {norms.max().item():.4f}")
        print(f"  median      {norms.median().item():.4f}")
        # The first 20k rows are what analysis/test_drug_conditioning.py reads,
        # so printing them here lets the two scripts be compared directly.
        head = norms[:20000]
        print(f"  first 20k   {head.mean().item():.4f} +/- {head.std().item():.4f}")

    print()
    print("Expected from logs/embedding_norms.log:")
    print("  cCRE_embedding.weight  13.390 +/- 0.437  (min 11.392, max 17.030)")
    print("  rank_embedding.weight  12.992 +/- 0.419  (min 11.694, max 14.723)")
    print("If this run disagrees, the comment in src/drug_conditioning.py is wrong.")


if __name__ == "__main__":
    main()
