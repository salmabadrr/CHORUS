import os
import pandas as pd, numpy as np
c = pd.read_csv(os.path.expanduser("~/Salma/training/cells.csv.gz"))
c["compound"] = c.compound.astype(str).str.strip()
arm = np.where(c.compound == "No stim", "no_stim",
      np.where(c.compound == "Vehicle", "control(Vehicle)", "treated"))
c["arm"] = arm

print("=== n_tokens (sequencing depth proxy) by arm, all 297,448 cells ===")
print(c.groupby("arm").n_tokens.describe()[["count","mean","50%","25%","75%","min","max"]].round(0))

print("\n=== libraries each arm appears in ===")
for a, g in c.groupby("arm"):
    libs = sorted(g.library_no.unique())
    print(f"  {a:<18} {len(libs):>2} of 28 libraries: {libs}")

print("\n=== donor split within arm (%) ===")
print((c.groupby("arm").donor.value_counts(normalize=True).unstack() * 100).round(1))

print("\n=== plate split within arm (%) ===")
print((c.groupby("arm").plate.value_counts(normalize=True).unstack() * 100).round(1))

print("\n=== in the 5,996 zero-shot cells ===")
m = pd.read_csv(os.path.expanduser("~/Salma/AIVC-Chromatin-as-Context/results/zeroshot_random/umap_coords.csv"))
m["compound"] = m.compound.astype(str).str.strip()
m["arm"] = np.where(m.compound == "No stim", "no_stim",
           np.where(m.compound == "Vehicle", "control(Vehicle)", "treated"))
print(m.groupby("arm").agg(n=("n_tokens","size"), median_tokens=("n_tokens","median"),
                           mean_umap1=("umap_1","mean")).round(1))
