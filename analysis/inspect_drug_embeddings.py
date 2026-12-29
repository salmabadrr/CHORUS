"""What is actually in the Uni-Mol drug embedding, and is it usable for conditioning?

    ~/Salma/.venv-umap/bin/python -I inspect_drug_embeddings.py

Reads the 289 x 512 Uni-Mol parquet and the cell table, and asks three things:
  1. Does every compound in the data have an embedding? (join check)
  2. Does the embedding space know the drug's MECHANISM, i.e. does it separate
     target_class? If yes, conditioning can exploit chemistry; if no, a
     structure embedding may not generalise across mechanism classes.
  3. How concentrated is it -- how many PCs carry the variance?
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.decomposition import PCA

EMB = os.path.expanduser("~/thesis-data/scripts/GSE309834_unimol_emb.parquet")
SMI = os.path.expanduser("~/thesis-data/scripts/GSE309834_SMILES_final_289.csv")
CELLS = os.path.expanduser("~/Salma/training/cells.csv.gz")

emb = pd.read_parquet(EMB)
emb.index = pd.Index(emb.index).astype(str).str.strip()
smi = pd.read_csv(SMI)
smi["compound"] = smi.compound.astype(str).str.strip()
cells = pd.read_csv(CELLS, usecols=["compound", "dose", "target_class"])
cells["compound"] = cells.compound.astype(str).str.strip()

print("=== 1. join ===")
cu = set(cells.compound) - {"Vehicle", "No stim"}
print(f"  real compounds in cells.csv.gz : {len(cu)}")
print(f"  of those, embedded             : {len(cu & set(emb.index))}")
print(f"  embedded but not in cells      : {sorted(set(emb.index) - set(cells.compound))}")
print(f"  finite: {np.isfinite(emb.values).all()}   "
      f"L2 norm {np.linalg.norm(emb.values, axis=1).mean():.2f} "
      f"+/- {np.linalg.norm(emb.values, axis=1).std():.2f}")

tc = smi.set_index("compound").target.reindex(emb.index)
keep = tc.notna().values
X, y = emb.values[keep], tc.values[keep]
# drop classes too small to cross-validate
vc = pd.Series(y).value_counts()
big = vc[vc >= 5].index
m = np.isin(y, big)
X, y = X[m], y[m]

print(f"\n=== 2. does structure encode mechanism? ({len(y)} compounds, "
      f"{len(set(y))} classes with n>=5) ===")
print(f"  silhouette of target_class in 512-d Uni-Mol space (cosine): "
      f"{silhouette_score(X, y, metric='cosine'):+.4f}")
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for k in (1, 5):
    acc = cross_val_score(KNeighborsClassifier(k, metric="cosine"), X, y, cv=cv).mean()
    print(f"  {k}-NN target_class accuracy (5-fold)        : {acc:.3f}")
print(f"  majority-class baseline                      : "
      f"{pd.Series(y).value_counts(normalize=True).iloc[0]:.3f}")

print("\n  per-class 5-NN recall:")
from sklearn.model_selection import cross_val_predict
pred = cross_val_predict(KNeighborsClassifier(5, metric="cosine"), X, y, cv=cv)
for cls in sorted(set(y)):
    sel = y == cls
    print(f"    {cls:<28} n={sel.sum():>3}  recall {np.mean(pred[sel] == cls):.2f}")

print("\n=== 3. how concentrated is the space? ===")
p = PCA().fit(emb.values)
cum = np.cumsum(p.explained_variance_ratio_)
for n in (1, 5, 10, 50, 100):
    print(f"  first {n:>3} PCs: {cum[n-1]*100:5.1f}% of variance")

print("\n=== 4. dose, as stored ===")
print("  ", dict(cells.dose.value_counts()))
print("  UniCure expects log10(dose_uM + 1) -> ",
      {d: round(float(np.log10(v + 1)), 4) for d, v in
       zip(["10nM", "100nM", "1uM", "10uM"], [0.01, 0.1, 1.0, 10.0])})
