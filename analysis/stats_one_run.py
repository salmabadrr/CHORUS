"""Phase-B metrics for ONE run directory. Same definitions as analysis/phaseB.py."""
import sys, os, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

D, SEED, LIMIT = sys.argv[1], 0, 8190

def sil(emb, labels):
    labels = np.asarray(labels).astype(str)
    if len(np.unique(labels)) < 2: return float("nan")
    return silhouette_score(StandardScaler().fit_transform(emb), labels,
                            metric="cosine", sample_size=min(5000, len(emb)),
                            random_state=SEED)

emb = np.load(os.path.join(D, "embeddings.npy"))
m = pd.read_csv(os.path.join(D, "umap_coords.csv"))
m["compound"] = m["compound"].astype(str).str.strip()
over = m.n_tokens > LIMIT

print(f"=== {D} ===")
print(f"  cells {len(m):,}   over 8190: {int(over.sum()):,} ({100*over.mean():.1f}%)")
for ax in ("umap_1", "umap_2"):
    print(f"  spearman({ax}, n_tokens)        {spearmanr(m[ax], m.n_tokens).statistic:+.4f}")
print(f"  spearman(umap_1, n_tokens) over  "
      f"{spearmanr(m.loc[over,'umap_1'], m.loc[over,'n_tokens']).statistic:+.4f}")
for lab in ("donor", "library_no", "dose", "target_class"):
    print(f"  silhouette {lab:<14}        {sil(emb, m[lab]):+.4f}")
keep = (m.compound != "No stim").values
print(f"  silhouette Vehicle vs treated    "
      f"{sil(emb[keep], np.where(m.compound[keep]=='Vehicle','Vehicle','treated')):+.4f}")
print(f"  silhouette No stim vs rest       "
      f"{sil(emb, np.where(m.compound=='No stim','No stim','rest')):+.4f}")
