import os
import numpy as np, pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr, mannwhitneyu

R = os.path.expanduser("~/Salma/AIVC-Chromatin-as-Context/results/zeroshot_random")
emb = np.load(f"{R}/embeddings.npy")
m = pd.read_csv(f"{R}/umap_coords.csv")
m["compound"] = m.compound.astype(str).str.strip()
ns = (m.compound == "No stim").values
idx_ns, idx_other = np.where(ns)[0], np.where(~ns)[0]

def sil(rows, labels):
    e = StandardScaler().fit_transform(emb[rows])
    return silhouette_score(e, labels, metric="cosine", random_state=0)

lab = np.array(["No stim"]*len(idx_ns) + ["rest"]*len(idx_ns))

# baseline: No stim vs an equal number of RANDOM other cells, depth not controlled
rng = np.random.default_rng(0)
rand = [sil(np.concatenate([idx_ns, rng.choice(idx_other, len(idx_ns), replace=False)]), lab)
        for _ in range(5)]

# depth-matched: each No stim cell paired to the nearest unused other cell by n_tokens
tok = m.n_tokens.values
pool = sorted(idx_other, key=lambda i: tok[i]); used = set(); matched = []
for i in sorted(idx_ns, key=lambda i: tok[i]):
    best = min((j for j in pool if j not in used), key=lambda j: abs(tok[j] - tok[i]))
    used.add(best); matched.append(best)
matched = np.array(matched)

print(f"No stim cells: {len(idx_ns)}")
print(f"  median n_tokens  No stim {np.median(tok[idx_ns]):.0f}  "
      f"random-matched {np.median(tok[idx_other]):.0f}  depth-matched {np.median(tok[matched]):.0f}")
print(f"  depth difference after matching: "
      f"p={mannwhitneyu(tok[idx_ns], tok[matched]).pvalue:.3f} (want >0.05 = matched)")
print(f"\nsilhouette No stim vs rest")
print(f"  random-matched (depth NOT controlled): {np.mean(rand):+.4f}  (5 draws, sd {np.std(rand):.4f})")
print(f"  depth-matched                        : "
      f"{sil(np.concatenate([idx_ns, matched]), lab):+.4f}")
print(f"\nspearman(umap_1, n_tokens) within No stim only : "
      f"{spearmanr(m.umap_1[ns], m.n_tokens[ns]).statistic:+.4f}")
print(f"spearman(umap_1, n_tokens) within the rest    : "
      f"{spearmanr(m.umap_1[~ns], m.n_tokens[~ns]).statistic:+.4f}")
