import os
import numpy as np, pandas as pd, os
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REPO = os.path.expanduser("~/Salma/AIVC-Chromatin-as-Context")
SEED, LIMIT = 0, 8190

def sil(emb, labels):
    labels = np.asarray(labels).astype(str)
    if len(np.unique(labels)) < 2: return float("nan")
    return silhouette_score(StandardScaler().fit_transform(emb), labels,
                            metric="cosine", sample_size=min(5000, len(emb)),
                            random_state=SEED)

def run(name, d):
    emb = np.load(os.path.join(REPO, d, "embeddings.npy"))
    m = pd.read_csv(os.path.join(REPO, d, "umap_coords.csv"))
    m["compound"] = m["compound"].astype(str).str.strip()
    over = m.n_tokens > LIMIT
    r = {"name": name, "n": len(m), "over": int(over.sum())}
    for ax in ("umap_1", "umap_2"):
        r[f"sp_{ax}"] = spearmanr(m[ax], m.n_tokens).statistic
    r["sp_umap_1_over"] = spearmanr(m.loc[over, "umap_1"], m.loc[over, "n_tokens"]).statistic
    for lab in ("donor", "library_no", "dose", "target_class"):
        r[f"sil_{lab}"] = sil(emb, m[lab])
    # Vehicle vs treated, No stim excluded entirely
    keep = (m.compound != "No stim").values
    r["sil_veh_vs_treated"] = sil(emb[keep], np.where(m.compound[keep] == "Vehicle", "Vehicle", "treated"))
    # No stim vs everything else
    r["sil_nostim_vs_rest"] = sil(emb, np.where(m.compound == "No stim", "No stim", "rest"))
    return r

rows = [run("truncate (22 Dec)", "results/zeroshot"), run("random (25 Dec)", "results/zeroshot_random")]
a, b = rows
print(f"{'metric':<32}{'truncate':>12}{'random':>12}{'change':>12}")
print("-" * 68)
for k, lbl in [("sp_umap_1", "spearman(umap_1, n_tokens)"), ("sp_umap_2", "spearman(umap_2, n_tokens)"),
               ("sp_umap_1_over", "  same, over-limit cells only"),
               ("sil_donor", "silhouette donor"), ("sil_library_no", "silhouette library"),
               ("sil_dose", "silhouette dose"), ("sil_target_class", "silhouette target class"),
               ("sil_veh_vs_treated", "silhouette Vehicle vs treated"),
               ("sil_nostim_vs_rest", "silhouette No stim vs rest")]:
    print(f"{lbl:<32}{a[k]:>+12.4f}{b[k]:>+12.4f}{b[k]-a[k]:>+12.4f}")
print("-" * 68)
print(f"{'cells over 8190':<32}{a['over']:>12}{b['over']:>12}")
print(f"{'cells total':<32}{a['n']:>12}{b['n']:>12}")
same = (pd.read_csv(f"{REPO}/results/zeroshot/metadata.csv").obs_name.values ==
        pd.read_csv(f"{REPO}/results/zeroshot_random/metadata.csv").obs_name.values)
print(f"\nsame cells in both runs, same order: {same.all()} ({same.sum()}/{len(same)})")
