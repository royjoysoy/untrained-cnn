"""
1_8_additional_analysis_6_13_26.py
====================================
Three additional analyses:

A. Spatial Autocorrelation (Moran's I)
   - Measures spatial continuity of CNN features
   - Higher Moran's I → features preserve spatial structure better
   - Expected: 3D > 2D > 1D

B. t-SNE / UMAP visualization
   - 2D embedding of feature space
   - Color by diagnosis (CN/MCI/AD), age, sex
   - Shows how well features separate clinical groups

C. Feature Importance (Random Forest)
   - Which feature dimensions matter most?
   - Compare across dimensionalities

References:
  - Moran (1950) Notes on Continuous Stochastic Phenomena. Biometrika.
  - Van der Maaten & Hinton (2008) Visualizing Data using t-SNE. JMLR.
  - McInnes et al. (2018) UMAP. arXiv:1802.03426.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = "/home/ads_sry/royseo/untrained-cnn-project/results"
FIG_DIR = "/home/ads_sry/royseo/untrained-cnn-project/figures"
TAB_CSV = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
TRAIN_CSV = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/train_label.csv"
VAL_CSV   = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/val_label.csv"
TEST_CSV  = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"

os.makedirs(FIG_DIR, exist_ok=True)

# ─── Load labels ──────────────────────────────────────────────────────────────
tab = pd.read_csv(TAB_CSV)

def load_split(csv_path):
    df = pd.read_csv(csv_path)
    df = df.merge(tab[["Image Data ID","Age","Sex"]], on="Image Data ID", how="left")
    df["sex_bin"] = (df["Sex"] == "M").astype(int)
    return df

train_df = load_split(TRAIN_CSV)
val_df   = load_split(VAL_CSV)
test_df  = load_split(TEST_CSV)
tv_df    = pd.concat([train_df, val_df], ignore_index=True)

# ─── Load cached features ─────────────────────────────────────────────────────
FEATURE_FILES = {
    "1D Flatten":  ("features_train_1d_flatten.npy",  "features_test_1d_flatten.npy"),
    "1D Profile":  ("features_train_1d_profile.npy",  "features_test_1d_profile.npy"),
    "2D":          ("features_train_2d.npy",           "features_test_2d.npy"),
    "2.5D Multi":  ("features_train_2.5d_multi.npy",  "features_test_2.5d_multi.npy"),
    "2.5D Slab":   ("features_train_2.5d_slab.npy",   "features_test_2.5d_slab.npy"),
    "3D CNN":      ("features_train_robust.npy",       "features_test_robust.npy"),
    "3D ViT":      ("features_train_vit3d_fair.npy",  "features_test_vit3d_fair.npy"),
}

# Load train+val features (combine train only files)
VAL_FILES = {
    "1D Flatten":  "features_val_1d_flatten.npy",
    "1D Profile":  "features_val_1d_profile.npy",
    "2D":          "features_val_2d.npy",
    "2.5D Multi":  "features_val_2.5d_multi.npy",
    "2.5D Slab":   "features_val_2.5d_slab.npy",
    "3D CNN":      "features_val_robust.npy",
    "3D ViT":      "features_val_vit3d_fair.npy",
}

print("Loading features...")
features_tv   = {}  # train+val
features_test = {}  # test

for name, (train_f, test_f) in FEATURE_FILES.items():
    tp = os.path.join(OUT_DIR, train_f)
    vp = os.path.join(OUT_DIR, VAL_FILES[name])
    ep = os.path.join(OUT_DIR, test_f)

    if os.path.exists(tp) and os.path.exists(ep):
        X_tr = np.load(tp)
        X_te = np.load(ep)
        if os.path.exists(vp):
            X_va = np.load(vp)
            X_tv = np.vstack([X_tr, X_va])
        else:
            X_tv = X_tr

        # z-score (fit on train+val)
        mean = X_tv.mean(axis=0); std = X_tv.std(axis=0) + 1e-8
        features_tv[name]   = (X_tv - mean) / std
        features_test[name] = (X_te - mean) / std
        print(f"  ✅ {name}: train+val {X_tv.shape}, test {X_te.shape}")
    else:
        print(f"  ❌ Missing: {name}")

# ══════════════════════════════════════════════════════════════
# A. SPATIAL AUTOCORRELATION (Moran's I)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("A. Spatial Autocorrelation (Moran's I)")
print()
print("Concept: Do nearby features (across subjects) covary?")
print("Higher Moran's I → features vary smoothly across subjects")
print("→ architecture preserves spatial continuity better")
print()

def morans_i_features(X, k=10):
    """
    Compute Moran's I on feature matrix X (n_subjects x n_features).

    Instead of geographic neighbors, we use k-nearest neighbors
    in feature space itself (self-referential spatial structure).

    This measures: do subjects that are similar in feature space
    also have similar feature values? → spatial continuity of representation.

    Moran's I = (n / W) * (z^T W z) / (z^T z)
    where W is the spatial weight matrix (kNN).

    Reference: Moran (1950), adapted for feature spaces.
    """
    from sklearn.neighbors import NearestNeighbors

    n, p = X.shape

    # Build kNN weight matrix W
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='euclidean').fit(X)
    distances, indices = nbrs.kneighbors(X)

    # W[i,j] = 1 if j is among k nearest neighbors of i (exclude self)
    W = np.zeros((n, n))
    for i in range(n):
        for j in indices[i, 1:]:   # skip self (index 0)
            W[i, j] = 1.0

    # Symmetrize
    W = (W + W.T) / 2
    W_sum = W.sum()

    # Compute Moran's I for each feature dimension, then average
    morans = []
    # Use subset of features for speed (random sample of 500)
    feat_idx = np.random.choice(p, min(500, p), replace=False)

    for fi in feat_idx:
        z = X[:, fi] - X[:, fi].mean()
        numerator   = n * (z @ W @ z)
        denominator = W_sum * (z @ z)
        if denominator > 1e-10:
            morans.append(numerator / denominator)

    return float(np.mean(morans)), float(np.std(morans))

np.random.seed(42)
moran_results = {}

for name, X in features_test.items():
    print(f"  Computing Moran's I for {name}...")
    mi, mi_std = morans_i_features(X, k=10)
    moran_results[name] = (mi, mi_std)
    print(f"  {name:15s}: Moran's I = {mi:.4f} ± {mi_std:.4f}")

# Save
df_moran = pd.DataFrame(
    [(k, v[0], v[1]) for k, v in moran_results.items()],
    columns=["Variant", "Morans_I", "Morans_I_std"]
).set_index("Variant")
df_moran.to_csv(os.path.join(OUT_DIR, "spatial_autocorrelation.csv"))

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
names = list(moran_results.keys())
vals  = [moran_results[n][0] for n in names]
errs  = [moran_results[n][1] for n in names]
colors = ["#FB8C00","#FB8C00","#028090","#028090","#028090","#1E2761","#4FC3F7"]

bars = ax.bar(names, vals, yerr=errs, color=colors, capsize=4,
              edgecolor="white", linewidth=0.5)
ax.set_ylabel("Moran's I", fontsize=12)
ax.set_title("Spatial Autocorrelation of Feature Representations\n(Higher = more spatially structured)", 
             fontsize=13, fontweight="bold")
ax.tick_params(axis='x', rotation=30)
ax.set_ylim(0, max(vals) * 1.3)

# Add value labels
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

# Legend
legend_patches = [
    mpatches.Patch(color="#FB8C00", label="1D"),
    mpatches.Patch(color="#028090", label="2D / 2.5D"),
    mpatches.Patch(color="#1E2761", label="3D CNN"),
    mpatches.Patch(color="#4FC3F7", label="3D ViT"),
]
ax.legend(handles=legend_patches, loc="upper right")
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "spatial_autocorrelation.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Saved: spatial_autocorrelation.png")

# ══════════════════════════════════════════════════════════════
# B. t-SNE VISUALIZATION
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("B. t-SNE Visualization")

# Use test set, key variants only
TSNE_VARIANTS = ["1D Flatten", "2D", "3D CNN", "3D ViT"]

# Colors
DX_COLORS  = {0: "#028090", 1: "#FB8C00", 2: "#C62828"}
DX_LABELS  = {0: "CN", 1: "MCI", 2: "AD"}
SEX_COLORS = {0: "#E91E8C", 1: "#1E2761"}
SEX_LABELS = {0: "Female", 1: "Male"}

fig, axes = plt.subplots(3, len(TSNE_VARIANTS), figsize=(16, 12))
fig.suptitle("t-SNE Feature Space Visualization (Test Set)", 
             fontsize=14, fontweight="bold", y=1.01)

for col, name in enumerate(TSNE_VARIANTS):
    if name not in features_test:
        continue

    X = features_test[name]
    print(f"  Running t-SNE for {name}...")

    tsne = TSNE(n_components=2, random_state=42, perplexity=30,
                max_iter=1000, verbose=0)
    emb  = tsne.fit_transform(X)

    # Row 0: Diagnosis
    ax = axes[0, col]
    for dx, color in DX_COLORS.items():
        mask = test_df["DX2"] == dx
        ax.scatter(emb[mask, 0], emb[mask, 1], c=color, s=8, alpha=0.6,
                   label=DX_LABELS[dx])
    ax.set_title(f"{name}", fontsize=12, fontweight="bold")
    if col == 0:
        ax.set_ylabel("Diagnosis", fontsize=11)
        handles = [mpatches.Patch(color=DX_COLORS[k], label=DX_LABELS[k]) for k in DX_COLORS]
        ax.legend(handles=handles, loc="upper left", markerscale=2, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])

    # Row 1: Age (continuous colormap)
    ax = axes[1, col]
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=test_df["Age"],
                    cmap="RdYlBu_r", s=8, alpha=0.6, vmin=55, vmax=96)
    if col == len(TSNE_VARIANTS) - 1:
        plt.colorbar(sc, ax=ax, label="Age (years)", shrink=0.8)
    if col == 0:
        ax.set_ylabel("Age", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

    # Row 2: Sex
    ax = axes[2, col]
    for sex, color in SEX_COLORS.items():
        mask = test_df["sex_bin"] == sex
        ax.scatter(emb[mask, 0], emb[mask, 1], c=color, s=8, alpha=0.6,
                   label=SEX_LABELS[sex])
    if col == 0:
        ax.set_ylabel("Sex", fontsize=11)
        handles = [mpatches.Patch(color=SEX_COLORS[k], label=SEX_LABELS[k]) for k in SEX_COLORS]
        ax.legend(handles=handles, loc="upper left", markerscale=2, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "tsne_visualization.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: tsne_visualization.png")

# ══════════════════════════════════════════════════════════════
# C. FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("C. Feature Importance (Random Forest)")

RF_CLF = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features="sqrt", class_weight="balanced",
              random_state=42, n_jobs=-1)
RF_REG = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features=1.0, random_state=42, n_jobs=-1)

# Key variants to compare
IMP_VARIANTS = ["1D Flatten", "2D", "3D CNN", "3D ViT"]

fig, axes = plt.subplots(3, len(IMP_VARIANTS), figsize=(16, 10))
fig.suptitle("Feature Importance Distribution (Random Forest)\nTop features sorted by importance",
             fontsize=13, fontweight="bold")

importance_results = {}

for col, name in enumerate(IMP_VARIANTS):
    if name not in features_tv:
        continue

    X_tv_z = features_tv[name]
    X_te_z = features_test[name]
    p = X_tv_z.shape[1]

    print(f"\n  {name} (dim={p}):")

    # AD vs CN
    mask_tv = tv_df["DX2"].isin([0,2])
    mask_te = test_df["DX2"].isin([0,2])
    clf = RandomForestClassifier(**RF_CLF)
    clf.fit(X_tv_z[mask_tv], tv_df[mask_tv]["DX2"])
    imp_adcn = clf.feature_importances_
    preds = clf.predict(X_te_z[mask_te])
    proba = clf.predict_proba(X_te_z[mask_te])[:,1]
    auc = roc_auc_score(test_df[mask_te]["DX2"], proba)
    print(f"    AD/CN AUC: {auc:.4f}")

    # Age
    reg = RandomForestRegressor(**RF_REG)
    reg.fit(X_tv_z, tv_df["Age"])
    imp_age = reg.feature_importances_
    preds_age = reg.predict(X_te_z)
    mae = mean_absolute_error(test_df["Age"], preds_age)
    print(f"    Age MAE:   {mae:.4f}")

    # Sex
    clf_sex = RandomForestClassifier(**RF_CLF)
    clf_sex.fit(X_tv_z, tv_df["sex_bin"])
    imp_sex = clf_sex.feature_importances_
    preds_sex = clf_sex.predict(X_te_z)
    proba_sex = clf_sex.predict_proba(X_te_z)[:,1]
    auc_sex = roc_auc_score(test_df["sex_bin"], proba_sex)
    print(f"    Sex AUC:   {auc_sex:.4f}")

    importance_results[name] = {
        "AD/CN": imp_adcn, "Age": imp_age, "Sex": imp_sex
    }

    # Plot top-50 features sorted by importance
    tasks    = [("AD/CN", imp_adcn, "#C62828"),
                ("Age",   imp_age,  "#028090"),
                ("Sex",   imp_sex,  "#1E2761")]

    for row, (task, imp, color) in enumerate(tasks):
        ax = axes[row, col]
        top_n = min(50, len(imp))
        sorted_imp = np.sort(imp)[::-1][:top_n]
        ax.bar(range(top_n), sorted_imp, color=color, alpha=0.8, width=1.0)
        ax.set_title(f"{name}\n{task}", fontsize=10, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Importance", fontsize=9)
        ax.set_xlabel("Feature rank", fontsize=8)
        ax.tick_params(labelsize=7)

        # Gini concentration: how concentrated are the top features?
        conc = sorted_imp[:10].sum() / sorted_imp.sum() if sorted_imp.sum() > 0 else 0
        ax.text(0.95, 0.95, f"Top10: {conc:.1%}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=color, fontweight="bold")

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Saved: feature_importance.png")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print()
print("Moran's I Summary:")
for name, (mi, std) in moran_results.items():
    print(f"  {name:15s}: {mi:.4f} ± {std:.4f}")
print()
print(f"Figures saved to: {FIG_DIR}")
print("  - spatial_autocorrelation.png")
print("  - tsne_visualization.png")
print("  - feature_importance.png")
print("\nDone.")