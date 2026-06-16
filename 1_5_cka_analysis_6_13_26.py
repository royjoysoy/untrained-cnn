"""
1_5_cka_analysis_6_10_26.py
=============================
Centered Kernel Alignment (CKA) analysis across all dimensionalities
and between Untrained vs Trained CNN representations.

CKA measures representational similarity between two feature matrices.
CKA = 1.0 → identical structure, CKA = 0.0 → completely different.

Comparisons:
  1. Full matrix: all Untrained variants vs each other
  2. Untrained vs Trained (same dimension)
  3. 3D Untrained vs all others

Uses linear CKA (faster, works well for large feature dims).

References:
  - Kornblith et al. (ICML 2019) Similarity of Neural Network Representations Revisited
    https://arxiv.org/abs/1905.00414
  - Reviewer 2 suggestion: "RSA/CKA (NBS) to compare deep representations"
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUT_DIR = "/home/ads_sry/royseo/untrained-cnn-project/results"
FIG_DIR = "/home/ads_sry/royseo/untrained-cnn-project/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Linear CKA ───────────────────────────────────────────────────────────────
def center(K):
    """Double-center a kernel matrix."""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H

def linear_CKA(X, Y):
    """
    Linear CKA between feature matrices X (n x p) and Y (n x q).
    CKA(X, Y) = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    
    Reference: Kornblith et al. (ICML 2019), Eq. 2
    """
    # Gram matrices
    K = X @ X.T
    L = Y @ Y.T
    
    # Center
    Kc = center(K)
    Lc = center(L)
    
    # HSIC
    hsic_kl = np.sum(Kc * Lc)
    hsic_kk = np.sqrt(np.sum(Kc * Kc))
    hsic_ll = np.sqrt(np.sum(Lc * Lc))
    
    if hsic_kk < 1e-10 or hsic_ll < 1e-10:
        return 0.0
    
    return float(hsic_kl / (hsic_kk * hsic_ll))

# ─── Load cached features (test split only) ───────────────────────────────────
print("=" * 60)
print("Loading cached features (test split)")

# Untrained features
untrained_keys = {
    "1D Flatten":  "features_test_1d_flatten.npy",
    "1D Profile":  "features_test_1d_profile.npy",
    "2D":          "features_test_2d.npy",
    "2.5D Multi":  "features_test_2.5d_multi.npy",
    "2.5D Slab":   "features_test_2.5d_slab.npy",
    "3D":          "features_test_robust.npy",
}

untrained = {}
for name, fname in untrained_keys.items():
    path = os.path.join(OUT_DIR, fname)
    if os.path.exists(path):
        X = np.load(path)
        # z-score normalize
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        untrained[name] = X
        print(f"  ✅ Untrained {name}: {X.shape}")
    else:
        print(f"  ❌ Missing: {path}")

print()

# ─── CKA Matrix 1: Untrained variants vs each other ──────────────────────────
print("=" * 60)
print("Computing CKA: Untrained variants vs each other")

keys = list(untrained.keys())
n = len(keys)
cka_matrix = np.zeros((n, n))

for i, ki in enumerate(keys):
    for j, kj in enumerate(keys):
        if i == j:
            cka_matrix[i, j] = 1.0
        elif i < j:
            val = linear_CKA(untrained[ki], untrained[kj])
            cka_matrix[i, j] = val
            cka_matrix[j, i] = val
        print(f"  CKA({ki:12s}, {kj:12s}) = {cka_matrix[i,j]:.4f}")

# Save
df_cka = pd.DataFrame(cka_matrix, index=keys, columns=keys).round(4)
df_cka.to_csv(os.path.join(OUT_DIR, "cka_untrained_matrix.csv"))
print(f"\nSaved: cka_untrained_matrix.csv")

# Plot
fig, ax = plt.subplots(figsize=(8, 6))
mask = np.zeros_like(cka_matrix, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = False
sns.heatmap(df_cka, annot=True, fmt=".3f", cmap="Blues",
            vmin=0, vmax=1, ax=ax, linewidths=0.5,
            annot_kws={"size": 11})
ax.set_title("CKA: Untrained CNN Variants\n(Linear CKA, Test Set)", 
             fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "cka_untrained_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: cka_untrained_matrix.png")

# ─── CKA Matrix 2: Untrained vs Trained (same dimension) ─────────────────────
print("\n" + "=" * 60)
print("Computing CKA: Untrained vs Trained (same dimension)")

# Load Trained features — we need to extract them from the trained model
# Since trained CNN doesn't cache features the same way,
# we use the penultimate layer output saved during eval
# Check if trained feature cache exists
trained_keys = {
    "1D Flatten":  "features_test_trained_1d_flatten.npy",
    "1D Profile":  "features_test_trained_1d_profile.npy",
    "2D":          "features_test_trained_2d.npy",
    "2.5D Multi":  "features_test_trained_2.5d_multi.npy",
    "2.5D Slab":   "features_test_trained_2.5d_slab.npy",
    "3D":          "features_test_trained_3d.npy",
}

trained = {}
for name, fname in trained_keys.items():
    path = os.path.join(OUT_DIR, fname)
    if os.path.exists(path):
        X = np.load(path)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        trained[name] = X
        print(f"  ✅ Trained {name}: {X.shape}")
    else:
        print(f"  ⚠️  Trained features not cached for {name} — need to extract")

if trained:
    # Compute CKA for matching pairs
    print("\n  Untrained vs Trained CKA (same dimension):")
    uv_t_results = {}
    for name in keys:
        if name in trained:
            val = linear_CKA(untrained[name], trained[name])
            uv_t_results[name] = val
            print(f"  CKA(Untrained {name}, Trained {name}) = {val:.4f}")

    pd.Series(uv_t_results).round(4).to_csv(
        os.path.join(OUT_DIR, "cka_untrained_vs_trained.csv"), header=["CKA"])
else:
    print("\n  ⚠️  Trained features not found — run feature extraction first")
    print("  → Will extract trained features below")

# ─── Extract Trained CNN features if needed ───────────────────────────────────
if not trained:
    print("\n" + "=" * 60)
    print("Extracting Trained CNN features for CKA")
    print("Loading trained models from checkpoints...")

    import re
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import nibabel as nib
    import scipy.ndimage as ndi
    from torch.utils.data import Dataset, DataLoader

    CKPT_DIR    = "/home/ads_sry/royseo/untrained-cnn-project/checkpoints"
    IMG_DIR     = "/home/ads_sry/royseo/ADNI-raw-4508images-A100"
    TAB_CSV     = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
    TEST_CSV    = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"
    SLICE_SIZE  = (128, 128)
    SEQ_LEN     = 512
    SLAB_HALF   = 4
    DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

    # File map
    file_by_id = {}
    for f in os.listdir(IMG_DIR):
        m = re.search(r"_I(\d+)\.nii", f)
        if m:
            file_by_id[int(m.group(1))] = os.path.join(IMG_DIR, f)

    tab     = pd.read_csv(TAB_CSV)
    test_df = pd.read_csv(TEST_CSV)
    test_df = test_df.merge(tab[["Image Data ID","Age","Sex"]], on="Image Data ID", how="left")
    test_df["filepath"] = test_df["Image Data ID"].map(file_by_id)
    test_df = test_df.dropna(subset=["filepath"]).reset_index(drop=True)
    print(f"  Test set: {len(test_df)} samples")

    # Preprocessing (same as training script)
    def robust_scale(img):
        mask = img > np.percentile(img, 5)
        lo, hi = np.percentile(img[mask], [2, 98])
        clipped = np.clip(img, lo, hi)
        brain = clipped[mask]
        q25, q75 = np.percentile(brain, [25, 75])
        iqr = float(q75 - q25) + 1e-8
        out = np.zeros_like(clipped)
        out[mask] = (brain - float(np.median(brain))) / iqr
        return out

    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    def resize_slice(sl): return ndi.zoom(sl, [SLICE_SIZE[0]/sl.shape[0], SLICE_SIZE[1]/sl.shape[1]], order=1)
    def resize_1d(seq):
        return np.interp(np.linspace(0,1,SEQ_LEN), np.linspace(0,1,len(seq)), seq)

    def get_input(path, variant):
        vol = robust_scale(nib.load(path).get_fdata().astype(np.float32))
        sx,sy,sz = vol.shape; cx,cy,cz = sx//2,sy//2,sz//2
        if variant=="1d_flatten":
            small = ndi.zoom(vol,[32/sx,32/sy,32/sz],order=1)
            return norm(resize_1d(small.flatten()))[np.newaxis,:]
        elif variant=="1d_profile":
            return np.stack([norm(resize_1d(vol.mean(axis=(1,2)))),
                             norm(resize_1d(vol.mean(axis=(0,2)))),
                             norm(resize_1d(vol.mean(axis=(0,1))))], axis=0)
        elif variant=="2d":
            return norm(resize_slice(vol[:,:,cz]))[np.newaxis,:,:]
        elif variant=="2.5d_multi":
            return np.stack([norm(resize_slice(vol[:,:,cz])),
                             norm(resize_slice(vol[:,cy,:])),
                             norm(resize_slice(vol[cx,:,:]))], axis=0)
        elif variant=="2.5d_slab":
            return np.stack([norm(resize_slice(vol[:,:,max(0,min(i,sz-1))]))
                             for i in range(cz-SLAB_HALF,cz+SLAB_HALF+1)], axis=0)
        elif variant=="3d":
            v = ndi.zoom(vol,[91/vol.shape[0],109/vol.shape[1],91/vol.shape[2]],order=1)
            return norm(v)[np.newaxis,:,:,:]

    class TestDataset(Dataset):
        def __init__(self, df, variant):
            self.df=df; self.variant=variant
        def __len__(self): return len(self.df)
        def __getitem__(self,idx):
            return torch.from_numpy(get_input(self.df.iloc[idx]["filepath"],self.variant)).float()

    # Model (same as training script)
    class DSConv1d(nn.Module):
        def __init__(self,i,o,k=3,p=1):
            super().__init__()
            self.net=nn.Sequential(nn.Conv1d(i,i,k,padding=p,groups=i),nn.Conv1d(i,o,1))
        def forward(self,x): return self.net(x)

    class DSConv2d(nn.Module):
        def __init__(self,i,o,k=3,p=1):
            super().__init__()
            self.net=nn.Sequential(nn.Conv2d(i,i,k,padding=p,groups=i),nn.Conv2d(i,o,1))
        def forward(self,x): return self.net(x)

    class DSConv3d(nn.Module):
        def __init__(self,i,o,k=3,p=1):
            super().__init__()
            self.net=nn.Sequential(nn.Conv3d(i,i,k,padding=p,groups=i),nn.Conv3d(i,o,1))
        def forward(self,x): return self.net(x)

    def make_block_1d(ic,oc,first=False):
        ca = nn.Conv1d(ic,oc,3,padding=1) if first else DSConv1d(ic,oc)
        return nn.Sequential(ca,nn.GroupNorm(8,oc),nn.ReLU(),DSConv1d(oc,oc),nn.GroupNorm(8,oc),nn.ReLU(),nn.AvgPool1d(2))

    def make_block_2d(ic,oc,first=False):
        ca = nn.Conv2d(ic,oc,3,padding=1) if first else DSConv2d(ic,oc)
        return nn.Sequential(ca,nn.GroupNorm(8,oc),nn.ReLU(),DSConv2d(oc,oc),nn.GroupNorm(8,oc),nn.ReLU(),nn.AvgPool2d(2))

    def make_block_3d(ic,oc,first=False):
        ca = nn.Conv3d(ic,oc,3,padding=1) if first else DSConv3d(ic,oc)
        return nn.Sequential(ca,nn.GroupNorm(8,oc),nn.ReLU(),DSConv3d(oc,oc),nn.GroupNorm(8,oc),nn.ReLU(),nn.AvgPool3d(2))

    class MultiTaskCNN(nn.Module):
        def __init__(self,in_channels,dim):
            super().__init__(); self.dim=dim
            if dim=="1d":
                self.encoder=nn.Sequential(make_block_1d(in_channels,64,True),make_block_1d(64,128),make_block_1d(128,256),make_block_1d(256,512),nn.AdaptiveAvgPool1d(1))
            elif dim=="2d":
                self.encoder=nn.Sequential(make_block_2d(in_channels,64,True),make_block_2d(64,128),make_block_2d(128,256),make_block_2d(256,512),nn.AdaptiveAvgPool2d(1))
            elif dim=="3d":
                self.encoder=nn.Sequential(make_block_3d(in_channels,64,True),make_block_3d(64,128),make_block_3d(128,256),make_block_3d(256,512),nn.AdaptiveAvgPool3d(1))
            self.head_adcn=nn.Linear(512,2); self.head_age=nn.Linear(512,1); self.head_sex=nn.Linear(512,2)
        def forward(self,x):
            feat=self.encoder(x).view(x.size(0),-1)
            return feat  # return features, not predictions

    VARIANT_CONFIG = {
        "1d_flatten": {"in_ch":1,"dim":"1d","ckpt":"trained_1d_flatten.pt"},
        "1d_profile": {"in_ch":3,"dim":"1d","ckpt":"trained_1d_profile.pt"},
        "2d":         {"in_ch":1,"dim":"2d","ckpt":"trained_2d.pt"},
        "2.5d_multi": {"in_ch":3,"dim":"2d","ckpt":"trained_2.5d_multi.pt"},
        "2.5d_slab":  {"in_ch":9,"dim":"2d","ckpt":"trained_2.5d_slab.pt"},
        "3d":         {"in_ch":1,"dim":"3d","ckpt":"trained_3d.pt"},
    }

    KEY_MAP = {
        "1d_flatten":"1D Flatten","1d_profile":"1D Profile",
        "2d":"2D","2.5d_multi":"2.5D Multi","2.5d_slab":"2.5D Slab","3d":"3D"
    }

    for variant, cfg in VARIANT_CONFIG.items():
        ckpt_path = os.path.join(CKPT_DIR, cfg["ckpt"])
        if not os.path.exists(ckpt_path):
            print(f"  ❌ Checkpoint not found: {ckpt_path}")
            continue

        model = MultiTaskCNN(cfg["in_ch"], cfg["dim"]).to(DEVICE)
        state = torch.load(ckpt_path, map_location=DEVICE)
        # Remove head weights (we only want encoder)
        encoder_state = {k:v for k,v in state.items() if k.startswith("encoder")}
        model.load_state_dict(state, strict=False)
        model.eval()

        ds = TestDataset(test_df, variant)
        ld = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)

        feats = []
        with torch.no_grad():
            for batch in ld:
                feats.append(model(batch.to(DEVICE)).cpu().numpy())
        feats = np.vstack(feats)

        save_path = os.path.join(OUT_DIR, f"features_test_trained_{variant}.npy")
        np.save(save_path, feats)

        name = KEY_MAP[variant]
        X = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)
        trained[name] = X
        print(f"  ✅ Extracted Trained {name}: {feats.shape}")

    # Now compute Untrained vs Trained CKA
    print("\n  Untrained vs Trained CKA (same dimension):")
    uv_t_results = {}
    for name in keys:
        if name in trained:
            val = linear_CKA(untrained[name], trained[name])
            uv_t_results[name] = val
            print(f"  CKA(Untrained {name:12s}, Trained {name:12s}) = {val:.4f}")

    pd.Series(uv_t_results).round(4).to_csv(
        os.path.join(OUT_DIR, "cka_untrained_vs_trained.csv"), header=["CKA"])

# ─── CKA Matrix 3: 3D Untrained vs everything ─────────────────────────────────
print("\n" + "=" * 60)
print("CKA: 3D Untrained vs all variants")

ref = untrained["3D"]
cross_results = {}

print("\n  vs Untrained variants:")
for name, X in untrained.items():
    val = linear_CKA(ref, X)
    cross_results[f"vs Untrained {name}"] = val
    print(f"  CKA(3D Untrained, Untrained {name:12s}) = {val:.4f}")

if trained:
    print("\n  vs Trained variants:")
    for name, X in trained.items():
        val = linear_CKA(ref, X)
        cross_results[f"vs Trained {name}"] = val
        print(f"  CKA(3D Untrained, Trained   {name:12s}) = {val:.4f}")

pd.Series(cross_results).round(4).to_csv(
    os.path.join(OUT_DIR, "cka_3d_untrained_vs_all.csv"), header=["CKA"])

# ─── Plot: Untrained vs Trained bar chart ────────────────────────────────────
if trained:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: full untrained CKA matrix
    ax = axes[0]
    sns.heatmap(df_cka, annot=True, fmt=".3f", cmap="Blues",
                vmin=0, vmax=1, ax=ax, linewidths=0.5,
                annot_kws={"size": 10})
    ax.set_title("Untrained CNN\nInter-Dimension CKA", fontsize=12, fontweight="bold")
    ax.tick_params(axis='x', rotation=45)

    # Right: Untrained vs Trained per dimension
    ax = axes[1]
    dims = list(uv_t_results.keys())
    vals = [uv_t_results[d] for d in dims]
    colors = ["#1E2761" if v > 0.5 else "#FB8C00" for v in vals]
    bars = ax.bar(dims, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_title("CKA: Untrained vs Trained\n(same dimension)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Linear CKA")
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "cka_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: cka_analysis.png")

print("\n" + "=" * 60)
print("CKA Analysis Complete!")
print(f"Results saved to: {OUT_DIR}")
print(f"Figures saved to: {FIG_DIR}")