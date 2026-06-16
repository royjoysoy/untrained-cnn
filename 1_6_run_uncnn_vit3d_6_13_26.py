"""
1_6_run_uncnn_vit3d_6_13_26.py
================================
Untrained 3D Vision Transformer (ViT) feature extraction on ADNI.

Compares with Untrained 3D CNN to answer:
  "Is locality (CNN) the key inductive bias, or does any architecture work?"

Architecture:
  - 3D volume → (96, 96, 96) resize
  - Patch size: 16×16×16 → 216 tokens
  - Random weight ViT (seed=0, no training)
  - 6 transformer layers, 8 heads, embed_dim=512
  - CLS token → 512-dim feature vector
  - Same Random Forest downstream as all other experiments

References:
  - Dosovitskiy et al. (ICLR 2021) An Image is Worth 16x16 Words
    https://arxiv.org/abs/2010.11929
  - Raghu et al. (NeurIPS 2021) Do Vision Transformers See Like CNNs?
    https://arxiv.org/abs/2108.08810
  - Zhong & Andreas (NeurIPS 2024) Algorithmic Capabilities of Random Transformers
"""

import os
import re
import time
import numpy as np
import pandas as pd
import nibabel as nib
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score

# ─── Paths ────────────────────────────────────────────────────────────────────
IMG_DIR   = "/home/ads_sry/royseo/ADNI-raw-4508images-A100"
TRAIN_CSV = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/train_label.csv"
VAL_CSV   = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/val_label.csv"
TEST_CSV  = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"
TAB_CSV   = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
OUT_DIR   = "/home/ads_sry/royseo/untrained-cnn-project/results"

# ─── ViT Hyperparameters ──────────────────────────────────────────────────────
VOL_SIZE    = (96, 96, 96)    # resize all volumes to this
PATCH_SIZE  = 16              # 16×16×16 patches
NUM_PATCHES = (96 // 16) ** 3 # = 216 tokens
EMBED_DIM   = 512
NUM_HEADS   = 8
NUM_LAYERS  = 6
MLP_RATIO   = 4
WEIGHT_SEED = 0
BATCH_SIZE  = 8               # smaller batch for ViT (more memory)
NUM_WORKERS = 4
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)

# ─── Preprocessing ────────────────────────────────────────────────────────────
def load_and_preprocess(path):
    """Load NIfTI, robust scale, resize to VOL_SIZE."""
    vol = nib.load(path).get_fdata().astype(np.float32)

    # Robust scale
    mask = vol > np.percentile(vol, 5)
    lo, hi = np.percentile(vol[mask], [2, 98])
    vol = np.clip(vol, lo, hi)
    brain = vol[mask]
    q25, q75 = np.percentile(brain, [25, 75])
    iqr = float(q75 - q25) + 1e-8
    out = np.zeros_like(vol)
    out[mask] = (brain - float(np.median(brain))) / iqr
    vol = out

    # Resize to VOL_SIZE
    zoom = [VOL_SIZE[k] / vol.shape[k] for k in range(3)]
    vol  = ndi.zoom(vol, zoom, order=1)

    # Normalize to [0, 1]
    mn, mx = vol.min(), vol.max()
    vol = (vol - mn) / (mx - mn + 1e-8)

    return vol[np.newaxis, :, :, :]   # (1, 96, 96, 96)

# ─── Dataset ──────────────────────────────────────────────────────────────────
class MRIDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = load_and_preprocess(self.paths[idx])
        return torch.from_numpy(arr).float()

# ─── 3D Patch Embedding ───────────────────────────────────────────────────────
class PatchEmbed3D(nn.Module):
    """
    3D volume → sequence of patch embeddings.
    Input:  (B, 1, H, W, D)
    Output: (B, num_patches, embed_dim)
    """
    def __init__(self, vol_size=96, patch_size=16, in_ch=1, embed_dim=512):
        super().__init__()
        self.num_patches = (vol_size // patch_size) ** 3
        self.proj = nn.Conv3d(
            in_ch, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, 1, H, W, D)
        x = self.proj(x)          # (B, embed_dim, h, w, d)
        B, C, h, w, d = x.shape
        x = x.flatten(2)          # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)     # (B, num_patches, embed_dim)
        return x

# ─── Untrained 3D ViT ─────────────────────────────────────────────────────────
class UnViT3D(nn.Module):
    """
    Untrained 3D Vision Transformer.
    Random weights, no backpropagation.
    Uses CLS token output as feature vector.

    Key difference from CNN:
      - No locality bias: all patches attend to all patches
      - No hierarchy: single-scale processing
      - Global receptive field from layer 1
    """
    def __init__(self,
                 vol_size=96, patch_size=16, in_ch=1,
                 embed_dim=512, num_heads=8, num_layers=6,
                 mlp_ratio=4, seed=0):
        super().__init__()

        if seed is not None:
            torch.manual_seed(seed)

        num_patches = (vol_size // patch_size) ** 3

        # Patch embedding
        self.patch_embed = PatchEmbed3D(vol_size, patch_size, in_ch, embed_dim)

        # CLS token + positional embedding
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches + 1, embed_dim) * 0.02
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # Pre-LN (more stable)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B = x.size(0)

        # Patch embedding
        x = self.patch_embed(x)                        # (B, N, D)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)         # (B, 1, D)
        x   = torch.cat([cls, x], dim=1)               # (B, N+1, D)

        # Add positional embedding
        x = x + self.pos_embed                         # (B, N+1, D)

        # Transformer
        x = self.transformer(x)                        # (B, N+1, D)
        x = self.norm(x)

        # CLS token output as feature
        return x[:, 0, :]                              # (B, D)

# ─── Feature extraction ───────────────────────────────────────────────────────
def get_or_extract_features(paths, split_name):
    cache_path = os.path.join(OUT_DIR, f"features_{split_name}_vit3d.npy")
    if os.path.exists(cache_path):
        print(f"  Loading cached: {cache_path}")
        return np.load(cache_path)

    model = UnViT3D(
        vol_size=VOL_SIZE[0], patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM, num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS, mlp_ratio=MLP_RATIO,
        seed=WEIGHT_SEED
    ).to(DEVICE)
    model.eval()

    print(f"  ViT params: {sum(p.numel() for p in model.parameters()):,}")

    dataset = MRIDataset(paths)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True)

    print(f"  Extracting [ViT 3D] {split_name} ({len(paths)} scans)...")
    t0    = time.time()
    feats = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            feats.append(model(batch.to(DEVICE)).cpu().numpy())
            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                pct = (i + 1) / len(loader) * 100
                print(f"    {pct:.0f}% ({elapsed/60:.1f} min elapsed)")

    feats   = np.vstack(feats)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed/60:.1f} min → shape {feats.shape}")
    np.save(cache_path, feats)
    return feats

# ─── Data loading ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Untrained 3D ViT — ADNI Feature Extraction + Evaluation")
print(f"  Volume size: {VOL_SIZE}, Patch: {PATCH_SIZE}³")
print(f"  Tokens: {NUM_PATCHES}, Embed: {EMBED_DIM}, Layers: {NUM_LAYERS}")
print(f"  Device: {DEVICE}")
print()

tab = pd.read_csv(TAB_CSV)

file_by_id = {}
for f in os.listdir(IMG_DIR):
    m = re.search(r"_I(\d+)\.nii", f)
    if m:
        file_by_id[int(m.group(1))] = os.path.join(IMG_DIR, f)

def load_split(csv_path, name):
    df = pd.read_csv(csv_path)
    df = df.merge(tab[["Image Data ID","Age","Sex"]], on="Image Data ID", how="left")
    df["filepath"] = df["Image Data ID"].map(file_by_id)
    df = df.dropna(subset=["filepath"])
    df["sex_bin"] = (df["Sex"] == "M").astype(int)
    print(f"  {name}: {len(df)} samples")
    return df

train_df = load_split(TRAIN_CSV, "Train")
val_df   = load_split(VAL_CSV,   "Val  ")
test_df  = load_split(TEST_CSV,  "Test ")
tv_df    = pd.concat([train_df, val_df], ignore_index=True)

# ─── Feature extraction ───────────────────────────────────────────────────────
print("\nExtracting features...")
X_train = get_or_extract_features(train_df["filepath"].tolist(), "train")
X_val   = get_or_extract_features(val_df["filepath"].tolist(),   "val")
X_test  = get_or_extract_features(test_df["filepath"].tolist(),  "test")

# Combine train+val, z-score
X_tv   = np.vstack([X_train, X_val])
mean   = X_tv.mean(axis=0); std = X_tv.std(axis=0) + 1e-8
X_tv_z = (X_tv   - mean) / std
X_te_z = (X_test - mean) / std

# ─── Random Forest evaluation ─────────────────────────────────────────────────
RF_CLF = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features="sqrt", class_weight="balanced",
              random_state=42, n_jobs=-1)
RF_REG = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features=1.0, random_state=42, n_jobs=-1)

print("\n" + "=" * 60)
print("Downstream evaluation (Train+Val RF → Test)")

# Task A: AD vs CN
mask_tv = tv_df["DX2"].isin([0,2])
mask_te = test_df["DX2"].isin([0,2])
clf = RandomForestClassifier(**RF_CLF)
clf.fit(X_tv_z[mask_tv], tv_df[mask_tv]["DX2"])
preds = clf.predict(X_te_z[mask_te])
proba = clf.predict_proba(X_te_z[mask_te])[:,1]
adcn_bal = balanced_accuracy_score(test_df[mask_te]["DX2"], preds)
adcn_auc = roc_auc_score(test_df[mask_te]["DX2"], proba)
print(f"  AD vs CN  | BalAcc: {adcn_bal:.4f} | AUC: {adcn_auc:.4f}")

# Task B: Age
reg = RandomForestRegressor(**RF_REG)
reg.fit(X_tv_z, tv_df["Age"])
preds_age = reg.predict(X_te_z)
age_mae  = mean_absolute_error(test_df["Age"], preds_age)
age_corr = np.corrcoef(test_df["Age"], preds_age)[0,1]
print(f"  Age       | MAE: {age_mae:.4f} | r: {age_corr:.4f}")

# Task C: Sex
clf_sex = RandomForestClassifier(**RF_CLF)
clf_sex.fit(X_tv_z, tv_df["sex_bin"])
preds_sex = clf_sex.predict(X_te_z)
proba_sex = clf_sex.predict_proba(X_te_z)[:,1]
sex_bal = balanced_accuracy_score(test_df["sex_bin"], preds_sex)
sex_auc = roc_auc_score(test_df["sex_bin"], proba_sex)
print(f"  Sex       | BalAcc: {sex_bal:.4f} | AUC: {sex_auc:.4f}")

# ─── Save results ─────────────────────────────────────────────────────────────
results = {
    "AD/CN BalAcc": adcn_bal, "AD/CN AUC": adcn_auc,
    "Age MAE": age_mae,       "Age r": age_corr,
    "Sex BalAcc": sex_bal,    "Sex AUC": sex_auc,
}

print("\n" + "=" * 60)
print("Comparison: Untrained CNN 3D vs Untrained ViT 3D")
cnn_3d = {
    "AD/CN BalAcc": 0.5755, "AD/CN AUC": 0.6217,
    "Age MAE": 5.1624,       "Age r": 0.4347,
    "Sex BalAcc": 0.9219,    "Sex AUC": 0.9716,
}
print(f"\n{'Metric':20s} {'CNN 3D':>12} {'ViT 3D':>12} {'Δ (ViT-CNN)':>14}")
print("-" * 60)
for k in cnn_3d:
    c = cnn_3d[k]; v = results[k]
    delta = v - c if "MAE" not in k else c - v
    sign  = "✅" if delta > 0 else "❌"
    print(f"  {k:18s} {c:12.4f} {v:12.4f} {delta:+12.4f} {sign}")

save_path = os.path.join(OUT_DIR, "results_vit3d.csv")
pd.DataFrame([results]).T.round(4).to_csv(save_path)
print(f"\nSaved to: {save_path}")
print("Features cached in:", OUT_DIR)
print("\nDone.")