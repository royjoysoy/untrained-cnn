"""
1_7_run_uncnn_vit3d_fair_6_13_26.py
=====================================
Untrained 3D ViT with SAME input conditions as Untrained 3D CNN.

Fair comparison:
  - Input size: 96×112×96 (padded from 91×109×91, patch 16 friendly)
  - Same preprocessing as CNN: robust scale + rank filter + Sobel edge
  - 3-channel input (same as CNN)
  - patch size: 16×16×16 → 6×7×6 = 252 tokens
  - Random weights (seed=0), no backpropagation
  - Same Random Forest downstream protocol

Why this matters:
  Previous ViT used 96³ with simple normalize → unfair comparison.
  This version controls for input size and preprocessing.

References:
  - Dosovitskiy et al. (ICLR 2021) An Image is Worth 16x16 Words
  - Raghu et al. (NeurIPS 2021) Do Vision Transformers See Like CNNs?
  - uncnn.py preprocessing: https://github.com/epics-lab/untrained-cnn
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
# Same spatial coverage as CNN (91×109×91), padded to patch-friendly size
VOL_SIZE   = (96, 112, 96)    # padded: 91→96 (+5), 109→112 (+3), 91→96 (+5)
PATCH_SIZE = 16               # 16×16×16 patches
NH = VOL_SIZE[0] // PATCH_SIZE  # 6
NW = VOL_SIZE[1] // PATCH_SIZE  # 7
ND = VOL_SIZE[2] // PATCH_SIZE  # 6
NUM_PATCHES = NH * NW * ND      # 252 tokens
IN_CHANNELS = 3                 # same as CNN: robust + rank + sobel
EMBED_DIM   = 512
NUM_HEADS   = 8
NUM_LAYERS  = 6
MLP_RATIO   = 4
WEIGHT_SEED = 0
BATCH_SIZE  = 8
NUM_WORKERS = 4
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("Untrained 3D ViT (Fair Comparison)")
print(f"  Input:   {VOL_SIZE} (padded from 91×109×91)")
print(f"  Patch:   {PATCH_SIZE}³ → {NH}×{NW}×{ND} = {NUM_PATCHES} tokens")
print(f"  Channels: {IN_CHANNELS} (robust + rank + sobel, same as CNN)")
print(f"  Embed:   {EMBED_DIM}, Heads: {NUM_HEADS}, Layers: {NUM_LAYERS}")
print(f"  Device:  {DEVICE}")

# ─── Preprocessing (identical to uncnn.py) ────────────────────────────────────
def robust_scale(vol):
    """Robust intensity normalization (same as uncnn.py)."""
    mask = vol > np.percentile(vol, 5)
    lo, hi = np.percentile(vol[mask], [2, 98])
    vol = np.clip(vol, lo, hi)
    brain = vol[mask]
    q25, q75 = np.percentile(brain, [25, 75])
    iqr = float(q75 - q25) + 1e-8
    out = np.zeros_like(vol)
    out[mask] = (brain - float(np.median(brain))) / iqr
    return out

def rank_filter(vol, size=3):
    """Local median filter — scanner-invariant (same as uncnn.py)."""
    return ndi.median_filter(vol, size=size)

def sobel_magnitude(vol):
    """
    3D Sobel edge detection — gradient magnitude.
    Highlights boundaries between brain structures.
    Same as uncnn.py channel 3.

    Sobel = sqrt(Gx² + Gy² + Gz²)
    where Gx, Gy, Gz are directional derivatives.
    """
    gx = ndi.sobel(vol, axis=0)
    gy = ndi.sobel(vol, axis=1)
    gz = ndi.sobel(vol, axis=2)
    return np.sqrt(gx**2 + gy**2 + gz**2)

def norm(x):
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + 1e-8)

def pad_to_target(vol, target):
    """Zero-pad volume to target size."""
    pad = [(0, max(0, target[i] - vol.shape[i])) for i in range(3)]
    return np.pad(vol, pad, mode='constant', constant_values=0)

def load_and_preprocess(path):
    """
    3-channel preprocessing identical to uncnn.py:
      Ch1: robust-scaled intensity
      Ch2: rank filter (local median)
      Ch3: Sobel edge magnitude
    Then resize to VOL_SIZE via zoom + pad.
    """
    vol = nib.load(path).get_fdata().astype(np.float32)

    # Step 1: Robust scale
    vol_scaled = robust_scale(vol)

    # Step 2: Resize to CNN target (91×109×91) then pad to VOL_SIZE
    target_cnn = (91, 109, 91)
    zoom = [target_cnn[k] / vol.shape[k] for k in range(3)]
    vol_r = ndi.zoom(vol_scaled, zoom, order=1)

    # Step 3: 3 channels (same as CNN)
    ch1 = norm(vol_r)                    # robust scaled
    ch2 = norm(rank_filter(vol_r))       # rank filter
    ch3 = norm(sobel_magnitude(vol_r))   # sobel edges

    # Step 4: Pad to VOL_SIZE (96×112×96)
    ch1 = pad_to_target(ch1, VOL_SIZE)
    ch2 = pad_to_target(ch2, VOL_SIZE)
    ch3 = pad_to_target(ch3, VOL_SIZE)

    return np.stack([ch1, ch2, ch3], axis=0).astype(np.float32)  # (3, 96, 112, 96)

# ─── Dataset ──────────────────────────────────────────────────────────────────
class MRIDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return torch.from_numpy(load_and_preprocess(self.paths[idx]))

# ─── 3D Patch Embedding (3-channel) ──────────────────────────────────────────
class PatchEmbed3D(nn.Module):
    """
    3-channel 3D volume → patch token sequence.
    Input:  (B, 3, H, W, D)
    Output: (B, num_patches, embed_dim)
    """
    def __init__(self, vol_size, patch_size, in_ch=3, embed_dim=512):
        super().__init__()
        self.proj = nn.Conv3d(
            in_ch, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)           # (B, E, h, w, d)
        B, C, h, w, d = x.shape
        x = x.flatten(2)           # (B, E, N)
        x = x.transpose(1, 2)     # (B, N, E)
        return x

# ─── Untrained 3D ViT ─────────────────────────────────────────────────────────
class UnViT3D(nn.Module):
    def __init__(self, vol_size, patch_size, in_ch=3,
                 embed_dim=512, num_heads=8, num_layers=6,
                 mlp_ratio=4, seed=0):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        nh = vol_size[0] // patch_size
        nw = vol_size[1] // patch_size
        nd = vol_size[2] // patch_size
        num_patches = nh * nw * nd

        self.patch_embed = PatchEmbed3D(vol_size, patch_size, in_ch, embed_dim)
        self.cls_token   = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed   = nn.Parameter(
            torch.randn(1, num_patches + 1, embed_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=0.0, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = x + self.pos_embed
        x   = self.transformer(x)
        x   = self.norm(x)
        return x[:, 0, :]   # CLS token

# ─── Feature extraction ───────────────────────────────────────────────────────
def get_or_extract(paths, split_name):
    cache = os.path.join(OUT_DIR, f"features_{split_name}_vit3d_fair.npy")
    if os.path.exists(cache):
        print(f"  Loading cached: {cache}")
        return np.load(cache)

    model = UnViT3D(
        vol_size=VOL_SIZE, patch_size=PATCH_SIZE, in_ch=IN_CHANNELS,
        embed_dim=EMBED_DIM, num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS, mlp_ratio=MLP_RATIO, seed=WEIGHT_SEED
    ).to(DEVICE)
    model.eval()

    print(f"  ViT params: {sum(p.numel() for p in model.parameters()):,}")

    loader = DataLoader(MRIDataset(paths), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    print(f"  Extracting [ViT 3D fair] {split_name} ({len(paths)} scans)...")
    t0    = time.time()
    feats = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            feats.append(model(batch.to(DEVICE)).cpu().numpy())
            if (i+1) % 20 == 0:
                pct = (i+1)/len(loader)*100
                print(f"    {pct:.0f}% ({(time.time()-t0)/60:.1f} min)")

    feats = np.vstack(feats)
    print(f"  Done in {(time.time()-t0)/60:.1f} min → shape {feats.shape}")
    np.save(cache, feats)
    return feats

# ─── Data loading ─────────────────────────────────────────────────────────────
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

print()
train_df = load_split(TRAIN_CSV, "Train")
val_df   = load_split(VAL_CSV,   "Val  ")
test_df  = load_split(TEST_CSV,  "Test ")
tv_df    = pd.concat([train_df, val_df], ignore_index=True)

# ─── Extract features ─────────────────────────────────────────────────────────
print()
X_train = get_or_extract(train_df["filepath"].tolist(), "train")
X_val   = get_or_extract(val_df["filepath"].tolist(),   "val")
X_test  = get_or_extract(test_df["filepath"].tolist(),  "test")

X_tv   = np.vstack([X_train, X_val])
mean   = X_tv.mean(axis=0); std = X_tv.std(axis=0) + 1e-8
X_tv_z = (X_tv   - mean) / std
X_te_z = (X_test - mean) / std

# ─── Downstream evaluation ────────────────────────────────────────────────────
RF_CLF = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features="sqrt", class_weight="balanced",
              random_state=42, n_jobs=-1)
RF_REG = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features=1.0, random_state=42, n_jobs=-1)

print("\n" + "=" * 60)
print("Downstream evaluation (Train+Val RF → Test)")

# AD vs CN
mask_tv = tv_df["DX2"].isin([0,2])
mask_te = test_df["DX2"].isin([0,2])
clf = RandomForestClassifier(**RF_CLF)
clf.fit(X_tv_z[mask_tv], tv_df[mask_tv]["DX2"])
preds = clf.predict(X_te_z[mask_te])
proba = clf.predict_proba(X_te_z[mask_te])[:,1]
adcn_bal = balanced_accuracy_score(test_df[mask_te]["DX2"], preds)
adcn_auc = roc_auc_score(test_df[mask_te]["DX2"], proba)
print(f"  AD vs CN  | BalAcc: {adcn_bal:.4f} | AUC: {adcn_auc:.4f}")

# Age
reg = RandomForestRegressor(**RF_REG)
reg.fit(X_tv_z, tv_df["Age"])
preds_age = reg.predict(X_te_z)
age_mae  = mean_absolute_error(test_df["Age"], preds_age)
age_corr = np.corrcoef(test_df["Age"], preds_age)[0,1]
print(f"  Age       | MAE: {age_mae:.4f} | r: {age_corr:.4f}")

# Sex
clf_sex = RandomForestClassifier(**RF_CLF)
clf_sex.fit(X_tv_z, tv_df["sex_bin"])
preds_sex = clf_sex.predict(X_te_z)
proba_sex = clf_sex.predict_proba(X_te_z)[:,1]
sex_bal = balanced_accuracy_score(test_df["sex_bin"], preds_sex)
sex_auc = roc_auc_score(test_df["sex_bin"], proba_sex)
print(f"  Sex       | BalAcc: {sex_bal:.4f} | AUC: {sex_auc:.4f}")

# ─── Final comparison ─────────────────────────────────────────────────────────
results = {
    "AD/CN BalAcc": adcn_bal, "AD/CN AUC": adcn_auc,
    "Age MAE": age_mae,       "Age r": age_corr,
    "Sex BalAcc": sex_bal,    "Sex AUC": sex_auc,
}

print("\n" + "=" * 60)
print("Untrained CNN 3D vs Untrained ViT 3D (FAIR comparison)")
print(f"  Both: 91×109×91 spatial coverage, 3-channel preprocessing")
print()

cnn_3d = {
    "AD/CN BalAcc": 0.5755, "AD/CN AUC": 0.6217,
    "Age MAE": 5.1624,       "Age r": 0.4347,
    "Sex BalAcc": 0.9219,    "Sex AUC": 0.9716,
}

vit_unfair = {
    "AD/CN AUC": 0.5583, "Age MAE": 5.6347,
    "Age r": 0.1977, "Sex AUC": 0.8550,
}

print(f"{'Metric':20s} {'CNN 3D':>10} {'ViT (unfair)':>14} {'ViT (fair)':>12} {'Δ CNN vs fair ViT':>18}")
print("-" * 76)
for k in cnn_3d:
    c = cnn_3d[k]
    v = results[k]
    vu = vit_unfair.get(k, "—")
    delta = v - c if "MAE" not in k else c - v
    sign  = "✅" if delta > 0 else "❌"
    vu_str = f"{vu:.4f}" if isinstance(vu, float) else vu
    print(f"  {k:18s} {c:10.4f} {vu_str:>14} {v:12.4f} {delta:+16.4f} {sign}")

pd.DataFrame([results]).T.round(4).to_csv(
    os.path.join(OUT_DIR, "results_vit3d_fair.csv"))
print(f"\nSaved to: results_vit3d_fair.csv")
print("\nDone.")