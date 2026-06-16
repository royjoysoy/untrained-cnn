"""
1_2_run_uncnn_2d_25d_6_9_26.py
================================
Untrained CNN feature extraction for 2D and 2.5D variants of ADNI.

Variants:
  - 2D         : center axial slice only (1 channel)
  - 2.5D_multi : center axial + coronal + sagittal (3 channels, different directions)
  - 2.5D_slab  : center axial ±4 slices (9 channels, same direction, depth info)

All variants:
  - Resized to (128, 128) per slice for consistent input
  - Untrained 2D CNN with random weights (seed=0)
  - Same Random Forest protocol as 3D experiment
  - Features cached to disk

References:
  - uncnn.py (3D): https://github.com/epics-lab/untrained-cnn
  - Saxe et al. (ICML 2011) On Random Weights and Unsupervised Feature Learning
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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score
import sys

# ─── Paths ────────────────────────────────────────────────────────────────────
IMG_DIR   = "/home/ads_sry/royseo/ADNI-raw-4508images-A100"
TRAIN_CSV = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/train_label.csv"
VAL_CSV   = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/val_label.csv"
TEST_CSV  = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"
TAB_CSV   = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
OUT_DIR   = "/home/ads_sry/royseo/untrained-cnn-project/results"

SLICE_SIZE  = (128, 128)   # all 2D slices resized to this
SLAB_HALF   = 4            # slab = center ± 4 → 9 slices
WEIGHT_SEED = 0
BATCH_SIZE  = 32
NUM_WORKERS = 4
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, "/home/ads_sry/royseo/untrained-cnn-project/untrained-cnn")

# ─── Preprocessing helpers ────────────────────────────────────────────────────
def load_volume(path):
    """Load NIfTI and return float32 array."""
    return nib.load(path).get_fdata().astype(np.float32)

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

def norm(ch):
    mn, mx = ch.min(), ch.max()
    if mx - mn < 1e-8:
        return np.zeros_like(ch)
    return (ch - mn) / (mx - mn)

def resize_slice(sl, target=SLICE_SIZE):
    """Resize a 2D slice to target shape."""
    zoom = [target[0] / sl.shape[0], target[1] / sl.shape[1]]
    return ndi.zoom(sl, zoom, order=1)

def extract_slices(path, variant):
    """
    variant: '2d' | '2.5d_multi' | '2.5d_slab'
    Returns: numpy array (C, H, W) normalized
    """
    vol = load_volume(path)
    vol = robust_scale(vol)

    sx, sy, sz = vol.shape
    cx = sx // 2   # sagittal center
    cy = sy // 2   # coronal center
    cz = sz // 2   # axial center

    if variant == "2d":
        # Single center axial slice
        sl = resize_slice(vol[:, :, cz])
        sl = norm(sl)
        return sl[np.newaxis, :, :]   # (1, H, W)

    elif variant == "2.5d_multi":
        # 3 directions, 1 slice each → 3 channels
        axial    = norm(resize_slice(vol[:, :, cz]))          # top-down
        coronal  = norm(resize_slice(vol[:, cy, :]))          # front-back
        sagittal = norm(resize_slice(vol[cx, :, :]))          # left-right
        return np.stack([axial, coronal, sagittal], axis=0)   # (3, H, W)

    elif variant == "2.5d_slab":
        # 9 consecutive axial slices centered at cz
        slices = []
        for i in range(cz - SLAB_HALF, cz + SLAB_HALF + 1):
            i = max(0, min(i, sz - 1))   # clamp to valid range
            slices.append(norm(resize_slice(vol[:, :, i])))
        return np.stack(slices, axis=0)   # (9, H, W)

    else:
        raise ValueError(f"Unknown variant: {variant}")

# ─── Datasets ─────────────────────────────────────────────────────────────────
class SliceDataset(Dataset):
    def __init__(self, paths, variant):
        self.paths   = paths
        self.variant = variant

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = extract_slices(self.paths[idx], self.variant)
        return torch.from_numpy(arr).float()

# ─── Untrained 2D CNN ─────────────────────────────────────────────────────────
class DepthwiseSepConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.pw(self.dw(x))

class UnCNN2D(nn.Module):
    """
    2D analog of the 3D UnCNN from uncnn.py.
    Same block structure: 4 blocks with depthwise-separable convs,
    GroupNorm, AvgPool2d, and covariance pooling.
    in_channels: 1 (2D), 3 (2.5D-multi), 9 (2.5D-slab)
    """
    def __init__(self, in_channels=1, seed=WEIGHT_SEED):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        self.conv1a = nn.Conv2d(in_channels, 64, 3, padding=1)
        self.norm1a = nn.GroupNorm(8, 64)
        self.conv1b = nn.Conv2d(64, 64, 3, padding=1)
        self.norm1b = nn.GroupNorm(8, 64)
        self.down1  = nn.AvgPool2d(2)

        self.conv2a = DepthwiseSepConv2d(64, 128)
        self.norm2a = nn.GroupNorm(8, 128)
        self.conv2b = DepthwiseSepConv2d(128, 128)
        self.norm2b = nn.GroupNorm(8, 128)
        self.down2  = nn.AvgPool2d(2)

        self.conv3a = DepthwiseSepConv2d(128, 256)
        self.norm3a = nn.GroupNorm(8, 256)
        self.conv3b = DepthwiseSepConv2d(256, 256)
        self.norm3b = nn.GroupNorm(8, 256)
        self.down3  = nn.AvgPool2d(2)

        self.conv4a = DepthwiseSepConv2d(256, 512)
        self.norm4a = nn.GroupNorm(8, 512)
        self.conv4b = DepthwiseSepConv2d(512, 512)
        self.norm4b = nn.GroupNorm(8, 512)
        self.down4  = nn.AvgPool2d(2)

        self.avg_pool = nn.AdaptiveAvgPool2d(2)

    def _cov_pool(self, x, max_ch=32):
        b, c = x.size(0), min(x.size(1), max_ch)
        mean_feats = self.avg_pool(x).view(b, -1)
        xc   = x[:, :c]
        flat = xc.view(b, c, -1)
        flat = flat - flat.mean(dim=2, keepdim=True)
        cov  = torch.bmm(flat, flat.transpose(1, 2)) / (flat.size(2) - 1)
        idx  = torch.triu_indices(c, c, offset=1)
        cov_feats = cov[:, idx[0], idx[1]]
        return torch.cat([mean_feats, cov_feats], dim=1)

    def forward(self, x):
        x1 = F.relu(self.norm1a(self.conv1a(x)))
        x1 = self.down1(F.relu(self.norm1b(self.conv1b(x1))))
        x2 = F.relu(self.norm2a(self.conv2a(x1)))
        x2 = self.down2(F.relu(self.norm2b(self.conv2b(x2))))
        x3 = F.relu(self.norm3a(self.conv3a(x2)))
        x3 = self.down3(F.relu(self.norm3b(self.conv3b(x3))))
        x4 = F.relu(self.norm4a(self.conv4a(x3)))
        x4 = self.down4(F.relu(self.norm4b(self.conv4b(x4))))
        return torch.cat([
            self._cov_pool(x1, 32),
            self._cov_pool(x2, 32),
            self._cov_pool(x3, 32),
            self._cov_pool(x4, 32),
        ], dim=1)

# ─── Feature extraction ───────────────────────────────────────────────────────
VARIANT_CHANNELS = {"2d": 1, "2.5d_multi": 3, "2.5d_slab": 9}

def get_or_extract_features_2d(paths, variant, split_name):
    cache_path = os.path.join(OUT_DIR, f"features_{split_name}_{variant}.npy")
    if os.path.exists(cache_path):
        print(f"  Loading cached: {cache_path}")
        return np.load(cache_path)

    in_ch = VARIANT_CHANNELS[variant]
    model = UnCNN2D(in_channels=in_ch, seed=WEIGHT_SEED).to(DEVICE)
    model.eval()

    dataset = SliceDataset(paths, variant)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS)

    print(f"  Extracting [{variant}] {split_name} ({len(paths)} scans)...")
    t0   = time.time()
    feats = []
    with torch.no_grad():
        for batch in loader:
            feats.append(model(batch.to(DEVICE)).cpu().numpy())

    feats = np.vstack(feats)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed/60:.1f} min → shape {feats.shape}")
    np.save(cache_path, feats)
    return feats

# ─── Data loading ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading splits and building file map")

tab = pd.read_csv(TAB_CSV)

file_by_id = {}
for f in os.listdir(IMG_DIR):
    m = re.search(r"_I(\d+)\.nii", f)
    if m:
        file_by_id[int(m.group(1))] = os.path.join(IMG_DIR, f)

def load_split(csv_path, name):
    df = pd.read_csv(csv_path)
    df = df.merge(tab[["Image Data ID", "Age", "Sex"]], on="Image Data ID", how="left")
    df["filepath"]  = df["Image Data ID"].map(file_by_id)
    df = df.dropna(subset=["filepath"])
    df["sex_bin"]   = (df["Sex"] == "M").astype(int)
    print(f"  {name}: {len(df)} samples")
    return df

train_df = load_split(TRAIN_CSV, "Train")
val_df   = load_split(VAL_CSV,   "Val  ")
test_df  = load_split(TEST_CSV,  "Test ")

# Combine train+val (same as final 3D experiment)
tv_df = pd.concat([train_df, val_df], ignore_index=True)

# ─── Run all variants ─────────────────────────────────────────────────────────
RF_CLF = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features="sqrt", class_weight="balanced",
              random_state=42, n_jobs=-1)
RF_REG = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features=1.0, random_state=42, n_jobs=-1)

all_results = {}

for variant in ["2d", "2.5d_multi", "2.5d_slab"]:
    print("\n" + "=" * 60)
    print(f"VARIANT: {variant.upper()}")

    # Feature extraction
    X_train = get_or_extract_features_2d(train_df["filepath"].tolist(), variant, "train")
    X_val   = get_or_extract_features_2d(val_df["filepath"].tolist(),   variant, "val")
    X_test  = get_or_extract_features_2d(test_df["filepath"].tolist(),  variant, "test")

    # Combine train+val
    X_tv = np.vstack([X_train, X_val])

    # z-score (fit on train+val)
    mean = X_tv.mean(axis=0); std = X_tv.std(axis=0) + 1e-8
    X_tv_z   = (X_tv   - mean) / std
    X_test_z = (X_test - mean) / std

    # Task A: AD vs CN
    mask_tv   = tv_df["DX2"].isin([0, 2])
    mask_test = test_df["DX2"].isin([0, 2])
    clf = RandomForestClassifier(**RF_CLF)
    clf.fit(X_tv_z[mask_tv], tv_df[mask_tv]["DX2"])
    preds = clf.predict(X_test_z[mask_test])
    proba = clf.predict_proba(X_test_z[mask_test])[:, 1]
    adcn_bal = balanced_accuracy_score(test_df[mask_test]["DX2"], preds)
    adcn_auc = roc_auc_score(test_df[mask_test]["DX2"], proba)
    print(f"  AD vs CN  | BalAcc: {adcn_bal:.4f} | AUC: {adcn_auc:.4f}")

    # Task B: Age
    reg = RandomForestRegressor(**RF_REG)
    reg.fit(X_tv_z, tv_df["Age"])
    preds_age = reg.predict(X_test_z)
    age_mae  = mean_absolute_error(test_df["Age"], preds_age)
    age_corr = np.corrcoef(test_df["Age"], preds_age)[0, 1]
    print(f"  Age       | MAE: {age_mae:.4f} | r: {age_corr:.4f}")

    # Task C: Sex
    clf_sex = RandomForestClassifier(**RF_CLF)
    clf_sex.fit(X_tv_z, tv_df["sex_bin"])
    preds_sex = clf_sex.predict(X_test_z)
    proba_sex = clf_sex.predict_proba(X_test_z)[:, 1]
    sex_bal = balanced_accuracy_score(test_df["sex_bin"], preds_sex)
    sex_auc = roc_auc_score(test_df["sex_bin"], proba_sex)
    print(f"  Sex       | BalAcc: {sex_bal:.4f} | AUC: {sex_auc:.4f}")

    all_results[variant] = {
        "AD/CN BalAcc": adcn_bal, "AD/CN AUC": adcn_auc,
        "Age MAE": age_mae,       "Age r": age_corr,
        "Sex BalAcc": sex_bal,    "Sex AUC": sex_auc,
    }

# ─── Final comparison table ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL COMPARISON (Test set, Train+Val RF)")
print()

# Load 3D results for comparison
results_3d = {
    "AD/CN BalAcc": 0.5755, "AD/CN AUC": 0.6217,
    "Age MAE": 5.1624,      "Age r": 0.4347,
    "Sex BalAcc": 0.9219,   "Sex AUC": 0.9716,
}
all_results["3d"] = results_3d

df_res = pd.DataFrame(all_results).T
df_res.index = ["2D", "2.5D (multi-slice)", "2.5D (slab)", "3D"]
df_res = df_res.round(4)

print(df_res.to_string())

save_path = os.path.join(OUT_DIR, "results_dimensionality_comparison.csv")
df_res.to_csv(save_path)
print(f"\nSaved to: {save_path}")
print("\nDone.")