"""
1_3_run_uncnn_1d_6_9_26.py
============================
Untrained 1D CNN feature extraction on ADNI.

1D variants:
  - 1d_flatten : 3D volume flattened to 1D sequence (no spatial structure)
  - 1d_profile : mean intensity profile along each axis (x, y, z) concatenated

Why 1D?
  - Removes all spatial locality and hierarchy
  - If 3D >> 1D → spatial structure is critical, not just signal statistics
  - Strongest evidence for RQ2: architecture × dimensionality interaction

References:
  - Saxe et al. (ICML 2011) On Random Weights and Unsupervised Feature Learning
  - Ulyanov et al. (CVPR 2018) Deep Image Prior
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

# ─── Paths ────────────────────────────────────────────────────────────────────
IMG_DIR   = "/home/ads_sry/royseo/ADNI-raw-4508images-A100"
TRAIN_CSV = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/train_label.csv"
VAL_CSV   = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/val_label.csv"
TEST_CSV  = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"
TAB_CSV   = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
OUT_DIR   = "/home/ads_sry/royseo/untrained-cnn-project/results"

SEQ_LEN     = 512    # all 1D sequences resized to this length
WEIGHT_SEED = 0
BATCH_SIZE  = 64
NUM_WORKERS = 4
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)

# ─── Preprocessing ────────────────────────────────────────────────────────────
def load_volume(path):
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

def norm1d(seq):
    mn, mx = seq.min(), seq.max()
    if mx - mn < 1e-8:
        return np.zeros_like(seq)
    return (seq - mn) / (mx - mn)

def resize_1d(seq, target=SEQ_LEN):
    """Resize 1D sequence to target length via linear interpolation."""
    x_old = np.linspace(0, 1, len(seq))
    x_new = np.linspace(0, 1, target)
    return np.interp(x_new, x_old, seq)

def extract_1d(path, variant):
    """
    variant: '1d_flatten' | '1d_profile'
    Returns: numpy array (C, L)
    """
    vol = load_volume(path)
    vol = robust_scale(vol)

    if variant == "1d_flatten":
        # Downsample volume first to manageable size, then flatten
        # zoom to 32x32x32 before flatten → 32768 → resize to SEQ_LEN
        small = ndi.zoom(vol, [32/vol.shape[0], 32/vol.shape[1], 32/vol.shape[2]], order=1)
        flat  = small.flatten()
        seq   = norm1d(resize_1d(flat, SEQ_LEN))
        return seq[np.newaxis, :]   # (1, SEQ_LEN)

    elif variant == "1d_profile":
        # Mean intensity projection along each axis → 3 sequences
        px = norm1d(resize_1d(vol.mean(axis=(1, 2)), SEQ_LEN))  # along x
        py = norm1d(resize_1d(vol.mean(axis=(0, 2)), SEQ_LEN))  # along y
        pz = norm1d(resize_1d(vol.mean(axis=(0, 1)), SEQ_LEN))  # along z
        return np.stack([px, py, pz], axis=0)   # (3, SEQ_LEN)

    else:
        raise ValueError(f"Unknown variant: {variant}")

# ─── Dataset ──────────────────────────────────────────────────────────────────
class SeqDataset(Dataset):
    def __init__(self, paths, variant):
        self.paths   = paths
        self.variant = variant

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = extract_1d(self.paths[idx], self.variant)
        return torch.from_numpy(arr).float()

# ─── Untrained 1D CNN ─────────────────────────────────────────────────────────
class DepthwiseSepConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.pw(self.dw(x))

class UnCNN1D(nn.Module):
    """
    1D analog of the 3D UnCNN.
    Same 4-block structure with depthwise-separable convs,
    GroupNorm, AvgPool1d, and covariance pooling.
    in_channels: 1 (flatten) or 3 (profile)
    """
    def __init__(self, in_channels=1, seed=WEIGHT_SEED):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        self.conv1a = nn.Conv1d(in_channels, 64, 3, padding=1)
        self.norm1a = nn.GroupNorm(8, 64)
        self.conv1b = nn.Conv1d(64, 64, 3, padding=1)
        self.norm1b = nn.GroupNorm(8, 64)
        self.down1  = nn.AvgPool1d(2)

        self.conv2a = DepthwiseSepConv1d(64, 128)
        self.norm2a = nn.GroupNorm(8, 128)
        self.conv2b = DepthwiseSepConv1d(128, 128)
        self.norm2b = nn.GroupNorm(8, 128)
        self.down2  = nn.AvgPool1d(2)

        self.conv3a = DepthwiseSepConv1d(128, 256)
        self.norm3a = nn.GroupNorm(8, 256)
        self.conv3b = DepthwiseSepConv1d(256, 256)
        self.norm3b = nn.GroupNorm(8, 256)
        self.down3  = nn.AvgPool1d(2)

        self.conv4a = DepthwiseSepConv1d(256, 512)
        self.norm4a = nn.GroupNorm(8, 512)
        self.conv4b = DepthwiseSepConv1d(512, 512)
        self.norm4b = nn.GroupNorm(8, 512)
        self.down4  = nn.AvgPool1d(2)

        self.avg_pool = nn.AdaptiveAvgPool1d(4)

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
VARIANT_CHANNELS = {"1d_flatten": 1, "1d_profile": 3}

def get_or_extract_features_1d(paths, variant, split_name):
    cache_path = os.path.join(OUT_DIR, f"features_{split_name}_{variant}.npy")
    if os.path.exists(cache_path):
        print(f"  Loading cached: {cache_path}")
        return np.load(cache_path)

    in_ch = VARIANT_CHANNELS[variant]
    model = UnCNN1D(in_channels=in_ch, seed=WEIGHT_SEED).to(DEVICE)
    model.eval()

    dataset = SeqDataset(paths, variant)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS)

    print(f"  Extracting [{variant}] {split_name} ({len(paths)} scans)...")
    t0    = time.time()
    feats = []
    with torch.no_grad():
        for batch in loader:
            feats.append(model(batch.to(DEVICE)).cpu().numpy())

    feats   = np.vstack(feats)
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
    df["filepath"] = df["Image Data ID"].map(file_by_id)
    df = df.dropna(subset=["filepath"])
    df["sex_bin"] = (df["Sex"] == "M").astype(int)
    print(f"  {name}: {len(df)} samples")
    return df

train_df = load_split(TRAIN_CSV, "Train")
val_df   = load_split(VAL_CSV,   "Val  ")
test_df  = load_split(TEST_CSV,  "Test ")
tv_df    = pd.concat([train_df, val_df], ignore_index=True)

# ─── RF params ────────────────────────────────────────────────────────────────
RF_CLF = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features="sqrt", class_weight="balanced",
              random_state=42, n_jobs=-1)
RF_REG = dict(n_estimators=200, max_depth=6, min_samples_split=5,
              max_features=1.0, random_state=42, n_jobs=-1)

all_results = {}

# ─── Run variants ─────────────────────────────────────────────────────────────
for variant in ["1d_flatten", "1d_profile"]:
    print("\n" + "=" * 60)
    print(f"VARIANT: {variant.upper()}")

    X_train = get_or_extract_features_1d(train_df["filepath"].tolist(), variant, "train")
    X_val   = get_or_extract_features_1d(val_df["filepath"].tolist(),   variant, "val")
    X_test  = get_or_extract_features_1d(test_df["filepath"].tolist(),  variant, "test")

    X_tv = np.vstack([X_train, X_val])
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
print("FULL DIMENSIONALITY COMPARISON (Test set, Train+Val RF)")
print()

all_results["2d"]          = {"AD/CN BalAcc": 0.5549, "AD/CN AUC": 0.6062, "Age MAE": 5.2867, "Age r": 0.4240, "Sex BalAcc": 0.8625, "Sex AUC": 0.9291}
all_results["2.5d_multi"]  = {"AD/CN BalAcc": 0.5882, "AD/CN AUC": 0.6364, "Age MAE": 5.2905, "Age r": 0.3971, "Sex BalAcc": 0.8897, "Sex AUC": 0.9496}
all_results["2.5d_slab"]   = {"AD/CN BalAcc": 0.5652, "AD/CN AUC": 0.6099, "Age MAE": 5.3339, "Age r": 0.3866, "Sex BalAcc": 0.8606, "Sex AUC": 0.9389}
all_results["3d"]          = {"AD/CN BalAcc": 0.5755, "AD/CN AUC": 0.6217, "Age MAE": 5.1624, "Age r": 0.4347, "Sex BalAcc": 0.9219, "Sex AUC": 0.9716}

df_res = pd.DataFrame(all_results).T
df_res.index = ["1D (flatten)", "1D (profile)", "2D", "2.5D (multi)", "2.5D (slab)", "3D"]
df_res = df_res[["AD/CN BalAcc", "AD/CN AUC", "Age MAE", "Age r", "Sex BalAcc", "Sex AUC"]]
df_res = df_res.round(4)

print(df_res.to_string())

save_path = os.path.join(OUT_DIR, "results_full_dimensionality.csv")
df_res.to_csv(save_path)
print(f"\nSaved to: {save_path}")
print("\nDone.")