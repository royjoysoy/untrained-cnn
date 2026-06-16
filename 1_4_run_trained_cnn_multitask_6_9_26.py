"""
1_4_run_trained_cnn_multitask_6_9_26.py
=========================================
Multi-task Trained CNN for all dimensionalities (1D, 2D, 2.5D, 3D).

Same architecture as Untrained CNN but WITH backpropagation.
Trained end-to-end on ADNI train set, validated on val set.
Evaluated on test set — same split as all untrained experiments.

Tasks (simultaneous):
  - AD vs CN classification  (CE loss, MCI excluded from loss)
  - Age regression            (MSE loss)
  - Sex classification        (CE loss)

Dimensions:
  - 1D flatten, 1D profile
  - 2D
  - 2.5D multi, 2.5D slab
  - 3D

Training:
  - Adam optimizer, lr=1e-4
  - Early stopping on val loss (patience=10)
  - Max 50 epochs
  - Loss = CE_adcn + 0.01*MSE_age + CE_sex
    (age scaled down because MAE ~5 >> classification loss ~0.5)

References:
  - Same architecture as uncnn.py: https://github.com/epics-lab/untrained-cnn
  - Multi-task learning: Caruana (1997) Multitask Learning. Machine Learning.
"""

import os
import re
import time
import copy
import numpy as np
import pandas as pd
import nibabel as nib
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score

# ─── Paths ────────────────────────────────────────────────────────────────────
IMG_DIR   = "/home/ads_sry/royseo/ADNI-raw-4508images-A100"
TRAIN_CSV = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/train_label.csv"
VAL_CSV   = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/val_label.csv"
TEST_CSV  = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"
TAB_CSV   = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
OUT_DIR   = "/home/ads_sry/royseo/untrained-cnn-project/results"
CKPT_DIR  = "/home/ads_sry/royseo/untrained-cnn-project/checkpoints"

# ─── Hyperparameters ──────────────────────────────────────────────────────────
SLICE_SIZE  = (128, 128)
SEQ_LEN     = 512
SLAB_HALF   = 4
BATCH_SIZE  = 16
NUM_WORKERS = 4
LR          = 1e-4
MAX_EPOCHS  = 50
PATIENCE    = 10
AGE_SCALE   = 0.01     # scale age MSE loss to match classification scale
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR,  exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# ─── Preprocessing (same as untrained scripts) ────────────────────────────────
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

def norm(x):
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + 1e-8)

def resize_slice(sl, target=SLICE_SIZE):
    zoom = [target[0]/sl.shape[0], target[1]/sl.shape[1]]
    return ndi.zoom(sl, zoom, order=1)

def resize_1d(seq, target=SEQ_LEN):
    x_old = np.linspace(0, 1, len(seq))
    x_new = np.linspace(0, 1, target)
    return np.interp(x_new, x_old, seq)

def get_input(path, variant):
    """Returns numpy array (C, ...) for given variant."""
    vol = robust_scale(load_volume(path))
    sx, sy, sz = vol.shape
    cx, cy, cz = sx//2, sy//2, sz//2

    if variant == "1d_flatten":
        small = ndi.zoom(vol, [32/sx, 32/sy, 32/sz], order=1)
        seq   = norm(resize_1d(small.flatten()))
        return seq[np.newaxis, :]

    elif variant == "1d_profile":
        px = norm(resize_1d(vol.mean(axis=(1,2))))
        py = norm(resize_1d(vol.mean(axis=(0,2))))
        pz = norm(resize_1d(vol.mean(axis=(0,1))))
        return np.stack([px, py, pz], axis=0)

    elif variant == "2d":
        sl = norm(resize_slice(vol[:, :, cz]))
        return sl[np.newaxis, :, :]

    elif variant == "2.5d_multi":
        axial    = norm(resize_slice(vol[:, :, cz]))
        coronal  = norm(resize_slice(vol[:, cy, :]))
        sagittal = norm(resize_slice(vol[cx, :, :]))
        return np.stack([axial, coronal, sagittal], axis=0)

    elif variant == "2.5d_slab":
        slices = []
        for i in range(cz - SLAB_HALF, cz + SLAB_HALF + 1):
            i = max(0, min(i, sz-1))
            slices.append(norm(resize_slice(vol[:, :, i])))
        return np.stack(slices, axis=0)

    elif variant == "3d":
        target = (91, 109, 91)
        zoom   = [target[k]/vol.shape[k] for k in range(3)]
        v      = ndi.zoom(vol, zoom, order=1)
        return norm(v)[np.newaxis, :, :, :]

    else:
        raise ValueError(f"Unknown variant: {variant}")

# ─── Dataset ──────────────────────────────────────────────────────────────────
class ADNIDataset(Dataset):
    def __init__(self, df, variant):
        self.df      = df.reset_index(drop=True)
        self.variant = variant

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        x    = torch.from_numpy(get_input(row["filepath"], self.variant)).float()
        dx2  = int(row["DX2"])
        age  = float(row["Age"])
        sex  = int(row["sex_bin"])
        return x, dx2, age, sex

# ─── Building blocks ──────────────────────────────────────────────────────────
class DSConv1d(nn.Module):
    def __init__(self, i, o, k=3, p=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(i,i,k,padding=p,groups=i), nn.Conv1d(i,o,1))
    def forward(self, x): return self.net(x)

class DSConv2d(nn.Module):
    def __init__(self, i, o, k=3, p=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(i,i,k,padding=p,groups=i), nn.Conv2d(i,o,1))
    def forward(self, x): return self.net(x)

class DSConv3d(nn.Module):
    def __init__(self, i, o, k=3, p=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(i,i,k,padding=p,groups=i), nn.Conv3d(i,o,1))
    def forward(self, x): return self.net(x)

def make_block_1d(in_ch, out_ch, first=False):
    conv_a = nn.Conv1d(in_ch, out_ch, 3, padding=1) if first else DSConv1d(in_ch, out_ch)
    return nn.Sequential(
        conv_a, nn.GroupNorm(8, out_ch), nn.ReLU(),
        DSConv1d(out_ch, out_ch), nn.GroupNorm(8, out_ch), nn.ReLU(),
        nn.AvgPool1d(2)
    )

def make_block_2d(in_ch, out_ch, first=False):
    conv_a = nn.Conv2d(in_ch, out_ch, 3, padding=1) if first else DSConv2d(in_ch, out_ch)
    return nn.Sequential(
        conv_a, nn.GroupNorm(8, out_ch), nn.ReLU(),
        DSConv2d(out_ch, out_ch), nn.GroupNorm(8, out_ch), nn.ReLU(),
        nn.AvgPool2d(2)
    )

def make_block_3d(in_ch, out_ch, first=False):
    conv_a = nn.Conv3d(in_ch, out_ch, 3, padding=1) if first else DSConv3d(in_ch, out_ch)
    return nn.Sequential(
        conv_a, nn.GroupNorm(8, out_ch), nn.ReLU(),
        DSConv3d(out_ch, out_ch), nn.GroupNorm(8, out_ch), nn.ReLU(),
        nn.AvgPool3d(2)
    )

# ─── Multi-task CNN ───────────────────────────────────────────────────────────
class MultiTaskCNN(nn.Module):
    """
    Same 4-block hierarchy as UnCNN but with:
    - Learnable weights (backprop enabled)
    - Global average pooling (simpler than cov pooling for end-to-end training)
    - Three output heads: AD/CN (2), Age (1), Sex (2)
    """
    def __init__(self, in_channels, dim):
        super().__init__()
        self.dim = dim  # '1d', '2d', '3d'

        if dim == "1d":
            self.encoder = nn.Sequential(
                make_block_1d(in_channels, 64,  first=True),
                make_block_1d(64,  128),
                make_block_1d(128, 256),
                make_block_1d(256, 512),
                nn.AdaptiveAvgPool1d(1),
            )
        elif dim == "2d":
            self.encoder = nn.Sequential(
                make_block_2d(in_channels, 64,  first=True),
                make_block_2d(64,  128),
                make_block_2d(128, 256),
                make_block_2d(256, 512),
                nn.AdaptiveAvgPool2d(1),
            )
        elif dim == "3d":
            self.encoder = nn.Sequential(
                make_block_3d(in_channels, 64,  first=True),
                make_block_3d(64,  128),
                make_block_3d(128, 256),
                make_block_3d(256, 512),
                nn.AdaptiveAvgPool3d(1),
            )

        self.head_adcn = nn.Linear(512, 2)
        self.head_age  = nn.Linear(512, 1)
        self.head_sex  = nn.Linear(512, 2)

    def forward(self, x):
        feat = self.encoder(x).view(x.size(0), -1)
        return self.head_adcn(feat), self.head_age(feat).squeeze(1), self.head_sex(feat)

# ─── Variant config ───────────────────────────────────────────────────────────
VARIANT_CONFIG = {
    "1d_flatten":  {"in_ch": 1, "dim": "1d"},
    "1d_profile":  {"in_ch": 3, "dim": "1d"},
    "2d":          {"in_ch": 1, "dim": "2d"},
    "2.5d_multi":  {"in_ch": 3, "dim": "2d"},
    "2.5d_slab":   {"in_ch": 9, "dim": "2d"},
    "3d":          {"in_ch": 1, "dim": "3d"},
}

# ─── Data loading ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading splits")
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

# Age normalization stats (fit on train only)
age_mean = float(train_df["Age"].mean())
age_std  = float(train_df["Age"].std()) + 1e-8

# ─── Training loop ────────────────────────────────────────────────────────────
def train_variant(variant):
    cfg    = VARIANT_CONFIG[variant]
    model  = MultiTaskCNN(cfg["in_ch"], cfg["dim"]).to(DEVICE)
    optim  = torch.optim.Adam(model.parameters(), lr=LR)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=5, factor=0.5)

    tr_ds  = ADNIDataset(train_df, variant)
    va_ds  = ADNIDataset(val_df,   variant)
    tr_ld  = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=NUM_WORKERS, pin_memory=True)
    va_ld  = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

    best_val_loss = float("inf")
    best_state    = None
    no_improve    = 0

    print(f"\n  Training {variant} | device={DEVICE}")
    for epoch in range(1, MAX_EPOCHS + 1):
        # ── Train ──
        model.train()
        tr_loss = 0.0
        for x, dx2, age, sex in tr_ld:
            x   = x.to(DEVICE)
            age = ((age.float() - age_mean) / age_std).to(DEVICE)
            sex = sex.to(DEVICE)

            # AD/CN loss: only CN(0) and AD(2), skip MCI(1)
            adcn_mask = (dx2 != 1)
            dx2_bin   = (dx2[adcn_mask] == 2).long().to(DEVICE)

            out_adcn, out_age, out_sex = model(x)

            loss_adcn = F.cross_entropy(out_adcn[adcn_mask], dx2_bin) if adcn_mask.sum() > 0 else torch.tensor(0.0).to(DEVICE)
            loss_age  = F.mse_loss(out_age, age)
            loss_sex  = F.cross_entropy(out_sex, sex)
            loss      = loss_adcn + AGE_SCALE * loss_age + loss_sex

            optim.zero_grad()
            loss.backward()
            optim.step()
            tr_loss += loss.item()

        # ── Validate ──
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x, dx2, age, sex in va_ld:
                x   = x.to(DEVICE)
                age = ((age.float() - age_mean) / age_std).to(DEVICE)
                sex = sex.to(DEVICE)

                adcn_mask = (dx2 != 1)
                dx2_bin   = (dx2[adcn_mask] == 2).long().to(DEVICE)

                out_adcn, out_age, out_sex = model(x)

                loss_adcn = F.cross_entropy(out_adcn[adcn_mask], dx2_bin) if adcn_mask.sum() > 0 else torch.tensor(0.0).to(DEVICE)
                loss_age  = F.mse_loss(out_age, age)
                loss_sex  = F.cross_entropy(out_sex, sex)
                va_loss  += (loss_adcn + AGE_SCALE * loss_age + loss_sex).item()

        tr_loss /= len(tr_ld)
        va_loss /= len(va_ld)
        sched.step(va_loss)

        print(f"  Epoch {epoch:02d}/{MAX_EPOCHS} | train={tr_loss:.4f} val={va_loss:.4f}", end="")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state    = copy.deepcopy(model.state_dict())
            no_improve    = 0
            print(" ✓ best")
        else:
            no_improve += 1
            print(f" (no improve {no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Save best checkpoint
    ckpt_path = os.path.join(CKPT_DIR, f"trained_{variant}.pt")
    torch.save(best_state, ckpt_path)
    model.load_state_dict(best_state)
    return model

# ─── Evaluation ───────────────────────────────────────────────────────────────
def evaluate(model, variant):
    te_ds = ADNIDataset(test_df, variant)
    te_ld = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=NUM_WORKERS, pin_memory=True)

    all_dx2, all_age, all_sex = [], [], []
    pred_adcn, prob_adcn      = [], []
    pred_age                  = []
    pred_sex, prob_sex        = [], []

    model.eval()
    with torch.no_grad():
        for x, dx2, age, sex in te_ld:
            out_adcn, out_age, out_sex = model(x.to(DEVICE))

            all_dx2.extend(dx2.numpy())
            all_age.extend(age.numpy())
            all_sex.extend(sex.numpy())

            pred_adcn.extend(out_adcn.argmax(1).cpu().numpy())
            prob_adcn.extend(F.softmax(out_adcn, dim=1)[:,1].cpu().numpy())

            # denormalize age
            pred_age.extend((out_age.cpu().numpy() * age_std + age_mean))

            pred_sex.extend(out_sex.argmax(1).cpu().numpy())
            prob_sex.extend(F.softmax(out_sex, dim=1)[:,1].cpu().numpy())

    all_dx2 = np.array(all_dx2)
    all_age = np.array(all_age)
    all_sex = np.array(all_sex)

    # AD vs CN only
    mask = (all_dx2 != 1)
    dx2_bin = (all_dx2[mask] == 2).astype(int)
    adcn_bal = balanced_accuracy_score(dx2_bin, np.array(pred_adcn)[mask])
    adcn_auc = roc_auc_score(dx2_bin, np.array(prob_adcn)[mask])

    # Age
    age_mae  = mean_absolute_error(all_age, pred_age)
    age_corr = np.corrcoef(all_age, pred_age)[0, 1]

    # Sex
    sex_bal  = balanced_accuracy_score(all_sex, pred_sex)
    sex_auc  = roc_auc_score(all_sex, prob_sex)

    print(f"  AD vs CN  | BalAcc: {adcn_bal:.4f} | AUC: {adcn_auc:.4f}")
    print(f"  Age       | MAE: {age_mae:.4f}   | r: {age_corr:.4f}")
    print(f"  Sex       | BalAcc: {sex_bal:.4f} | AUC: {sex_auc:.4f}")

    return {
        "AD/CN BalAcc": adcn_bal, "AD/CN AUC": adcn_auc,
        "Age MAE": age_mae,       "Age r": age_corr,
        "Sex BalAcc": sex_bal,    "Sex AUC": sex_auc,
    }

# ─── Main loop ────────────────────────────────────────────────────────────────
all_results = {}

for variant in ["1d_flatten", "1d_profile", "2d", "2.5d_multi", "2.5d_slab", "3d"]:
    print("\n" + "=" * 60)
    print(f"VARIANT: {variant.upper()}")
    t0    = time.time()
    model = train_variant(variant)
    print(f"  Training done in {(time.time()-t0)/60:.1f} min")
    print(f"  Evaluating on test set...")
    all_results[variant] = evaluate(model, variant)

# ─── Final comparison table ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TRAINED CNN — FULL DIMENSIONALITY COMPARISON (Test set)")
print()

df_trained = pd.DataFrame(all_results).T
df_trained.index = ["1D (flatten)", "1D (profile)", "2D",
                    "2.5D (multi)", "2.5D (slab)", "3D"]
df_trained = df_trained.round(4)
print(df_trained.to_string())

# Compare with untrained
print("\n" + "=" * 60)
print("UNTRAINED vs TRAINED — 3D only")
untrained_3d = {"AD/CN BalAcc": 0.5755, "AD/CN AUC": 0.6217,
                "Age MAE": 5.1624,       "Age r": 0.4347,
                "Sex BalAcc": 0.9219,    "Sex AUC": 0.9716}
trained_3d   = all_results["3d"]
print(f"{'':20s} {'Untrained':>12} {'Trained':>12} {'Δ':>10}")
for k in untrained_3d:
    u = untrained_3d[k]; t = trained_3d[k]
    delta = t - u if "MAE" not in k else u - t
    print(f"  {k:18s} {u:12.4f} {t:12.4f} {delta:+10.4f}")

save_path = os.path.join(OUT_DIR, "results_trained_cnn_multitask.csv")
df_trained.to_csv(save_path)
print(f"\nSaved to: {save_path}")
print("\nDone.")