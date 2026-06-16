"""
run_uncnn_adni.py
=================
Untrained 3D CNN feature extraction + downstream evaluation on ADNI.

Tasks:
  1. AD vs CN classification  (DX2: 0=CN, 2=AD, MCI excluded)
  2. Age regression           (all subjects)
  3. Sex classification       (all subjects)

Usage:
  python run_uncnn_adni.py

Paths (edit if needed):
  IMG_DIR   : folder with raw .nii files
  TRAIN_CSV : pre-defined train split
  VAL_CSV   : pre-defined val split
  TEST_CSV  : pre-defined test split
  TAB_CSV   : tabular CSV with Age/Sex columns
  OUT_DIR   : where results + features are saved

References:
  - uncnn.py: https://github.com/epics-lab/untrained-cnn
  - Saxe et al. (2011) On Random Weights and Unsupervised Feature Learning. ICML.
  - Zhong & Andreas (2024) Algorithmic Capabilities of Random Transformers. NeurIPS.
"""

import os
import re
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (balanced_accuracy_score, mean_absolute_error,
                             roc_auc_score, classification_report)
from sklearn.preprocessing import LabelEncoder
import sys

# ─── Paths ────────────────────────────────────────────────────────────────────
IMG_DIR   = "/home/ads_sry/royseo/ADNI-raw-4508images-A100"
TRAIN_CSV = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/train_label.csv"
VAL_CSV   = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/val_label.csv"
TEST_CSV  = "/data1/ads_jbg/ADSLab_Projects/NeuroImage/label/test_label.csv"
TAB_CSV   = "/home/ads_sry/royseo/ADNI-raw-tabular-A100/ADNI-raw-4508tabular-A100.csv"
OUT_DIR   = "/home/ads_sry/royseo/untrained-cnn-project/results"

# ─── Add uncnn repo to path ───────────────────────────────────────────────────
REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")
sys.path.insert(0, "/home/ads_sry/royseo/untrained-cnn-project/untrained-cnn")
from uncnn import extract_features

os.makedirs(OUT_DIR, exist_ok=True)

# ─── 1. Build Image ID → file path mapping ────────────────────────────────────
print("=" * 60)
print("Step 1: Building Image ID → file path mapping")
file_by_id = {}
for f in os.listdir(IMG_DIR):
    m = re.search(r"_I(\d+)\.nii", f)
    if m:
        file_by_id[int(m.group(1))] = os.path.join(IMG_DIR, f)
print(f"  Found {len(file_by_id)} files with Image ID")

# ─── 2. Load splits + join Age/Sex ────────────────────────────────────────────
print("\nStep 2: Loading splits and joining Age/Sex")
tab = pd.read_csv(TAB_CSV)

def load_split(csv_path, split_name):
    df = pd.read_csv(csv_path)
    df = df.merge(tab[["Image Data ID", "Age", "Sex"]], on="Image Data ID", how="left")
    df["filepath"] = df["Image Data ID"].map(file_by_id)
    missing = df["filepath"].isna().sum()
    if missing > 0:
        print(f"  WARNING: {missing} files not found in {split_name}, dropping")
        df = df.dropna(subset=["filepath"])
    df["sex_bin"] = (df["Sex"] == "M").astype(int)   # M=1, F=0
    print(f"  {split_name}: {len(df)} samples | "
          f"CN={( df['DX2']==0).sum()} MCI={(df['DX2']==1).sum()} AD={(df['DX2']==2).sum()} | "
          f"Age {df['Age'].min():.0f}-{df['Age'].max():.0f} | "
          f"M={df['sex_bin'].sum()} F={(df['sex_bin']==0).sum()}")
    return df

train_df = load_split(TRAIN_CSV, "Train")
val_df   = load_split(VAL_CSV,   "Val  ")
test_df  = load_split(TEST_CSV,  "Test ")

# ─── 3. Feature extraction ────────────────────────────────────────────────────
def get_or_extract_features(df, split_name, config="robust"):
    cache_path = os.path.join(OUT_DIR, f"features_{split_name}_{config}.npy")
    if os.path.exists(cache_path):
        print(f"  Loading cached features: {cache_path}")
        return np.load(cache_path)
    print(f"  Extracting features for {split_name} ({len(df)} scans)...")
    t0 = time.time()
    feats = extract_features(
        df["filepath"].tolist(),
        config=config,
        batch_size=16,
        num_workers=4,
        device="cuda"
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed/60:.1f} min → shape {feats.shape}")
    np.save(cache_path, feats)
    return feats

print("\nStep 3: Feature extraction (config=robust)")
X_train = get_or_extract_features(train_df, "train")
X_val   = get_or_extract_features(val_df,   "val")
X_test  = get_or_extract_features(test_df,  "test")

# z-score normalization (fit on train only)
mean = X_train.mean(axis=0)
std  = X_train.std(axis=0) + 1e-8
X_train_z = (X_train - mean) / std
X_val_z   = (X_val   - mean) / std
X_test_z  = (X_test  - mean) / std

# ─── 4. Random Forest helper ──────────────────────────────────────────────────
RF_CLF_PARAMS = dict(n_estimators=200, max_depth=6, min_samples_split=5,
                     max_features="sqrt", class_weight="balanced",
                     random_state=42, n_jobs=-1)
RF_REG_PARAMS = dict(n_estimators=200, max_depth=6, min_samples_split=5,
                     max_features=1.0, random_state=42, n_jobs=-1)

results = {}

# ─── 5. Task A: AD vs CN classification ───────────────────────────────────────
print("\n" + "=" * 60)
print("Task A: AD vs CN classification (MCI excluded)")

def ad_cn_split(df, X):
    mask = df["DX2"].isin([0, 2])
    return df[mask].reset_index(drop=True), X[mask]

tr_adc, X_tr_adc = ad_cn_split(train_df, X_train_z)
va_adc, X_va_adc = ad_cn_split(val_df,   X_val_z)
te_adc, X_te_adc = ad_cn_split(test_df,  X_test_z)

print(f"  Train: CN={( tr_adc['DX2']==0).sum()} AD={(tr_adc['DX2']==2).sum()}")
print(f"  Val:   CN={( va_adc['DX2']==0).sum()} AD={(va_adc['DX2']==2).sum()}")
print(f"  Test:  CN={( te_adc['DX2']==0).sum()} AD={(te_adc['DX2']==2).sum()}")

clf_ad = RandomForestClassifier(**RF_CLF_PARAMS)
clf_ad.fit(X_tr_adc, tr_adc["DX2"])

for name, df_s, X_s in [("Val", va_adc, X_va_adc), ("Test", te_adc, X_te_adc)]:
    preds = clf_ad.predict(X_s)
    proba = clf_ad.predict_proba(X_s)[:, 1]
    bal_acc = balanced_accuracy_score(df_s["DX2"], preds)
    auc     = roc_auc_score(df_s["DX2"], proba)
    print(f"\n  [{name}] Balanced Acc: {bal_acc:.4f} | AUC: {auc:.4f}")
    print(classification_report(df_s["DX2"], preds, target_names=["CN","AD"]))
    results[f"AD_vs_CN_{name}_BalAcc"] = bal_acc
    results[f"AD_vs_CN_{name}_AUC"]    = auc

# ─── 6. Task B: Age regression ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Task B: Age regression (all subjects)")

reg_age = RandomForestRegressor(**RF_REG_PARAMS)
reg_age.fit(X_train_z, train_df["Age"])

for name, df_s, X_s in [("Val", val_df, X_val_z), ("Test", test_df, X_test_z)]:
    preds = reg_age.predict(X_s)
    mae   = mean_absolute_error(df_s["Age"], preds)
    corr  = np.corrcoef(df_s["Age"], preds)[0, 1]
    print(f"  [{name}] MAE: {mae:.3f} years | Pearson r: {corr:.3f}")
    results[f"Age_{name}_MAE"]  = mae
    results[f"Age_{name}_Corr"] = corr

# ─── 7. Task C: Sex classification ────────────────────────────────────────────
print("\n" + "=" * 60)
print("Task C: Sex classification (M=1, F=0)")

clf_sex = RandomForestClassifier(**RF_CLF_PARAMS)
clf_sex.fit(X_train_z, train_df["sex_bin"])

for name, df_s, X_s in [("Val", val_df, X_val_z), ("Test", test_df, X_test_z)]:
    preds   = clf_sex.predict(X_s)
    proba   = clf_sex.predict_proba(X_s)[:, 1]
    bal_acc = balanced_accuracy_score(df_s["sex_bin"], preds)
    auc     = roc_auc_score(df_s["sex_bin"], proba)
    print(f"  [{name}] Balanced Acc: {bal_acc:.4f} | AUC: {auc:.4f}")
    results[f"Sex_{name}_BalAcc"] = bal_acc
    results[f"Sex_{name}_AUC"]    = auc

# ─── 8. Save results ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Summary")
results_df = pd.DataFrame([results]).T
results_df.columns = ["Value"]
results_df["Value"] = results_df["Value"].round(4)
print(results_df.to_string())

results_path = os.path.join(OUT_DIR, "results_summary.csv")
results_df.to_csv(results_path)
print(f"\nResults saved to: {results_path}")
print("Features cached in:", OUT_DIR)
print("\nDone.")