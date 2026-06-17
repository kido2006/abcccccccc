"""
03_prepare_vbd_standardized.py
==============================
Regenerate vbddataset/3 - Standardized from vbddataset/2 - Split.

Rules:
  - Fit log1p column selection and StandardScaler on X_train only.
  - Transform dev/test with the train-fitted preprocessor.
  - Never log-transform or standardize quality / quality_class.
"""

import os
import sys
import io
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UTILS_DIR = os.path.join(BASE, "notebooks")
if UTILS_DIR not in sys.path:
    sys.path.insert(0, UTILS_DIR)

from utils import make_feature_preprocessor, transform_feature_frame, print_section

VBD_DIR = os.path.join(BASE, "vbddataset")
SPLIT_DIR = os.path.join(VBD_DIR, "2 - Split")
STD_DIR = os.path.join(VBD_DIR, "3 - Standardized")

TARGET_AND_META_COLS = ["quality", "type", "quality_class"]


def load_split(dataset_name):
    dataset_dir = os.path.join(SPLIT_DIR, dataset_name)
    return (
        pd.read_csv(os.path.join(dataset_dir, "train.csv")),
        pd.read_csv(os.path.join(dataset_dir, "dev.csv")),
        pd.read_csv(os.path.join(dataset_dir, "test.csv")),
    )


def save_standardized(df_features, source_df, out_path):
    out = df_features.reset_index(drop=True)
    for col in TARGET_AND_META_COLS:
        if col in source_df.columns:
            out[col] = source_df[col].reset_index(drop=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"    Saved: {os.path.relpath(out_path, BASE)} {out.shape}")


def standardize_dataset(dataset_name):
    print_section(f"VBD STANDARDIZATION: {dataset_name}")
    train, dev, test = load_split(dataset_name)

    feature_cols = [
        col for col in train.select_dtypes(include="number").columns
        if col not in ("quality",)
    ]
    X_train = train[feature_cols].copy()
    X_dev = dev[feature_cols].copy()
    X_test = test[feature_cols].copy()

    preprocessor, info = make_feature_preprocessor(X_train, skew_threshold=1.0)
    print("  Before preprocessing:")
    print(f"    X_train: {X_train.shape} | X_dev: {X_dev.shape} | X_test: {X_test.shape}")
    print("  Skewness source: X_train only (threshold abs(skew) > 1.0)")
    print(f"  Log-transform columns: {info['log_transform_cols'] or 'None'}")
    print(f"  Standardize columns: {info['standardize_cols']}")

    preprocessor.fit(X_train)
    X_train_std = transform_feature_frame(preprocessor, X_train, feature_cols)
    X_dev_std = transform_feature_frame(preprocessor, X_dev, feature_cols)
    X_test_std = transform_feature_frame(preprocessor, X_test, feature_cols)

    print("  After preprocessing:")
    print(f"    X_train: {X_train_std.shape} | X_dev: {X_dev_std.shape} | X_test: {X_test_std.shape}")
    print(f"    Train mean max(abs): {X_train_std.mean().abs().max():.6f}")
    print(f"    Train std mean     : {X_train_std.std().mean():.6f}")

    out_dir = os.path.join(STD_DIR, dataset_name)
    save_standardized(X_train_std, train, os.path.join(out_dir, "train_standardized.csv"))
    save_standardized(X_dev_std, dev, os.path.join(out_dir, "dev_standardized.csv"))
    save_standardized(X_test_std, test, os.path.join(out_dir, "test_standardized.csv"))

    return info


def main():
    print_section("VBD TRAIN-ONLY STANDARDIZATION")
    all_info = {}
    for dataset_name in ["Red", "White", "Combined"]:
        all_info[dataset_name] = standardize_dataset(dataset_name)

    print_section("SUMMARY")
    for dataset_name, info in all_info.items():
        print(f"  {dataset_name}:")
        print(f"    Log-transform columns: {info['log_transform_cols'] or 'None'}")
        print(f"    Standardize columns: {info['standardize_cols']}")


if __name__ == "__main__":
    main()
