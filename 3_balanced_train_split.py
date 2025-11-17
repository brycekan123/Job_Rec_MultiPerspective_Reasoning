#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build train/valid/test splits with per-user ratio-based distribution.

Key feature: Each user's interactions are split according to train:valid:test ratios.
- Ensures every user in valid/test appears in train (for cold-start prevention)
- Users with enough interactions will appear in all 3 splits

Features:
1) Automatic feature processing: numeric kept as-is; categorical/boolean -> one-hot.
2) Per-user ratio split (default 7:1:2) ensuring user coverage in train set.
"""

import argparse
import os
import sys
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

ID_COLS = ["user_id", "job_id"]
LABEL_COL = "label"

def parse_args():
    ap = argparse.ArgumentParser(description="Construct train/valid/test with balanced user distribution.")
    ap.add_argument("--input", required=True, 
                    help="Input CSV path (required)")
    ap.add_argument("--train_ratio", type=float, default=0.7, 
                    help="Train set ratio (default: 0.7)")
    ap.add_argument("--valid_ratio", type=float, default=0.1, 
                    help="Validation set ratio (default: 0.1)")
    ap.add_argument("--test_ratio", type=float, default=0.2, 
                    help="Test set ratio (default: 0.2)")
    ap.add_argument("--seed", type=int, default=42, 
                    help="Random seed")
    return ap.parse_args()


def read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[ERROR] Input file does not exist: {path}", file=sys.stderr)
        sys.exit(1)
    return pd.read_csv(path)


def basic_checks(df: pd.DataFrame):
    missing = set(ID_COLS + [LABEL_COL]) - set(df.columns)
    if missing:
        print(f"[ERROR] Missing required columns: {missing}", file=sys.stderr)
        sys.exit(1)
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    before = len(df)
    df = df[df[LABEL_COL].isin([0, 1])].copy()
    dropped = before - len(df)
    if dropped > 0:
        print(f"[Info] Dropped {dropped} rows with label not in {{0,1}}")
    return df


def detect_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    exclude = set(ID_COLS + [LABEL_COL] + ["split", "row_id"])
    cand_cols = [c for c in df.columns if c not in exclude]
    numeric_cols, cat_cols = [], []
    for c in cand_cols:
        coerced = pd.to_numeric(df[c], errors="coerce")
        if df[c].dtype == bool:
            cat_cols.append(c)
        elif df[c].dtype == object:
            nan_ratio = coerced.isna().mean()
            if nan_ratio > 0.5:
                cat_cols.append(c)
            else:
                numeric_cols.append(c)
        else:
            if np.issubdtype(df[c].dtype, np.number):
                numeric_cols.append(c)
            else:
                cat_cols.append(c)
    print(f"[Info] Numeric feature columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"[Info] Categorical/Boolean feature columns ({len(cat_cols)}): {cat_cols}")
    return numeric_cols, cat_cols


def preprocess_features(df: pd.DataFrame, numeric_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    
    print("[Info] Processing numeric features...")
    for c in tqdm(numeric_cols, desc="Numeric features"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out[c].fillna(out[c].median())
    
    print("[Info] Processing categorical features...")
    for c in tqdm(cat_cols, desc="Categorical features"):
        out[c] = out[c].astype("string").fillna("NA")
    
    if cat_cols:
        print("[Info] One-hot encoding categorical features...")
        out = pd.get_dummies(out, columns=cat_cols, prefix=cat_cols, dtype=np.int8)
    
    return out


def balanced_user_split(df: pd.DataFrame, train_ratio: float, valid_ratio: float, test_ratio: float, seed: int):
    """
    Split interactions ensuring:
    - Each user appears in train at least once
    - Respect overall train/valid/test ratios per user
    """
    rng = np.random.default_rng(seed)

    train_list, valid_list, test_list = [], [], []

    users = df['user_id'].unique()
    
    for user in tqdm(users, desc="Splitting users"):
        user_df = df[df['user_id'] == user].sample(frac=1.0, random_state=seed)  # shuffle user rows
        n = len(user_df)

        # Compute counts per split
        n_train = max(1, int(round(n * train_ratio)))  # always at least 1 in train
        n_valid = int(round(n * valid_ratio))
        n_test = n - n_train - n_valid

        # Adjust in case rounding messed up
        if n_test < 0:
            n_test = 0
            n_valid = n - n_train

        # Assign rows
        train_list.append(user_df.iloc[:n_train])
        valid_list.append(user_df.iloc[n_train:n_train+n_valid])
        test_list.append(user_df.iloc[n_train+n_valid:])

    # Concatenate and shuffle final splits
    train_df = pd.concat(train_list, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    valid_df = pd.concat(valid_list, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = pd.concat(test_list, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return train_df, valid_df, test_df


def print_summary(df: pd.DataFrame, name: str):
    total = len(df)
    if total == 0:
        print(f"[{name}] size=0")
        return
    pos = int((df[LABEL_COL] == 1).sum())
    neg = int((df[LABEL_COL] == 0).sum())
    print(f"[{name}] Samples: {total:,} | label=1: {pos:,} ({pos/total*100:.2f}%) | label=0: {neg:,} ({neg/total*100:.2f}%)")
    print(f"        Unique users: {df['user_id'].nunique():,} | Unique jobs: {df['job_id'].nunique():,}")


def analyze_user_distribution(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame):
    """Analyze how users are distributed across splits."""
    print("\n" + "="*60)
    print("USER DISTRIBUTION ANALYSIS")
    print("="*60)
    
    train_users = set(train_df.user_id)
    valid_users = set(valid_df.user_id)
    test_users = set(test_df.user_id)
    
    all_users = train_users | valid_users | test_users
    
    # Users appearing in each split
    print(f"\nTotal unique users across all splits: {len(all_users):,}")
    print(f"  Users in train only: {len(train_users - valid_users - test_users):,}")
    print(f"  Users in valid only: {len(valid_users - train_users - test_users):,}")
    print(f"  Users in test only: {len(test_users - train_users - valid_users):,}")
    print(f"  Users in train ∩ valid: {len(train_users & valid_users):,}")
    print(f"  Users in train ∩ test: {len(train_users & test_users):,}")
    print(f"  Users in valid ∩ test: {len(valid_users & test_users):,}")
    print(f"  Users in all 3 splits: {len(train_users & valid_users & test_users):,}")
    
    # Detailed per-user distribution
    user_split_counts = {}
    for user in all_users:
        train_count = len(train_df[train_df.user_id == user])
        valid_count = len(valid_df[valid_df.user_id == user])
        test_count = len(test_df[test_df.user_id == user])
        user_split_counts[user] = (train_count, valid_count, test_count)
    
    # Sample some users to show distribution
    print("\n" + "-"*60)
    print("SAMPLE USER DISTRIBUTIONS (first 10 users):")
    print("-"*60)
    print(f"{'User ID':<10} {'Train':<8} {'Valid':<8} {'Test':<8} {'Total':<8}")
    print("-"*60)
    for i, (user, (tr, va, te)) in enumerate(list(user_split_counts.items())[:10]):
        total = tr + va + te
        print(f"{user:<10} {tr:<8} {va:<8} {te:<8} {total:<8}")
    
    # Statistics on balance
    print("\n" + "-"*60)
    print("BALANCE STATISTICS:")
    print("-"*60)
    
    train_counts = [counts[0] for counts in user_split_counts.values()]
    valid_counts = [counts[1] for counts in user_split_counts.values()]
    test_counts = [counts[2] for counts in user_split_counts.values()]
    
    print(f"Average interactions per user in train: {np.mean(train_counts):.2f}")
    print(f"Average interactions per user in valid: {np.mean(valid_counts):.2f}")
    print(f"Average interactions per user in test: {np.mean(test_counts):.2f}")
    
    # Check balance ratio
    users_in_all_3 = len(train_users & valid_users & test_users)
    if users_in_all_3 > 0:
        balanced_users = sum(1 for counts in user_split_counts.values() 
                           if counts[0] > 0 and counts[1] > 0 and counts[2] > 0)
        print(f"\nUsers appearing in all 3 splits: {balanced_users:,} ({balanced_users/len(all_users)*100:.1f}%)")
    
    print("="*60)


def main():
    args = parse_args()
    outdir = "./split_data_k_or_more"
    os.makedirs(outdir, exist_ok=True)
    
    print("="*60)
    print("PER-USER RATIO SPLIT (TRAIN/VALID/TEST)")
    print("="*60)
    print(f"Input: {args.input}")
    print(f"Output directory: {outdir}")
    print(f"Train ratio: {args.train_ratio}")
    print(f"Valid ratio: {args.valid_ratio}")
    print(f"Test ratio: {args.test_ratio}")
    print(f"Random seed: {args.seed}")
    print("="*60 + "\n")
    
    # Read and prepare data
    df_raw = read_csv(args.input)
    print(f"[Info] Loaded {len(df_raw):,} rows from input file")
    
    df_raw = basic_checks(df_raw)
    
    numeric_cols, cat_cols = detect_feature_columns(df_raw)
    df_feat = preprocess_features(df_raw, numeric_cols, cat_cols)
    
    feature_cols = [c for c in df_feat.columns if c not in (ID_COLS + [LABEL_COL])]
    df_model = df_feat.loc[:, ID_COLS + [LABEL_COL] + feature_cols].copy()
    df_model = df_model.loc[:, ~df_model.columns.duplicated()]
    
    print(f"\n[Info] Final feature count: {len(feature_cols)}")
    print(f"[Info] Total columns in model data: {len(df_model.columns)}")
    
    # Perform per-user ratio split
    print("\n" + "="*60)
    print("PERFORMING PER-USER RATIO SPLIT")
    print("="*60)
    train_df, valid_df, test_df = balanced_user_split(df_model, args.train_ratio, args.valid_ratio, args.test_ratio, args.seed)
    
    # Analyze distribution
    analyze_user_distribution(train_df, valid_df, test_df)
    
    # Print summaries
    total = len(df_model)
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print(f"Total samples: {total:,} | Total users: {df_model['user_id'].nunique():,} | Total jobs: {df_model['job_id'].nunique():,}")
    print("-"*60)
    print_summary(train_df, "TRAIN")
    print_summary(valid_df, "VALID")
    print_summary(test_df, "TEST")
    print("="*60)
    
    # Verify ratios
    actual_train_ratio = len(train_df) / total
    actual_valid_ratio = len(valid_df) / total
    actual_test_ratio = len(test_df) / total
    print(f"\nActual split ratios:")
    print(f"  Train: {actual_train_ratio:.3f} (target: {args.train_ratio})")
    print(f"  Valid: {actual_valid_ratio:.3f} (target: {args.valid_ratio})")
    print(f"  Test:  {actual_test_ratio:.3f} (target: {args.test_ratio})")
    
    # Save splits
    train_path = os.path.join(outdir, "train.csv")
    valid_path = os.path.join(outdir, "valid.csv")
    test_path = os.path.join(outdir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    valid_df.to_csv(valid_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\n[OK] Successfully saved splits:")
    print(f"     Train: {train_path} ({len(train_df):,} rows)")
    print(f"     Valid: {valid_path} ({len(valid_df):,} rows)")
    print(f"     Test:  {test_path} ({len(test_df):,} rows)")


if __name__ == "__main__":
    main()