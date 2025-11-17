#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
User-based K-core filter for interaction CSV.

Removes users with too few job interactions (< K jobs with label=1).

Default:
- k = 5 (minimum number of different jobs user must interact with)
- input = ./results_pref/label_pref_no_text_onehotenc.csv

CSV must contain columns: job_id, user_id, label, and feature columns.

Outputs:
- <input_filename>_exactly_K.csv : users with exactly K interactions
- <input_filename>_k_or_more.csv : users with K or more interactions (includes exactly K)
"""

import argparse
import os
import sys
from typing import Tuple

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser(description="Apply K-core filtering on users based on job interactions.")
    ap.add_argument("--input", required=True,
                    help="Input CSV path")
    ap.add_argument("--k", type=int, default=5,
                    help="Minimum threshold: users must interact with >= K different jobs (default: 5)")
    ap.add_argument("--drop_na_key", action="store_true",
                    help="Drop rows where user_id is NA before counting")
    return ap.parse_args()


def safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[ERROR] Input file does not exist: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"[ERROR] Failed to read CSV: {e}", file=sys.stderr)
        sys.exit(1)
    return df


def ensure_columns(df: pd.DataFrame):
    required = {"user_id", "job_id", "label"}
    missing = required - set(df.columns)
    if missing:
        print(f"[ERROR] Missing required columns: {missing}", file=sys.stderr)
        sys.exit(1)


def kcore_filter(df: pd.DataFrame, k: int, drop_na_key: bool) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    if drop_na_key:
        before = len(df)
        df = df.dropna(subset=["user_id"])
        print(f"[Info] Dropped rows with NA in user_id: {before - len(df)}")

    actual_interactions = df[df['label'] == 1]
    interaction_counts = actual_interactions.groupby("user_id")["job_id"].nunique()
    all_users = df['user_id'].unique()
    interaction_counts = interaction_counts.reindex(all_users, fill_value=0)

    print(f"[DEBUG] Total users: {len(all_users)}")
    print(f"[DEBUG] Users with at least 1 interaction: {(interaction_counts > 0).sum()}")
    print(f"[DEBUG] Users with 0 interactions: {(interaction_counts == 0).sum()}")

    total_counts = df["user_id"].value_counts(dropna=False)

    keep_users = interaction_counts[interaction_counts >= k].index
    filtered = df[df["user_id"].isin(keep_users)].copy()

    # Verification: ensure all users have >= k interactions
    filtered_counts = filtered[filtered['label'] == 1].groupby('user_id')['job_id'].nunique()
    if (filtered_counts < k).any():
        print("[ERROR] Some users in filtered dataset have fewer than K interactions!", file=sys.stderr)
        bad_users = filtered_counts[filtered_counts < k].index.tolist()
        print(f"[DEBUG] Users with <{k} interactions: {bad_users}")
        sys.exit(1)
    else:
        print(f"[OK] All users in filtered dataset have >= {k} interactions.")

    return filtered, interaction_counts, total_counts


def print_report(df: pd.DataFrame, filtered: pd.DataFrame, k: int, 
                 interaction_counts: pd.Series, total_counts: pd.Series):
    def uniq(col):
        return df[col].nunique(dropna=True) if col in df.columns else "N/A"

    print("\n" + "="*60)
    print(f"USER K-CORE FILTER (K={k})")
    print("="*60)
    print(f"Filter column: user_id")
    print(f"Minimum threshold K: {k}")
    print("-"*60)

    # Original data
    print("\nORIGINAL DATA:")
    print(f"  Total rows: {len(df):,}")
    print(f"  Unique user_ids: {uniq('user_id'):,}")
    print(f"  Unique job_ids: {uniq('job_id'):,}")

    orig_pos = (df["label"] == 1).sum()
    orig_neg = (df["label"] == 0).sum()
    print(f"  Positive labels: {orig_pos:,} ({orig_pos/len(df)*100:.1f}%)")
    print(f"  Negative labels: {orig_neg:,} ({orig_neg/len(df)*100:.1f}%)")

    # Distribution analysis
    kept_counts = interaction_counts[interaction_counts >= k]
    removed_counts = interaction_counts[interaction_counts < k]
    print(f"\nUSER INTERACTION DISTRIBUTION:")
    print(f"  Users with <{k} interactions: {len(removed_counts):,}")
    print(f"  Users with >= {k} interactions: {len(kept_counts):,}")

    # Filtered data interaction split
    interactions_per_user = filtered[filtered['label'] == 1].groupby('user_id')['job_id'].nunique()
    exactly_k_users = (interactions_per_user == k).sum()
    k_or_more_users = (interactions_per_user >= k).sum()
    print("\nUSER SPLIT BY INTERACTIONS:")
    print(f"  Users with EXACTLY {k} interactions: {exactly_k_users}")
    print(f"  Users with >= {k} interactions: {k_or_more_users}")


def main():
    args = parse_args()
    df = safe_read_csv(args.input)
    ensure_columns(df)

    filtered, interaction_counts, total_counts = kcore_filter(df, args.k, args.drop_na_key)
    print_report(df, filtered, args.k, interaction_counts, total_counts)

    # Split datasets by number of interactions
    interactions_per_user = filtered[filtered['label'] == 1].groupby('user_id')['job_id'].nunique()
    exactly_k_users = interactions_per_user[interactions_per_user == args.k].index
    k_or_more_users = interactions_per_user[interactions_per_user >= args.k].index

    filtered_exactly_k = filtered[filtered['user_id'].isin(exactly_k_users)]
    filtered_k_or_more = filtered[filtered['user_id'].isin(k_or_more_users)]

    # Generate output filenames based on input
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    out_exactly_k = f"{base_name}_exactly_{args.k}.csv"
    out_k_or_more = f"{base_name}_k_or_more.csv"

    filtered_exactly_k.to_csv(out_exactly_k, index=False)
    print(f"[OK] Saved dataset with EXACTLY {args.k} interactions to: {out_exactly_k}")

    filtered_k_or_more.to_csv(out_k_or_more, index=False)
    print(f"[OK] Saved dataset with >= {args.k} interactions to: {out_k_or_more}")


if __name__ == "__main__":
    main()
