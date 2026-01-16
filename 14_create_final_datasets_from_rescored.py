#!/usr/bin/env python3
"""
Create Final Train/Test Datasets
=================================
From d_full_rescored.csv and split_data/, create:
- final_train.csv (like stage1a_data/train.csv)
- final_test.csv (like stage1a_data/test.csv)
- final_val.csv (like stage1a_data/val.csv)

Methodology:
1. Load positives from split_data/
2. For each user, get negatives from d_full_rescored in [10, 14)
3. Filter to users with ≥49 negatives
4. Create final datasets
"""

import pandas as pd
import numpy as np

# ========================================
# CONFIGURATION
# ========================================
D_FULL_FILE = "d_full_rescored.csv"
SPLIT_DIR = "split_data"
OUTPUT_DIR = "final_datasets"

MIN_NEGATIVES = 49  # Minimum negatives required per user

def main():
    print("=" * 100)
    print("CREATE FINAL TRAIN/TEST DATASETS")
    print("=" * 100)
    
    # ========================================
    # STEP 1: Load data
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 1: LOADING DATA")
    print("=" * 100)
    
    print(f"\n📂 Loading {D_FULL_FILE}...")
    d_full = pd.read_csv(D_FULL_FILE)
    print(f"✓ Loaded: {len(d_full):,} rows")
    
    print(f"\n📂 Loading split data...")
    train_split = pd.read_csv(f"{SPLIT_DIR}/train.csv")
    test_split = pd.read_csv(f"{SPLIT_DIR}/test.csv")
    valid_split = pd.read_csv(f"{SPLIT_DIR}/valid.csv")
    
    print(f"  Train positives: {len(train_split):,}")
    print(f"  Test positives: {len(test_split):,}")
    print(f"  Valid positives: {len(valid_split):,}")
    
    # ========================================
    # STEP 2: Get negative pool for each user
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 2: BUILDING NEGATIVE POOLS [10, 14)")
    print("=" * 100)
    
    # Get all users
    all_users = set(train_split['user_id'].unique()) | \
                set(test_split['user_id'].unique()) | \
                set(valid_split['user_id'].unique())
    
    print(f"\n📊 Total unique users: {len(all_users):,}")
    
    # Filter d_full to these users and negatives in [10, 14)
    d_full_users = d_full[d_full['user_id'].isin(all_users)]
    
    negatives_pool = d_full_users[
        (d_full_users['raw_match_score'] >= 10) &
        (d_full_users['raw_match_score'] < 14) &
        (d_full_users['label_pref'] == 0)
    ].copy()
    
    print(f"✓ Total negatives in [10, 14): {len(negatives_pool):,}")
    
    # Count per user
    user_neg_counts = negatives_pool.groupby('user_id').size().to_dict()
    
    print(f"\n📊 Negatives per user:")
    counts = list(user_neg_counts.values())
    print(f"  Min: {min(counts) if counts else 0}")
    print(f"  Max: {max(counts) if counts else 0}")
    print(f"  Mean: {np.mean(counts) if counts else 0:.1f}")
    
    # ========================================
    # STEP 3: Filter users with ≥MIN_NEGATIVES
    # ========================================
    print("\n" + "=" * 100)
    print(f"STEP 3: FILTERING USERS WITH ≥{MIN_NEGATIVES} NEGATIVES")
    print("=" * 100)
    
    qualified_users = {u for u, c in user_neg_counts.items() if c >= MIN_NEGATIVES}
    
    print(f"\n📊 Users with ≥{MIN_NEGATIVES} negatives: {len(qualified_users):,}")
    
    # Filter splits to qualified users
    train_filtered = train_split[train_split['user_id'].isin(qualified_users)]
    test_filtered = test_split[test_split['user_id'].isin(qualified_users)]
    valid_filtered = valid_split[valid_split['user_id'].isin(qualified_users)]
    
    print(f"\n📊 Filtered positives:")
    print(f"  Train: {len(train_filtered):,} (was {len(train_split):,})")
    print(f"  Test: {len(test_filtered):,} (was {len(test_split):,})")
    print(f"  Valid: {len(valid_filtered):,} (was {len(valid_split):,})")
    
    # ========================================
    # STEP 4: Create final datasets
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 4: CREATING FINAL DATASETS")
    print("=" * 100)
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    def create_dataset(split_df, split_name):
        """Create dataset with positives + ALL negatives in [10,14) for each user"""
        print(f"\n📝 Creating {split_name} dataset...")
        
        # Get positives with scores from d_full (vectorized merge)
        positives = split_df.merge(
            d_full[['user_id', 'job_id', 'raw_match_score']],
            on=['user_id', 'job_id'],
            how='left'
        )
        positives['label_pref'] = 1
        positives = positives.rename(columns={'user_id': 'user', 'job_id': 'item', 'raw_match_score': 'score'})
        
        # Get ALL negatives in [10, 14) for users in this split
        users_in_split = set(split_df['user_id'].unique())
        
        negatives = negatives_pool[negatives_pool['user_id'].isin(users_in_split)].copy()
        negatives['label_pref'] = 0
        negatives = negatives.rename(columns={'user_id': 'user', 'job_id': 'item', 'raw_match_score': 'score'})
        
        # Combine positives and negatives
        result_df = pd.concat([positives[['user', 'item', 'label_pref', 'score']], 
                              negatives[['user', 'item', 'label_pref', 'score']]], 
                              ignore_index=True)
        
        print(f"  Total rows: {len(result_df):,}")
        print(f"  Users: {result_df['user'].nunique():,}")
        print(f"  Positives: {(result_df['label_pref']==1).sum():,}")
        print(f"  Negatives: {(result_df['label_pref']==0).sum():,}")
        
        # Check negatives per user
        neg_per_user = negatives.groupby('user').size()
        if len(neg_per_user) > 0:
            print(f"  Negs per user: min={neg_per_user.min()}, max={neg_per_user.max()}, mean={neg_per_user.mean():.1f}")
        
        return result_df
    
    # Create datasets
    train_final = create_dataset(train_filtered, "train")
    test_final = create_dataset(test_filtered, "test")
    valid_final = create_dataset(valid_filtered, "valid")
    
    # ========================================
    # STEP 5: Save datasets
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 5: SAVING DATASETS")
    print("=" * 100)
    
    train_file = f"{OUTPUT_DIR}/train.csv"
    test_file = f"{OUTPUT_DIR}/test.csv"
    val_file = f"{OUTPUT_DIR}/val.csv"
    
    train_final.to_csv(train_file, index=False)
    test_final.to_csv(test_file, index=False)
    valid_final.to_csv(val_file, index=False)
    
    print(f"\n✓ Saved datasets:")
    print(f"  {train_file}")
    print(f"  {test_file}")
    print(f"  {val_file}")
    
    # ========================================
    # STEP 6: Compare with stage1a
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 6: COMPARE WITH STAGE1A DATA")
    print("=" * 100)
    
    print(f"\n📂 Loading stage1a_data for comparison...")
    train_stage1a = pd.read_csv("stage1a_data/train.csv")
    test_stage1a = pd.read_csv("stage1a_data/test.csv")
    
    print(f"\n📊 Train comparison:")
    print(f"  Stage1a: {len(train_stage1a):,} rows, {train_stage1a['user'].nunique()} users")
    print(f"  Generated: {len(train_final):,} rows, {train_final['user'].nunique()} users")
    
    print(f"\n📊 Test comparison:")
    print(f"  Stage1a: {len(test_stage1a):,} rows, {test_stage1a['user'].nunique()} users")
    print(f"  Generated: {len(test_final):,} rows, {test_final['user'].nunique()} users")
    
    # Check if counts match
    if len(train_final) == len(train_stage1a):
        print(f"\n  ✅ Train counts MATCH!")
    else:
        print(f"\n  ⚠️  Train counts differ by {abs(len(train_final) - len(train_stage1a)):,}")
    
    if len(test_final) == len(test_stage1a):
        print(f"  ✅ Test counts MATCH!")
    else:
        print(f"  ⚠️  Test counts differ by {abs(len(test_final) - len(test_stage1a)):,}")
    
    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "=" * 100)
    print("✅ COMPLETE!")
    print("=" * 100)
    
    print(f"\n📊 Final statistics:")
    print(f"  Train: {len(train_final):,} rows ({(train_final['label_pref']==1).sum():,} pos, {(train_final['label_pref']==0).sum():,} neg)")
    print(f"  Test:  {len(test_final):,} rows ({(test_final['label_pref']==1).sum():,} pos, {(test_final['label_pref']==0).sum():,} neg)")
    print(f"  Valid: {len(valid_final):,} rows ({(valid_final['label_pref']==1).sum():,} pos, {(valid_final['label_pref']==0).sum():,} neg)")
    
    print(f"\n💡 Next steps:")
    print(f"  1. Review {OUTPUT_DIR}/ files")
    print(f"  2. If satisfied, these are your final datasets!")
    
    print("\n" + "=" * 100)

if __name__ == "__main__":
    main()
