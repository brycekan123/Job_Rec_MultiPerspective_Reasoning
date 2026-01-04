#!/usr/bin/env python3
"""
Stage 1A Data Preparation
==========================
Create 5 CSV files:

1. LABEL_PREF (user-centric batching):
   - train.csv, test.csv, val.csv
   - Positives: label_pref=1 from samples_train/test/valid.csv
   - Negatives: HARD NEGATIVES mined from results.csv with scores in [10, 14)
   - Filter: each user has ≥1 positive, ≥49 hard negatives

2. LABEL_QUAL (job-centric batching):
   - qual_train.csv, qual_test.csv
   - From: label_qual_K_Core_filtered.csv
   - Cap: up to 49 negatives per job
   - Split: 70/30 train/test
"""

import pandas as pd
import numpy as np
import re
import ast
from pathlib import Path

# ========================================
# CONFIGURATION
# ========================================
# Input files
TRAIN_CSV = "pipeline_output/samples_train.csv"
TEST_CSV = "pipeline_output/samples_test.csv"
VALID_CSV = "pipeline_output/samples_valid.csv"
RESULTS_CSV = "pipeline_output/results.csv"
LABEL_QUAL_CSV = "pipeline_output/label_qual_K_Core_filtered.csv"
USER_FILE = "pipeline_output/Final_users.csv"
ITEM_FILE = "pipeline_output/Final_items.csv"

OUTPUT_DIR = "stage1a_data"

# Score thresholds
QUAL_NEGATIVE_LOW = 10.0   # Lower bound for label_pref hard negatives
QUAL_NEGATIVE_HIGH = 14.0  # Upper bound for label_pref hard negatives (exclusive)
QUAL_POSITIVE_THRESH = 14.0  # Threshold for positive labels (both pref and qual)

# Stage 1A requirements (user-centric for pref)
MIN_POSITIVES_PREF = 1
MIN_NEGATIVES_PREF = 49

# Stage 1B requirements (job-centric for qual)
MIN_POSITIVES_QUAL = 1
MAX_NEGATIVES_QUAL = 49  # Cap at 49, but can be less

# Split ratios for label_qual (job-centric)
TRAIN_RATIO = 0.7
TEST_RATIO = 0.3

SEED = 42

# ========================================
# HELPER FUNCTIONS
# ========================================
def parse_numpy_list(list_str):
    """Parse a string containing numpy float32 values into a regular Python list"""
    if isinstance(list_str, list):
        return list_str
    cleaned = re.sub(r'np\.float32\(([-\d.e]+)\)', r'\1', str(list_str))
    try:
        return ast.literal_eval(cleaned)
    except:
        return []

# ========================================
# MAIN
# ========================================
def main():
    np.random.seed(SEED)
    
    print("=" * 100)
    print("STAGE 1A DATA PREPARATION - CREATE 5 FILES")
    print("=" * 100)
    
    # Create output directory
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    
    # ========================================
    # PART 1: LABEL_PREF (USER-CENTRIC) - HARD NEGATIVES
    # ========================================
    print("\n" + "=" * 100)
    print("PART 1: LABEL_PREF (USER-CENTRIC) - HARD NEGATIVE MINING")
    print("=" * 100)
    
    print(f"\n📂 Loading label_pref positives (samples_train/test/valid)")
    
    train_pref = pd.read_csv(TRAIN_CSV)
    test_pref = pd.read_csv(TEST_CSV)
    valid_pref = pd.read_csv(VALID_CSV)
    
    # These files have 'label' column which is label_pref
    train_pref = train_pref.rename(columns={'label': 'label_pref'})
    test_pref = test_pref.rename(columns={'label': 'label_pref'})
    valid_pref = valid_pref.rename(columns={'label': 'label_pref'})
    
    # Keep only positives (we'll mine negatives from results.csv)
    train_pos = train_pref[train_pref['label_pref'] == 1].copy()
    test_pos = test_pref[test_pref['label_pref'] == 1].copy()
    valid_pos = valid_pref[valid_pref['label_pref'] == 1].copy()
    
    print(f"✓ Loaded positives (label_pref=1):")
    print(f"  Train: {len(train_pos):,} positives from {train_pos['user'].nunique():,} users")
    print(f"  Test:  {len(test_pos):,} positives from {test_pos['user'].nunique():,} users")
    print(f"  Valid: {len(valid_pos):,} positives from {valid_pos['user'].nunique():,} users")
    
    # ========================================
    # LOAD RESULTS.CSV AND CREATE SCORE MAP
    # ========================================
    print(f"\n📂 Loading results.csv to mine hard negatives...")
    
    results_df = pd.read_csv(RESULTS_CSV)
    print(f"✓ Loaded results.csv: {len(results_df):,} rows")
    
    # Parse scores if needed
    if 'raw_match_score' in results_df.columns:
        sample_score = results_df.loc[0, 'raw_match_score']
        if isinstance(sample_score, str) and '[' in sample_score:
            print("  Parsing list-format scores...")
            results_df['raw_match_score'] = results_df['raw_match_score'].apply(parse_numpy_list)
    
    # Create (user, item, score) mapping
    print(f"\n🔍 Creating (user, item, score) mappings...")
    score_map = {}
    
    if 'user' in results_df.columns and 'item' in results_df.columns:
        # Individual format
        score_col = 'raw_match_score' if 'raw_match_score' in results_df.columns else 'score'
        for idx, row in results_df.iterrows():
            user_id = row['user']
            item_id = row['item']
            score = float(row[score_col])
            score_map[(user_id, item_id)] = score
    
    elif 'raw_match_score' in results_df.columns and isinstance(results_df.loc[0, 'raw_match_score'], list):
        # List format - need item ordering
        print("  Loading item ordering from Final_items.csv...")
        item_df = pd.read_csv(ITEM_FILE)
        item_df = item_df[item_df['job_id'] != 'job_id']
        item_df = item_df[item_df['job_id'] != 'item_id:token']
        item_ids = list(item_df['job_id'])
        
        for idx, row in results_df.iterrows():
            user_id = row.get('user', row.get('student_id', None))
            scores = row['raw_match_score']
            
            if user_id and isinstance(scores, list):
                for item_idx, score in enumerate(scores):
                    if item_idx < len(item_ids):
                        item_id = item_ids[item_idx]
                        score_map[(user_id, item_id)] = float(score)
    
    print(f"  ✓ Created score map with {len(score_map):,} (user, item) pairs")
    
    # ========================================
    # MINE HARD NEGATIVES FOR EACH USER
    # ========================================
    print(f"\n🔍 Mining hard negatives (score in [{QUAL_NEGATIVE_LOW}, {QUAL_NEGATIVE_HIGH})) for each user...")
    
    # Convert score_map to DataFrame for efficient operations
    score_df = pd.DataFrame([
        {'user': user_id, 'item': item_id, 'score': score}
        for (user_id, item_id), score in score_map.items()
    ])
    
    # Filter to hard negatives only
    hard_negs = score_df[
        (score_df['score'] >= QUAL_NEGATIVE_LOW) & 
        (score_df['score'] < QUAL_NEGATIVE_HIGH)
    ].copy()
    hard_negs['label_pref'] = 0
    
    print(f"  Found {len(hard_negs):,} hard negatives total across all users")
    
    # For each split, combine positives + hard negatives, filter by requirements
    def create_split_with_hard_negs(pos_df, hard_negs_df):
        """Combine positives with hard negatives, filter by user requirements"""
        
        # Add positives with scores
        positives = pos_df.copy()
        positives['score'] = positives.apply(
            lambda row: score_map.get((row['user'], row['item']), None), axis=1
        )
        
        # Get users from this split's positives
        split_users = set(positives['user'].unique())
        
        # Filter hard negatives to only users in this split
        hard_negs_split = hard_negs_df[hard_negs_df['user'].isin(split_users)].copy()
        
        # Count hard negatives per user
        neg_counts = hard_negs_split.groupby('user').size()
        
        # Find users with at least 1 positive AND at least 49 hard negatives
        pos_counts = positives.groupby('user').size()
        valid_users = set(pos_counts[pos_counts >= MIN_POSITIVES_PREF].index) & \
                      set(neg_counts[neg_counts >= MIN_NEGATIVES_PREF].index)
        
        print(f"    Users with ≥{MIN_POSITIVES_PREF} pos AND ≥{MIN_NEGATIVES_PREF} hard negs: {len(valid_users)}")
        
        # Filter to valid users only
        positives_filtered = positives[positives['user'].isin(valid_users)].copy()
        hard_negs_filtered = hard_negs_split[hard_negs_split['user'].isin(valid_users)].copy()
        
        # Combine
        result = pd.concat([positives_filtered, hard_negs_filtered], ignore_index=True)
        
        return result
    
    train_pref_full = create_split_with_hard_negs(train_pos, hard_negs)
    test_pref_full = create_split_with_hard_negs(test_pos, hard_negs)
    valid_pref_full = create_split_with_hard_negs(valid_pos, hard_negs)
    
    print(f"\n📊 After mining hard negatives:")
    print(f"  Train: {len(train_pref_full):,} samples, {train_pref_full['user'].nunique():,} users")
    print(f"    Positives: {(train_pref_full['label_pref']==1).sum():,}")
    print(f"    Hard negatives: {(train_pref_full['label_pref']==0).sum():,}")
    print(f"  Test: {len(test_pref_full):,} samples, {test_pref_full['user'].nunique():,} users")
    print(f"    Positives: {(test_pref_full['label_pref']==1).sum():,}")
    print(f"    Hard negatives: {(test_pref_full['label_pref']==0).sum():,}")
    print(f"  Valid: {len(valid_pref_full):,} samples, {valid_pref_full['user'].nunique():,} users")
    print(f"    Positives: {(valid_pref_full['label_pref']==1).sum():,}")
    print(f"    Hard negatives: {(valid_pref_full['label_pref']==0).sum():,}")
    
    # Verify each user has ≥1 pos, ≥49 neg
    for name, df in [('Train', train_pref_full), ('Test', test_pref_full), ('Valid', valid_pref_full)]:
        if len(df) > 0:
            min_pos = df.groupby('user')['label_pref'].apply(lambda x: (x == 1).sum()).min()
            min_neg = df.groupby('user')['label_pref'].apply(lambda x: (x == 0).sum()).min()
            print(f"  {name}: min_pos={min_pos}, min_neg={min_neg} ✓")
    
    # Save label_pref files
    train_pref_full.to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
    test_pref_full.to_csv(f"{OUTPUT_DIR}/test.csv", index=False)
    valid_pref_full.to_csv(f"{OUTPUT_DIR}/val.csv", index=False)
    
    print(f"\n✓ Saved label_pref files:")
    print(f"  {OUTPUT_DIR}/train.csv")
    print(f"  {OUTPUT_DIR}/test.csv")
    print(f"  {OUTPUT_DIR}/val.csv")
    
    # ========================================
    # PART 2: LABEL_QUAL (JOB-CENTRIC) - FROM K-CORE FILTERED FILE
    # ========================================
    print("\n" + "=" * 100)
    print("PART 2: LABEL_QUAL (JOB-CENTRIC) - ALL NEGATIVES")
    print("=" * 100)
    
    print(f"\n📂 Loading label_qual from label_qual_K_Core_filtered.csv")
    
    qual_df = pd.read_csv(LABEL_QUAL_CSV)
    
    print(f"✓ Loaded label_qual dataset:")
    print(f"  Columns: {list(qual_df.columns)}")
    print(f"  Total samples: {len(qual_df):,}")
    
    # Rename columns to match expected format
    column_mapping = {}
    if 'user_id' in qual_df.columns:
        column_mapping['user_id'] = 'user'
    if 'job_id' in qual_df.columns:
        column_mapping['job_id'] = 'item'
    if 'label' in qual_df.columns and 'label_qual' not in qual_df.columns:
        column_mapping['label'] = 'label_qual'
    
    if column_mapping:
        qual_df = qual_df.rename(columns=column_mapping)
        print(f"  Renamed columns: {column_mapping}")
    
    # Verify we have required columns
    if 'label_qual' not in qual_df.columns:
        raise ValueError("label_qual_K_Core_filtered.csv must have 'label' or 'label_qual' column")
    
    print(f"  Unique users: {qual_df['user'].nunique():,}")
    print(f"  Unique items (jobs): {qual_df['item'].nunique():,}")
    print(f"  label_qual=1: {(qual_df['label_qual']==1).sum():,}")
    print(f"  label_qual=0: {(qual_df['label_qual']==0).sum():,}")
    
    # Filter by JOB (not user) - each job needs 1+ positives
    print(f"\n🔍 Filtering jobs (≥{MIN_POSITIVES_QUAL} qual=1 per job)...")
    
    valid_jobs = []
    job_stats = []
    
    for job_id, group in qual_df.groupby('item'):
        n_pos = (group['label_qual'] == 1).sum()
        n_neg = (group['label_qual'] == 0).sum()
        
        job_stats.append({
            'job': job_id,
            'n_pos_qual': n_pos,
            'n_neg_qual': n_neg,
            'total_applicants': len(group)
        })
        
        if n_pos >= MIN_POSITIVES_QUAL:
            valid_jobs.append(job_id)
    
    job_stats_df = pd.DataFrame(job_stats)
    
    print(f"\n📊 Job Statistics:")
    print(f"  Total jobs: {len(job_stats_df):,}")
    print(f"  Valid jobs (≥{MIN_POSITIVES_QUAL} qual=1): {len(valid_jobs):,}")
    print(f"  Avg positives per valid job: {job_stats_df[job_stats_df['job'].isin(valid_jobs)]['n_pos_qual'].mean():.1f}")
    print(f"  Avg negatives per valid job: {job_stats_df[job_stats_df['job'].isin(valid_jobs)]['n_neg_qual'].mean():.1f}")
    
    qual_df_filtered = qual_df[qual_df['item'].isin(valid_jobs)].copy()
    print(f"\n✓ Filtered qual data: {len(qual_df_filtered):,} samples from {len(valid_jobs):,} jobs")
    
    # Split jobs (not users) into train/test
    print(f"\n📊 Splitting jobs into train/test (70/30)...")
    
    valid_jobs = np.array(valid_jobs)
    np.random.shuffle(valid_jobs)
    
    n_jobs = len(valid_jobs)
    n_train = int(n_jobs * TRAIN_RATIO)
    
    train_jobs = valid_jobs[:n_train]
    test_jobs = valid_jobs[n_train:]
    
    print(f"  Train: {len(train_jobs):,} jobs")
    print(f"  Test:  {len(test_jobs):,} jobs")
    
    # Create splits
    qual_train = qual_df_filtered[qual_df_filtered['item'].isin(train_jobs)].copy()
    qual_test = qual_df_filtered[qual_df_filtered['item'].isin(test_jobs)].copy()
    
    print(f"\n📊 Sample counts:")
    print(f"  Train: {len(qual_train):,} samples")
    print(f"  Test:  {len(qual_test):,} samples")
    
    # Cap negatives per job to MAX_NEGATIVES_QUAL
    def cap_negatives_per_job(df, max_neg=MAX_NEGATIVES_QUAL):
        """Keep all positives, randomly sample up to max_neg negatives per job"""
        result = []
        for job_id, group in df.groupby('item'):
            positives = group[group['label_qual'] == 1]
            negatives = group[group['label_qual'] == 0]
            
            # Keep all positives
            result.append(positives)
            
            # Sample negatives
            if len(negatives) > max_neg:
                negatives = negatives.sample(n=max_neg, random_state=SEED)
            result.append(negatives)
        
        return pd.concat(result, ignore_index=True)
    
    print(f"\n🔍 Capping negatives to {MAX_NEGATIVES_QUAL} per job...")
    qual_train_capped = cap_negatives_per_job(qual_train)
    qual_test_capped = cap_negatives_per_job(qual_test)
    
    print(f"  Train: {len(qual_train_capped):,} samples (was {len(qual_train):,})")
    print(f"  Test:  {len(qual_test_capped):,} samples (was {len(qual_test):,})")
    
    # Save label_qual files
    qual_train_capped.to_csv(f"{OUTPUT_DIR}/qual_train.csv", index=False)
    qual_test_capped.to_csv(f"{OUTPUT_DIR}/qual_test.csv", index=False)
    
    print(f"\n✓ Saved label_qual files:")
    print(f"  {OUTPUT_DIR}/qual_train.csv")
    print(f"  {OUTPUT_DIR}/qual_test.csv")
    
    # ========================================
    # PRINT SUMMARY
    # ========================================
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    
    print("\n📊 LABEL_PREF (user-centric, hard negatives [10, 14)):")
    print(f"  Source: samples_train/test/valid.csv + results.csv")
    print(f"  Batching: 1 user per batch (1 positive + 49 hard negatives)")
    print(f"  Valid users: {len(set(train_pref_full['user'].unique()) | set(test_pref_full['user'].unique()) | set(valid_pref_full['user'].unique()))}")
    print(f"\n  Train:")
    print(f"    Samples: {len(train_pref_full):,}")
    print(f"    Users: {train_pref_full['user'].nunique():,}")
    print(f"    Positives: {(train_pref_full['label_pref']==1).sum():,} (= {(train_pref_full['label_pref']==1).sum()} batches)")
    print(f"    Hard negatives: {(train_pref_full['label_pref']==0).sum():,}")
    print(f"  Test:")
    print(f"    Samples: {len(test_pref_full):,}")
    print(f"    Users: {test_pref_full['user'].nunique():,}")
    print(f"    Positives: {(test_pref_full['label_pref']==1).sum():,} (= {(test_pref_full['label_pref']==1).sum()} batches)")
    print(f"    Hard negatives: {(test_pref_full['label_pref']==0).sum():,}")
    print(f"  Val:")
    print(f"    Samples: {len(valid_pref_full):,}")
    print(f"    Users: {valid_pref_full['user'].nunique():,}")
    print(f"    Positives: {(valid_pref_full['label_pref']==1).sum():,} (= {(valid_pref_full['label_pref']==1).sum()} batches)")
    print(f"    Hard negatives: {(valid_pref_full['label_pref']==0).sum():,}")
    
    print("\n📊 LABEL_QUAL (job-centric, 70/30 split):")
    print(f"  Source: label_qual_K_Core_filtered.csv")
    print(f"  Batching: 1 job per batch (1 positive + up to 49 negatives)")
    print(f"  Max negatives per job: {MAX_NEGATIVES_QUAL}")
    print(f"\n  Train:")
    print(f"    Samples: {len(qual_train_capped):,}")
    print(f"    Jobs: {qual_train_capped['item'].nunique():,}")
    print(f"    Positives: {(qual_train_capped['label_qual']==1).sum():,} (= ~{qual_train_capped['item'].nunique()} batches)")
    print(f"    Negatives: {(qual_train_capped['label_qual']==0).sum():,}")
    print(f"  Test:")
    print(f"    Samples: {len(qual_test_capped):,}")
    print(f"    Jobs: {qual_test_capped['item'].nunique():,}")
    print(f"    Positives: {(qual_test_capped['label_qual']==1).sum():,} (= ~{qual_test_capped['item'].nunique()} batches)")
    print(f"    Negatives: {(qual_test_capped['label_qual']==0).sum():,}")
    
    print("\n" + "=" * 100)
    print("DONE! Created 5 files:")
    print("=" * 100)
    print(f"\nLabel_pref (user-centric, hard negatives [10, 14)):")
    print(f"  ✓ {OUTPUT_DIR}/train.csv")
    print(f"  ✓ {OUTPUT_DIR}/test.csv")
    print(f"  ✓ {OUTPUT_DIR}/val.csv")
    print(f"\nLabel_qual (job-centric, from K-Core filtered, 70/30 split):")
    print(f"  ✓ {OUTPUT_DIR}/qual_train.csv")
    print(f"  ✓ {OUTPUT_DIR}/qual_test.csv")
    print(f"\nNext steps:")
    print(f"  1. Run train_stage1a.py (trains on label_pref with hard negatives)")
    print(f"  2. Run train_stage1b.py (trains on label_qual, loads Stage 1A checkpoint)")

if __name__ == "__main__":
    main()