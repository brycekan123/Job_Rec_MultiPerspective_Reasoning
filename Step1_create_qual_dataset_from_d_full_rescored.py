#!/usr/bin/env python3
"""
Create label_qual Dataset - CORRECT VERSION
============================================
Process:
1. Load split_data (already K-core filtered) → 1,756 users
2. Combine all splits → 17,364 label_pref=1 rows (100 jobs)
3. For each job:
   - Find TRUE highest scorer from ALL 5,000 users in d_full
   - If that user IS in K-core → assign them label_qual=1
   - If that user is NOT in K-core → no label_qual=1 for this job
4. Result: 17,364 rows, 98 label_qual=1 (2 jobs have no winner)
"""

import pandas as pd

def main():
    print("=" * 100)
    print("CREATE LABEL_QUAL DATASET - CORRECT VERSION")
    print("=" * 100)
    
    # ========================================
    # STEP 1: Load K-core filtered users
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 1: LOAD K-CORE FILTERED USERS (1,756)")
    print("=" * 100)
    
    print("\n📂 Loading split_data...")
    train_split = pd.read_csv("split_data/train.csv")
    valid_split = pd.read_csv("split_data/valid.csv")
    test_split = pd.read_csv("split_data/test.csv")
    
    # Get K-core filtered users
    all_splits = pd.concat([train_split, valid_split, test_split])
    kcore_users = set(all_splits['user_id'].unique())
    
    print(f"✓ K-core filtered users: {len(kcore_users):,}")
    
    # Combine splits to get all label_pref=1 for K-core users
    all_splits = all_splits.merge(
        pd.read_csv("d_full_rescored.csv")[['user_id', 'job_id', 'raw_match_score']],
        on=['user_id', 'job_id'],
        how='left'
    )
    all_splits['label_pref'] = 1
    
    print(f"  Total label_pref=1 rows: {len(all_splits):,}")
    
    # ========================================
    # STEP 2: Assign label_qual (TRUE highest scorer must be in K-core)
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 2: ASSIGN label_qual (TRUE highest scorer must be in K-core)")
    print("=" * 100)
    
    print("\n📂 Loading d_full_rescored.csv to check TRUE highest scorers...")
    d_full = pd.read_csv("d_full_rescored.csv")
    
    # Initialize all as label_qual=0
    all_splits['label_qual'] = 0
    
    # For each job, check if TRUE highest scorer is in K-core
    winners_assigned = 0
    jobs_with_no_winner = []
    
    for job in all_splits['job_id'].unique():
        # Get TRUE highest scorer from ALL 5,000 users
        job_data_all = d_full[d_full['job_id'] == job]
        
        if len(job_data_all) == 0:
            continue
        
        # Find absolute highest scorer
        max_score = job_data_all['raw_match_score'].max()
        top_scorers = job_data_all[job_data_all['raw_match_score'] == max_score]
        
        # If tied, take first alphabetically
        true_winner = top_scorers.sort_values('user_id').iloc[0]
        true_winner_user = true_winner['user_id']
        
        # Check if TRUE winner is in K-core
        if true_winner_user in kcore_users:
            # Assign label_qual=1 to this user for this job
            mask = (all_splits['job_id'] == job) & (all_splits['user_id'] == true_winner_user)
            all_splits.loc[mask, 'label_qual'] = 1
            winners_assigned += 1
        else:
            # TRUE winner not in K-core, no label_qual=1 for this job
            jobs_with_no_winner.append(job)
    
    print(f"\n✓ Assigned {winners_assigned} winners")
    print(f"  Jobs with NO winner (true winner not in K-core): {len(jobs_with_no_winner)}")
    if jobs_with_no_winner:
        print(f"    {sorted(jobs_with_no_winner)}")
    
    print(f"\n📊 label_qual distribution:")
    print(f"  label_qual=1: {(all_splits['label_qual']==1).sum()}")
    print(f"  label_qual=0: {(all_splits['label_qual']==0).sum()}")
    
    # Verify 1 per job
    winners_per_job = all_splits[all_splits['label_qual']==1].groupby('job_id').size()
    if len(winners_per_job) > 0 and (winners_per_job == 1).all():
        print(f"\n  ✅ Verified: Exactly 1 winner per job")
    
    # ========================================
    # STEP 3: Finalize and save
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 3: FINALIZE AND SAVE")
    print("=" * 100)
    
    # Rename columns
    final_df = all_splits.rename(columns={'user_id': 'user', 'job_id': 'item'})
    
    # Select columns
    final_df = final_df[['user', 'item', 'raw_match_score', 'label_pref', 'label_qual']]
    
    print(f"\n📊 Final dataset:")
    print(f"  Rows: {len(final_df):,}")
    print(f"  Users: {final_df['user'].nunique():,}")
    print(f"  Jobs: {final_df['item'].nunique()}")
    print(f"  Columns: {list(final_df.columns)}")
    
    # Save
    output_file = "label_qual_K_Core_filtered_CORRECT.csv"
    final_df.to_csv(output_file, index=False)
    print(f"\n✓ Saved to: {output_file}")
    
    # ========================================
    # STEP 4: Compare with original
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 4: COMPARE WITH ORIGINAL")
    print("=" * 100)
    
    try:
        original = pd.read_csv("label_qual_K_Core_filtered.csv")
        original_pref1 = original[original['label_pref'] == 1]
        
        print(f"\n📊 Comparison:")
        print(f"  Original (label_pref=1): {len(original_pref1):,} rows")
        print(f"  Recreated: {len(final_df):,} rows")
        print(f"  Match: {'✅' if len(original_pref1) == len(final_df) else '❌'}")
        
        print(f"\n  label_qual=1:")
        print(f"    Original: {(original_pref1['label_qual']==1).sum()}")
        print(f"    Recreated: {(final_df['label_qual']==1).sum()}")
        print(f"    Match: {'✅' if (original_pref1['label_qual']==1).sum() == (final_df['label_qual']==1).sum() else '❌'}")
        
        print(f"\n  Jobs:")
        print(f"    Original: {original_pref1['item'].nunique()}")
        print(f"    Recreated: {final_df['item'].nunique()}")
        print(f"    Match: {'✅' if original_pref1['item'].nunique() == final_df['item'].nunique() else '❌'}")
        
        # Check which jobs differ
        orig_jobs = set(original_pref1['item'].unique())
        rec_jobs = set(final_df['item'].unique())
        
        missing_jobs = orig_jobs - rec_jobs
        extra_jobs = rec_jobs - orig_jobs
        
        if len(missing_jobs) > 0:
            print(f"\n  Jobs in original but NOT in recreated: {sorted(list(missing_jobs))}")
        if len(extra_jobs) > 0:
            print(f"  Jobs in recreated but NOT in original: {sorted(list(extra_jobs))}")
        
        # Check winners
        orig_winners = set(zip(
            original_pref1[original_pref1['label_qual']==1]['user'],
            original_pref1[original_pref1['label_qual']==1]['item']
        ))
        rec_winners = set(zip(
            final_df[final_df['label_qual']==1]['user'],
            final_df[final_df['label_qual']==1]['item']
        ))
        
        diff_winners = orig_winners ^ rec_winners
        if len(diff_winners) == 0:
            print(f"\n  🎉 PERFECT MATCH! All winners identical!")
        else:
            print(f"\n  Different winners: {len(diff_winners)}")
            for user, job in sorted(list(diff_winners))[:5]:
                print(f"    {user} + {job}")
        
    except FileNotFoundError:
        print("\n⚠️  Original file not found")
    
    # ========================================
    # Compare with label_qual_K_Core_filtered_2.csv
    # ========================================
    print("\n" + "=" * 100)
    print("COMPARE WITH label_qual_K_Core_filtered_2.csv")
    print("=" * 100)
    
    try:
        print(f"\n📂 Loading label_qual_K_Core_filtered_2.csv...")
        original2 = pd.read_csv("label_qual_K_Core_filtered_2.csv")
        
        print(f"  Original columns: {list(original2.columns)}")
        
        # Rename columns to match recreated format
        column_mapping = {}
        if 'user_id' in original2.columns:
            column_mapping['user_id'] = 'user'
        if 'job_id' in original2.columns:
            column_mapping['job_id'] = 'item'
        if 'label' in original2.columns and 'label_qual' not in original2.columns:
            column_mapping['label'] = 'label_qual'
        
        if column_mapping:
            original2 = original2.rename(columns=column_mapping)
            print(f"  Renamed columns: {column_mapping}")
        
        # Filter to label_pref=1 only if that column exists
        if 'label_pref' in original2.columns:
            original2 = original2[original2['label_pref'] == 1]
            print(f"  Filtered to label_pref=1: {len(original2):,} rows")
        
        print(f"\n📊 Quick comparison:")
        print(f"  Original2 rows: {len(original2):,}")
        print(f"  Recreated rows: {len(final_df):,}")
        print(f"  Match: {'✅' if len(original2) == len(final_df) else '❌'}")
        
        # Efficient comparison: sort both by (user, item) and compare
        print(f"\n🔍 Comparing (user, item, label_qual) columns...")
        
        # Select relevant columns and sort
        orig2_subset = original2[['user', 'item', 'label_qual']].sort_values(['user', 'item']).reset_index(drop=True)
        rec_subset = final_df[['user', 'item', 'label_qual']].sort_values(['user', 'item']).reset_index(drop=True)
        
        # Compare
        if orig2_subset.equals(rec_subset):
            print(f"  🎉 PERFECT MATCH! Datasets are IDENTICAL!")
        else:
            # Find differences
            print(f"  ⚠️  Differences found")
            
            # Check if same (user, item) pairs
            orig2_pairs = set(zip(orig2_subset['user'], orig2_subset['item']))
            rec_pairs = set(zip(rec_subset['user'], rec_subset['item']))
            
            if orig2_pairs == rec_pairs:
                print(f"    (user, item) pairs: ✅ IDENTICAL")
                
                # Find label differences
                merged = orig2_subset.merge(
                    rec_subset,
                    on=['user', 'item'],
                    suffixes=('_orig', '_rec')
                )
                diff_labels = merged[merged['label_qual_orig'] != merged['label_qual_rec']]
                
                if len(diff_labels) > 0:
                    print(f"    label_qual differences: {len(diff_labels)} rows")
                    print(f"\n    First 5 differences:")
                    for idx, row in diff_labels.head(5).iterrows():
                        print(f"      {row['user']} + {row['item']}: orig={row['label_qual_orig']}, rec={row['label_qual_rec']}")
            else:
                missing_in_rec = orig2_pairs - rec_pairs
                extra_in_rec = rec_pairs - orig2_pairs
                
                if missing_in_rec:
                    print(f"    Missing in recreated: {len(missing_in_rec)} pairs")
                    print(f"      Examples: {list(missing_in_rec)[:3]}")
                if extra_in_rec:
                    print(f"    Extra in recreated: {len(extra_in_rec)} pairs")
                    print(f"      Examples: {list(extra_in_rec)[:3]}")
        
    except FileNotFoundError:
        print("\n⚠️  label_qual_K_Core_filtered_2.csv not found")
    
    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "=" * 100)
    print("✅ COMPLETE!")
    print("=" * 100)
    
    print(f"\n📋 Process Summary:")
    print(f"  1. K-core filtered users: {len(kcore_users):,}")
    print(f"  2. All jobs kept: {final_df['item'].nunique()}")
    print(f"     - Jobs with winner: {(final_df['label_qual']==1).sum()}")
    print(f"     - Jobs with NO winner: {len(jobs_with_no_winner)}")
    if jobs_with_no_winner:
        print(f"       {sorted(jobs_with_no_winner)}")
    print(f"  3. Final: {len(final_df):,} rows")
    print(f"     - {(final_df['label_qual']==1).sum()} label_qual=1")
    print(f"     - {(final_df['label_qual']==0).sum()} label_qual=0")
    
    print("\n" + "=" * 100)

if __name__ == "__main__":
    main()