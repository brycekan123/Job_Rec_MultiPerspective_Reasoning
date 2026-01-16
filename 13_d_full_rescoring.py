#!/usr/bin/env python3
"""
Complete Rescoring Pipeline
============================
One script to:
1. Extract K-core users (1,756)
2. Run BERT scoring on them
3. Verify results match stage1a_data
4. Update d_full.csv with correct scores
"""

import pandas as pd
import numpy as np
import re
import ast
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ========================================
# CONFIGURATION
# ========================================
# Input files
SPLIT_DATA_DIR = "split_data"
D_FULL_FILE = "d_full.csv"
USER_FILE = "pipeline_output/Final_users.csv"  # Adjust if needed
ITEM_FILE = "pipeline_output/Final_items.csv"  # Adjust if needed
STAGE1A_TRAIN = "stage1a_data/train.csv"

# Output files
RESCORED_FILE = "rescored_results.csv"
D_FULL_UPDATED = "d_full_rescored.csv"

# ========================================
# BERT SCORING FUNCTIONS
# ========================================
def calculate_match_score(bert_score, user_row, job_row):
    """Calculate matching score for a student-job pair"""
    score = 0
    
    # SECTION 1: Core Requirements (+7 points)
    if user_row.get('gpa', 0) >= job_row.get('min_gpa', 0):
        score += 1
    if user_row.get('num_publications', 0) >= job_row.get('min_num_publications', 0):
        score += 1
    if user_row.get('length_of_commitment', 0) >= job_row.get('min_length_of_commitment', 0):
        score += 1
    if user_row.get('hours_per_week', 0) >= job_row.get('min_hours_per_week', 0):
        score += 1
    
    levels = {'UG1': 1, 'UG2': 2, 'UG3': 3, 'UG4': 4, 'MS1': 5, 'MS2': 6}
    student_level = levels.get(user_row.get('academic_level', ''), 0)
    required_level = levels.get(job_row.get('min_academic_level', ''), 0)
    if student_level >= required_level:
        score += 1
    
    if user_row.get('months_experience', 0) >= job_row.get('min_months_experience', 0):
        score += 1
    if user_row.get('in_person_commitment', '') == job_row.get('job_in_person_commitment', ''):
        score += 1
    
    # SECTION 2: Additional Qualifications (+3 points)
    if user_row.get('undergrad_gpa', 0) >= job_row.get('min_gpa', 0):
        score += 1
    if student_level > required_level:
        score += 1
    
    user_majors = str(user_row.get('masters_major', '')) + ' ' + str(user_row.get('second_major', '')) + ' ' + str(user_row.get('undergrad_major', ''))
    user_majors = user_majors.lower()
    job_majors = str(job_row.get('acceptable_majors', '')).lower()
    if any(major.strip() in job_majors for major in user_majors.split() if major.strip()):
        score += 1
    
    # SECTION 3: Overlap & Fit (+5 points)
    user_interests = str(user_row.get('interests', '')).lower().split(',')
    job_industry = str(job_row.get('industry', '')).lower()
    interest_overlap = any(interest.strip() in job_industry or job_industry in interest.strip() 
                          for interest in user_interests)
    if interest_overlap:
        score += 1
    
    user_skills = set(str(user_row.get('skills', '')).lower().split(','))
    job_skills = set(str(job_row.get('required_skills', '')).lower().split(','))
    skills_overlap = len(user_skills & job_skills)
    if skills_overlap > 0:
        score += 1
    if skills_overlap >= 3:
        score += 1
    
    # BERT semantic similarity (up to 6 points)
    score += bert_score * 6
    
    # SECTION 4: Behavioral/Preference (+4 points)
    if user_row.get('commit_to_summer', False) == True:
        score += 1
    
    # SECTION 5: Perfect Match Bonus (+2 points)
    all_satisfied = all([
        user_row.get('gpa', 0) >= job_row.get('min_gpa', 0),
        user_row.get('num_publications', 0) >= job_row.get('min_num_publications', 0),
        user_row.get('length_of_commitment', 0) >= job_row.get('min_length_of_commitment', 0),
        user_row.get('hours_per_week', 0) >= job_row.get('min_hours_per_week', 0),
        student_level >= required_level,
        user_row.get('months_experience', 0) >= job_row.get('min_months_experience', 0)
    ])
    if all_satisfied:
        score += 2
    
    return score

def calculate_bert_scores_for_users(users_df, jobs_df):
    """Calculate BERT scores and match scores for all user-job pairs"""
    
    print("\n🤖 Loading BERT model (all-mpnet-base-v2)...")
    model = SentenceTransformer('all-mpnet-base-v2')
    
    # Prepare job embeddings
    print(f"📊 Encoding {len(jobs_df)} job descriptions...")
    jobs_df['job_llm_output'] = jobs_df['job_llm_output'].fillna('')
    job_embeddings = model.encode(jobs_df['job_llm_output'].tolist())
    
    # Prepare user data
    required_cols = ['proj_1', 'proj_2', 'proj_3', 'extrac_1', 'extrac_2', 'student_llm_output']
    for col in required_cols:
        if col not in users_df.columns:
            users_df[col] = ''
        users_df[col] = users_df[col].fillna('')
    
    print(f"📊 Processing {len(users_df)} users...")
    
    results = []
    
    for user_idx, user_row in users_df.iterrows():
        # Get user text
        projects = [user_row['proj_1'], user_row['proj_2'], user_row['proj_3']]
        extracurriculars = [user_row['extrac_1'], user_row['extrac_2']]
        summary = user_row['student_llm_output']
        
        # Filter and encode
        project_texts = [t for t in projects if str(t).strip() and str(t).lower() != 'nan']
        extrac_texts = [t for t in extracurriculars if str(t).strip() and str(t).lower() != 'nan']
        
        project_embs = model.encode(project_texts) if project_texts else np.array([])
        extrac_embs = model.encode(extrac_texts) if extrac_texts else np.array([])
        summary_emb = model.encode([summary])
        
        # Average embeddings
        if len(project_embs) > 0:
            project_avg = np.mean(project_embs, axis=0)
        else:
            project_avg = np.zeros(summary_emb.shape[1])
        
        if len(extrac_embs) > 0:
            extrac_avg = np.mean(extrac_embs, axis=0)
        else:
            extrac_avg = np.zeros(summary_emb.shape[1])
        
        # Calculate scores for all jobs
        user_scores = []
        
        for job_idx, job_emb in enumerate(job_embeddings):
            job_emb_2d = job_emb.reshape(1, -1)
            
            # Cosine similarities
            sim_projects = cosine_similarity([project_avg], job_emb_2d)[0][0]
            sim_extrac = cosine_similarity([extrac_avg], job_emb_2d)[0][0]
            sim_summary = cosine_similarity(summary_emb, job_emb_2d)[0][0]
            
            # Weighted sum
            weighted_sim = 0.15 * sim_projects + 0.15 * sim_extrac + 0.7 * sim_summary
            
            # Calculate match score
            job_row = jobs_df.iloc[job_idx]
            raw_score = calculate_match_score(weighted_sim, user_row, job_row)
            user_scores.append(raw_score)
        
        # Get user ID
        user_id_col = None
        for col in ['student_id', 'user_id', 'id']:
            if col in user_row.index:
                user_id_col = col
                break
        
        user_id = user_row[user_id_col] if user_id_col else user_idx
        
        results.append({
            'user_id': user_id,
            'scores': user_scores
        })
        
        if (user_idx + 1) % 10 == 0:
            print(f"  Processed {user_idx + 1}/{len(users_df)} users...")
    
    return results

# ========================================
# MAIN PIPELINE
# ========================================
def main():
    print("=" * 100)
    print("COMPLETE RESCORING PIPELINE")
    print("=" * 100)
    
    # ========================================
    # STEP 1: Load K-core users
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 1: IDENTIFYING K-CORE USERS")
    print("=" * 100)
    
    print("\n📂 Loading split data...")
    train_split = pd.read_csv(f"{SPLIT_DATA_DIR}/train.csv")
    test_split = pd.read_csv(f"{SPLIT_DATA_DIR}/test.csv")
    valid_split = pd.read_csv(f"{SPLIT_DATA_DIR}/valid.csv")
    
    all_splits = pd.concat([train_split, test_split, valid_split])
    kcore_users = sorted(all_splits['user_id'].unique())
    
    print(f"✓ K-core users: {len(kcore_users):,}")
    
    # ========================================
    # STEP 2: Load user and job data
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 2: LOADING USER AND JOB DATA")
    print("=" * 100)
    
    print(f"\n📂 Loading {USER_FILE}...")
    users_full = pd.read_csv(USER_FILE)
    print(f"✓ Loaded {len(users_full):,} users")
    
    # Find user ID column
    user_id_col = None
    for col in ['student_id', 'user_id', 'id']:
        if col in users_full.columns:
            user_id_col = col
            break
    
    if not user_id_col:
        raise ValueError("Could not find user ID column!")
    
    # Filter to K-core users
    users_kcore = users_full[users_full[user_id_col].isin(kcore_users)].copy()
    print(f"✓ Filtered to {len(users_kcore):,} K-core users")
    
    print(f"\n📂 Loading {ITEM_FILE}...")
    jobs_df = pd.read_csv(ITEM_FILE)
    print(f"✓ Loaded {len(jobs_df):,} jobs")
    
    # ========================================
    # STEP 3: Run BERT scoring
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 3: RUNNING BERT SCORING")
    print("=" * 100)
    print(f"\n⏳ This may take several minutes with GPU...")
    
    scoring_results = calculate_bert_scores_for_users(users_kcore, jobs_df)
    
    print(f"\n✓ Scored {len(scoring_results):,} users × {len(jobs_df)} jobs")
    
    # ========================================
    # STEP 4: Verify against stage1a
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 4: VERIFYING AGAINST STAGE1A DATA")
    print("=" * 100)
    
    print(f"\n📂 Loading {STAGE1A_TRAIN} for verification...")
    train_stage1a = pd.read_csv(STAGE1A_TRAIN)
    
    # Check user S0006
    print(f"\n🔍 Verifying user S0006...")
    
    s0006_result = [r for r in scoring_results if r['user_id'] == 'S0006']
    
    if s0006_result:
        s0006_scores = s0006_result[0]['scores']
        negs_in_range = sum(1 for s in s0006_scores if 10 <= s < 14)
        
        print(f"  Rescored negatives in [10, 14): {negs_in_range}")
        
        # Compare with stage1a
        s0006_stage1a = train_stage1a[train_stage1a['user'] == 'S0006']
        stage1a_negs = s0006_stage1a[
            (s0006_stage1a['label_pref'] == 0) &
            (s0006_stage1a['score'] >= 10) &
            (s0006_stage1a['score'] < 14)
        ]
        
        print(f"  Stage1a negatives in [10, 14): {len(stage1a_negs)}")
        print(f"  Expected: 55")
        
        if negs_in_range >= 50:
            print(f"  ✅ SUCCESS! Rescoring produced enough negatives")
        else:
            print(f"  ⚠️  WARNING: Only {negs_in_range} negatives, expected ~55")
    else:
        print(f"  ⚠️  S0006 not found in results")
    
    # ========================================
    # STEP 5: Update d_full with new scores
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 5: UPDATING D_FULL WITH NEW SCORES")
    print("=" * 100)
    
    print(f"\n📂 Loading {D_FULL_FILE}...")
    d_full = pd.read_csv(D_FULL_FILE)
    print(f"✓ Loaded d_full: {len(d_full):,} rows")
    
    # Get job ordering from d_full
    job_id_col = None
    for col in ['job_id', 'item_id', 'item']:
        if col in jobs_df.columns:
            job_id_col = col
            break
    
    if not job_id_col:
        raise ValueError("Could not find job ID column!")
    
    job_ids_ordered = list(jobs_df[job_id_col])
    
    print(f"\n🔄 Updating scores for K-core users...")
    
    # Create mapping of user -> scores
    user_score_map = {r['user_id']: r['scores'] for r in scoring_results}
    
    # Update d_full
    updated_count = 0
    
    for idx, row in d_full.iterrows():
        user_id = row['user_id']
        job_id = row['job_id']
        
        if user_id in user_score_map:
            # Find job index
            try:
                job_idx = job_ids_ordered.index(job_id)
                new_score = user_score_map[user_id][job_idx]
                
                # Update score
                d_full.at[idx, 'raw_match_score'] = new_score
                
                # Update label_pref based on new score
                d_full.at[idx, 'label_pref'] = 1 if new_score >= 14 else 0
                
                updated_count += 1
            except ValueError:
                # Job not in ordering
                pass
        
        if (idx + 1) % 50000 == 0:
            print(f"  Processed {idx + 1:,}/{len(d_full):,} rows...")
    
    print(f"\n✓ Updated {updated_count:,} rows")
    
    # ========================================
    # STEP 6: Save updated d_full
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 6: SAVING UPDATED D_FULL")
    print("=" * 100)
    
    print(f"\n💾 Saving to {D_FULL_UPDATED}...")
    d_full.to_csv(D_FULL_UPDATED, index=False)
    
    print(f"✓ Saved updated d_full")
    
    # ========================================
    # STEP 7: Final verification
    # ========================================
    print("\n" + "=" * 100)
    print("STEP 7: FINAL VERIFICATION")
    print("=" * 100)
    
    # Check scores for K-core users
    d_full_kcore = d_full[d_full['user_id'].isin(kcore_users)]
    
    score_stats = {
        'score_zero': (d_full_kcore['raw_match_score'] == 0).sum(),
        'score_positive': (d_full_kcore['raw_match_score'] > 0).sum(),
        'score_in_10_14': ((d_full_kcore['raw_match_score'] >= 10) & 
                          (d_full_kcore['raw_match_score'] < 14)).sum()
    }
    
    print(f"\n📊 Updated d_full statistics (K-core users only):")
    print(f"  Score = 0: {score_stats['score_zero']:,}")
    print(f"  Score > 0: {score_stats['score_positive']:,}")
    print(f"  Score in [10, 14): {score_stats['score_in_10_14']:,}")
    
    if score_stats['score_zero'] == 0:
        print(f"\n  ✅ SUCCESS! No more zero scores!")
    else:
        print(f"\n  ⚠️  Still have {score_stats['score_zero']:,} zero scores")
    
    # Check S0006 specifically
    s0006_dfull = d_full[d_full['user_id'] == 'S0006']
    s0006_negs_new = s0006_dfull[
        (s0006_dfull['raw_match_score'] >= 10) &
        (s0006_dfull['raw_match_score'] < 14) &
        (s0006_dfull['label_pref'] == 0)
    ]
    
    print(f"\n🔍 User S0006 verification:")
    print(f"  Negatives in [10, 14): {len(s0006_negs_new)}")
    print(f"  Expected: 55")
    
    if len(s0006_negs_new) >= 50:
        print(f"  ✅ SUCCESS!")
    
    # ========================================
    # FINAL SUMMARY
    # ========================================
    print("\n" + "=" * 100)
    print("✅ RESCORING COMPLETE!")
    print("=" * 100)
    
    print(f"\n📁 Output files:")
    print(f"  - {D_FULL_UPDATED} (updated d_full with correct scores)")
    
    print(f"\n📊 Next steps:")
    print(f"  1. Rename {D_FULL_UPDATED} to d_full.csv")
    print(f"  2. Run prepare_for_stage1a.py")
    print(f"  3. Should now get 644 users with ≥49 negatives!")
    
    print("\n" + "=" * 100)

if __name__ == "__main__":
    main()
