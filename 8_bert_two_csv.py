import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import argparse

def calculate_match_score(bert_score, user_row, job_row):
    """Calculate matching score for a student-job pair"""
    score = 0
    
    # ========================================
    # SECTION 1: Core Requirements (+7 points)
    # ========================================
    
    # 1. GPA requirement satisfied
    if user_row['gpa'] >= job_row['min_gpa']:
        score += 1
    
    # 2. Publications requirement satisfied
    if user_row['num_publications'] >= job_row['min_num_publications']:
        score += 1
    
    # 3. Commitment length satisfied
    if user_row['length_of_commitment'] >= job_row['min_length_of_commitment']:
        score += 1
    
    # 4. Hours per week satisfied
    if user_row['hours_per_week'] >= job_row['min_hours_per_week']:
        score += 1
    
    # 5. Academic level satisfied
    levels = {'UG1': 1, 'UG2': 2, 'UG3': 3, 'UG4': 4, 'MS1': 5, 'MS2': 6}
    student_level = levels.get(user_row['academic_level'], 0)
    required_level = levels.get(job_row['min_academic_level'], 0)
    if student_level >= required_level:
        score += 1
    
    # 6. Experience satisfied
    if user_row['months_experience'] >= job_row['min_months_experience']:
        score += 1
    
    # 7. In-person preference match
    if user_row['in_person_commitment'] == job_row['job_in_person_commitment']:
        score += 1
    
    # ========================================
    # SECTION 2: Additional Qualifications (+3 points)
    # ========================================
    
    # 8. Undergrad GPA also meets minimum
    if user_row['undergrad_gpa'] >= job_row['min_gpa']:
        score += 1
    
    # 9. Academic level EXCEEDS minimum (overqualified bonus)
    if student_level > required_level:
        score += 1
    
    # 10. Major match
    user_majors = str(user_row['masters_major']) + ' ' + str(user_row['second_major']) + ' ' + str(user_row['undergrad_major'])
    user_majors = user_majors.lower()
    job_majors = str(job_row['acceptable_majors']).lower()
    if any(major.strip() in job_majors for major in user_majors.split() if major.strip()):
        score += 1
    
    # ========================================
    # SECTION 3: Overlap & Fit (+5 points)
    # ========================================
    
    # 11. Interest domain overlap
    user_interests = str(user_row['interests']).lower().split(',')
    job_industry = str(job_row['industry']).lower()
    interest_overlap = any(interest.strip() in job_industry or job_industry in interest.strip() 
                          for interest in user_interests)
    if interest_overlap:
        score += 1
    
    # 12. Skills overlap (count-based)
    user_skills = set(str(user_row['skills']).lower().split(','))
    job_skills = set(str(job_row['required_skills']).lower().split(','))
    skills_overlap = len(user_skills & job_skills)
    if skills_overlap > 0:
        score += 1
    if skills_overlap >= 3:  # Strong overlap
        score += 1
    
    # 13. BERT semantic similarity (weighted, up to 6 points)
    score += bert_score * 6
    
    # ========================================
    # SECTION 4: Behavioral/Preference (+4 points)
    # ========================================
    
    # 14. Summer availability
    if user_row['commit_to_summer'] == True:
        score += 1
    
    # Note: Historical fields not available in this dataset
    # 15-17. Skipping historical application features
    
    # ========================================
    # SECTION 5: Perfect Match Bonus (+2 points)
    # ========================================
    
    # 18. All requirements satisfied
    all_satisfied = all([
        user_row['gpa'] >= job_row['min_gpa'],
        user_row['num_publications'] >= job_row['min_num_publications'],
        user_row['length_of_commitment'] >= job_row['min_length_of_commitment'],
        user_row['hours_per_week'] >= job_row['min_hours_per_week'],
        student_level >= required_level,
        user_row['months_experience'] >= job_row['min_months_experience']
    ])
    if all_satisfied:
        score += 2
    
    return score

def calculate_bert_similarity_and_scores(jobs_csv, users_csv, output_csv):
    """
    Calculate BERT cosine similarity and match scores between each user and all jobs.
    Creates two vectors of length len(jobs) for each user: BERT_similarity and raw_match_score.
    """
    
    print("Loading BERT model (all-mpnet-base-v2)...")
    model = SentenceTransformer('all-mpnet-base-v2')
    
    print("Reading CSV files...")
    jobs_df = pd.read_csv(jobs_csv, keep_default_na=False, na_values=[])
    users_df = pd.read_csv(users_csv, keep_default_na=False, na_values=[])
    
    # Check required columns
    if 'job_llm_output' not in jobs_df.columns:
        raise ValueError("Jobs CSV missing required column: job_llm_output")
    
    required_user_cols = [
        'proj_1', 'proj_2', 'proj_3',
        'extrac_1', 'extrac_2',
        'student_llm_output'
    ]
    for col in required_user_cols:
        if col not in users_df.columns:
            raise ValueError(f"Users CSV missing required column: {col}")
    
    # Fill NaN values
    jobs_df['job_llm_output'] = jobs_df['job_llm_output'].fillna('')
    users_df[required_user_cols] = users_df[required_user_cols].fillna('')
    
    print(f"Encoding {len(jobs_df)} job descriptions...")
    job_embeddings = model.encode(jobs_df['job_llm_output'].tolist())
    
    print(f"Processing {len(users_df)} users...")
    all_similarity_vectors = []
    all_score_vectors = []
    
    for user_idx, user_row in users_df.iterrows():
        # Get user text segments
        projects = [user_row['proj_1'], user_row['proj_2'], user_row['proj_3']]
        extracurriculars = [user_row['extrac_1'], user_row['extrac_2']]
        summary = user_row['student_llm_output']
        
        # Encode user text groups
        project_texts = [t for t in projects if str(t).strip() != '' and str(t).lower() != 'nan']
        extrac_texts = [t for t in extracurriculars if str(t).strip() != '' and str(t).lower() != 'nan']
        
        project_embs = model.encode(project_texts) if project_texts else np.array([])
        extrac_embs = model.encode(extrac_texts) if extrac_texts else np.array([])
        summary_emb = model.encode([summary])
        
        # Average embeddings for groups
        if len(project_embs) > 0:
            project_avg = np.mean(project_embs, axis=0)
        else:
            project_avg = np.zeros(summary_emb.shape[1])
            
        if len(extrac_embs) > 0:
            extrac_avg = np.mean(extrac_embs, axis=0)
        else:
            extrac_avg = np.zeros(summary_emb.shape[1])
        
        # Calculate similarity and score vectors for this user across all jobs
        user_similarity_vector = []
        user_score_vector = []
        
        for job_idx, job_emb in enumerate(job_embeddings):
            job_emb_2d = job_emb.reshape(1, -1)
            
            # Compute cosine similarities for each component
            sim_projects = cosine_similarity([project_avg], job_emb_2d)[0][0]
            sim_extrac = cosine_similarity([extrac_avg], job_emb_2d)[0][0]
            sim_summary = cosine_similarity(summary_emb, job_emb_2d)[0][0]
            
            # Weighted sum (15% projects, 15% extracurriculars, 70% summary)
            weighted_sim = (
                0.15 * sim_projects +
                0.15 * sim_extrac +
                0.7  * sim_summary
            )
            
            user_similarity_vector.append(weighted_sim)
            
            # Calculate match score
            job_row = jobs_df.iloc[job_idx]
            raw_score = calculate_match_score(weighted_sim, user_row, job_row)
            user_score_vector.append(raw_score)
        
        all_similarity_vectors.append(user_similarity_vector)
        all_score_vectors.append(user_score_vector)
        
        if (user_idx + 1) % 5 == 0:
            print(f"Processed {user_idx + 1}/{len(users_df)} users...")
    
    # Create output dataframe
    print("Creating output dataframe...")
    
    # Add columns with lists
    result_df = users_df.copy()
    result_df['BERT_similarity'] = all_similarity_vectors
    result_df['raw_match_score'] = all_score_vectors
    
    # Save results
    result_df.to_csv(output_csv, index=False, na_rep="None")
    
    print(f"\n✅ Completed! Results saved to '{output_csv}'")
    print(f"Created BERT_similarity and raw_match_score columns with {len(jobs_df)} scores per user")
    print(f"Total users processed: {len(users_df)}")
    print(f"\nBERT similarity statistics:")
    flat_sims = [sim for vector in all_similarity_vectors for sim in vector]
    print(f"  Mean: {np.mean(flat_sims):.4f}")
    print(f"  Min: {np.min(flat_sims):.4f}")
    print(f"  Max: {np.max(flat_sims):.4f}")
    print(f"\nRaw match score statistics:")
    flat_scores = [score for vector in all_score_vectors for score in vector]
    print(f"  Mean: {np.mean(flat_scores):.2f}")
    print(f"  Min: {np.min(flat_scores):.2f}")
    print(f"  Max: {np.max(flat_scores):.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Calculate BERT cosine similarity and match scores between users and jobs from separate CSVs'
    )
    parser.add_argument('--jobs', type=str, required=True, help='Jobs CSV file (items.csv with job_llm_output column)')
    parser.add_argument('--users', type=str, required=True, help='Users CSV file (users.csv with student_llm_output column)')
    parser.add_argument('--output', type=str, required=True, help='Output CSV file')
    
    args = parser.parse_args()
    
    calculate_bert_similarity_and_scores(args.jobs, args.users, args.output)