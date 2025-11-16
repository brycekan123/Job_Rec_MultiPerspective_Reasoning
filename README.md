# Student–Job Dataset Generation Pipeline

## Steps
### 1. Generate Students
	python 1_Student_Gen.py --num_students 5000 --output users.csv

### 2. Generate Jobs
	python 2_Job_Gen.py --output items.csv --num_jobs 100 --seed 42

### 3. Generate Job Descriptions (Mistral-7B)
#### Reserve GPU(A100 1 Hour)
	python 3_Job_desc_Gen.py --input jobs.csv --output jobs.csv

### 4. Generate Student Descriptions
#### Reserve GPU(A100 10 hours)

	sbatch /u/bkan/11_9_Gen/4_run.sh
	python -u /u/bkan/11_9_Gen/4_Student_desc_Gen.py \
    --input /u/bkan/11_9_Gen/users.csv \
    --output /u/bkan/11_9_Gen/users_with_projects.csv

### 5. Add Extracurriculars
#### Reserve GPU(A100 20 hours)
	sbatch /u/bkan/11_9_Gen/extraC_batch.sh
	python -u /u/bkan/11_9_Gen/5_ExtraCir.py \
    --input /u/bkan/11_9_Gen/users.csv \
    --output /u/bkan/11_9_Gen/users_with_projects_extrac.csv

### 6. Extract Sentences
	python 6_extract_sentences.py --csv Final_users.csv --col student_llm_output

### 7. Merge Files
	python 7_joinfiles.py

### 8. Compute BERT Scores
#### Reserve GPU(A100 30 mins)
	python3 8_bert_two_csv.py --jobs Final_items.csv --users Final_users.csv --output results.csv

### 9. Threshold and Label
	python3 9_convert_results_to_labels.py --input results.csv --output labeled.csv

### 10. Generate Final Datasets
	python3 10_fullsplit.py
### 11. BERT_4CSVs.py
- Reserve GPU
- Use BERT to generate embeddings for all users and items into .npy file for later and split data into 4 ways: Label_pref and Label_qual with and without text and
	python3 BERT_4CSVs.py
### 12. 12_multihotencodingPERCSV.py
- do this for all 4 csvs to multihot encode
- python3 12_multihotencodingPERCSV.py --input label_pref_no_text.csv


#### Outputs
- D_users.csv
- D_interactions.csv
- D_full.csv
- D_filtered.csv (~22k rows, 100 positives)
## Student-Job Matching Score (raw_match_score)


### Core Requirements (+1 each, up to 7 points)
	•	GPA ≥ min → +1
	•	Publications ≥ min → +1
	•	Commitment length ≥ min → +1
	•	Hours/week ≥ min → +1
	•	Academic level ≥ min → +1
	•	Months experience ≥ min → +1
	•	In-person preference match → +1

### Additional Qualifications (+1 each, up to 3 points)
	•	Undergrad GPA ≥ min → +1
	•	Academic level exceeds minimum → +1
	•	Major matches acceptable → +1

### Overlap & Fit (+1 each, up to 5 points)
	•	Interest matches job industry → +1
	•	Skills overlap ≥1 → +1
	•	Skills overlap ≥3 → +1
	•	BERT similarity weighted ×6 → adds up to 6 points

### Behavioral / Preference (+1 point)
	•	Commit to summer → +1

### Perfect Match Bonus (+2 points)
	•	All core requirements satisfied → +2

### Output per user:
	•	BERT_similarity: cosine similarity per job
	•	raw_match_score: total match score per job

### Usage:
	•	Threshold example: raw_match_score ≥ 14 → label_pref = 1
  
# All datasets:
## Final_users.csv

- All User features
- `Columns: student_id, gpa, months_experience, academic_level, masters_major, second_major, undergrad_gpa, undergrad_major, interests, skills, hours_per_week, length_of_commitment, commit_to_summer, in_person_commitment, num_publications, row_id, student_llm_output, proj_1, proj_2, proj_3, extrac_1, extrac_2`
## Final_items.csv
- All features of jobs
- `Columns: job_id, industry, required_skills, acceptable_majors, min_gpa, min_months_experience, min_academic_level, min_hours_per_week, min_length_of_commitment, job_in_person_commitment, min_num_publications, job_llm_output`

## D_users.csv
- Contains user interactions with both positively and negatively sampled jobs. Positive jobs (label_pref = 1) are those with a raw_match_score ≥ 14, while negatives are randomly selected from those below the threshold.
- Represents the user’s preference perspective toward job applications.
- `Columns: user_id, job1, job2, label1, label2, score1, score2`

## D_items.csv
- Contains all applicants for each job, capturing the job’s perspective in the matching process.
- The applicant with the highest raw_match_score is marked as label_qual = 1, representing the job’s preferred candidate for interview.
- `Columns: job_id, users, raw_match_score, max_user, max_score`

## D_full.csv
- Generates comprehensive dataset across all users and jobs
- `Columns: user_id, job_id, raw_match_score, label_pref, label_qual`

## D_filter.csv
- Filtered dataset excluding rows where both label_pref = 0 and label_qual = 0.
- Represents only interactions where the user showed interest or the job considered the applicant,
- i.e., applications that were actively submitted or evaluated.
- `Columns: user_id, job_id, raw_match_score, label_pref, label_qual`

| label_pref | label_qual | count  | percentage  |
|------------|------------|--------|------------|
| 1          | 0          | 22364  | 99.554843% |
| 1          | 1          | 100    | 0.445157%  |
