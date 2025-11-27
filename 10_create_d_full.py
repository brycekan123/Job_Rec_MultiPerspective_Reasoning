import pandas as pd
import numpy as np
import ast

# === Config ===
INPUT_CSV = "labelled.csv"
DUSERS_CSV = "d_users.csv"
DJOBS_CSV = "d_jobs.csv"
DFULL_CSV = "d_full.csv"
DFULL_FILTERED_CSV = "d_full_filtered.csv"
np.random.seed(42)

# === Load CSV ===
df = pd.read_csv(INPUT_CSV)

# Parse stringified lists into Python lists
df['label'] = df['label'].apply(ast.literal_eval)
df['raw_match_score'] = df['raw_match_score'].apply(ast.literal_eval)

# === Generate d_users.csv and job_dict for d_jobs.csv ===
pairwise_records = []
job_dict = {}  # job_id -> {user_id: score}

for idx, row in df.iterrows():
    user_id = row['student_id']
    labels = row['label']
    scores = row['raw_match_score']

    positives = [i for i, v in enumerate(labels) if v == 1]
    negatives = [i for i, v in enumerate(labels) if v == 0]

    def append_pair(idx1, idx2):
        # Randomize left/right order
        if np.random.rand() < 0.5:
            j1, j2 = idx1, idx2
            l1, l2 = labels[idx1], labels[idx2]
            s1, s2 = scores[idx1], scores[idx2]
        else:
            j1, j2 = idx2, idx1
            l1, l2 = labels[idx2], labels[idx1]
            s1, s2 = scores[idx2], scores[idx1]

        pairwise_records.append({
            "user_id": user_id,
            "job1": f"J{j1+1:04d}",
            "job2": f"J{j2+1:04d}",
            "label1": l1,
            "label2": l2,
            "score1": s1,
            "score2": s2
        })

        for job_idx, label_val, score_val in [(j1, l1, s1), (j2, l2, s2)]:
            if label_val == 1:
                job_id = f"J{job_idx+1:04d}"
                if job_id not in job_dict:
                    job_dict[job_id] = {}
                if user_id not in job_dict[job_id]:
                    job_dict[job_id][user_id] = score_val

    if positives and negatives:
        for pos_idx in positives:
            for _ in range(3):
                neg_idx = np.random.choice(negatives)
                append_pair(pos_idx, neg_idx)
    elif not positives and len(negatives) >= 2:
        for _ in range(2):
            j1, j2 = np.random.choice(negatives, size=2, replace=True)
            append_pair(j1, j2)
    elif not negatives and len(positives) >= 2:
        for _ in range(2):
            j1, j2 = np.random.choice(positives, size=2, replace=True)
            append_pair(j1, j2)
    else:
        continue

# Save d_users.csv
dusers_df = pd.DataFrame(pairwise_records)
dusers_df.to_csv(DUSERS_CSV, index=False, na_rep="None")
print(f"✅ Saved pairwise user samples to '{DUSERS_CSV}'")

# Generate d_jobs.csv
job_records = []
for job_id, user_score_dict in job_dict.items():
    users = list(user_score_dict.keys())
    scores = list(user_score_dict.values())
    max_idx = np.argmax(scores)
    top_user = users[max_idx]
    top_score = scores[max_idx]
    job_records.append({
        "job_id": job_id,
        "users": users,
        "scores": scores,
        "top_user": top_user,
        "top_score": top_score
    })
djobs_df = pd.DataFrame(job_records)
djobs_df.to_csv(DJOBS_CSV, index=False, na_rep="None")
print(f"✅ Saved job-centric CSV to '{DJOBS_CSV}'")

# === Generate full (user, job) CSV with labels and raw_match_score ===
# Build quick lookup from d_users for scores
user_job_score = {}
for idx, row in dusers_df.iterrows():
    uid = row['user_id']
    for j_col, s_col, l_col in [('job1','score1','label1'), ('job2','score2','label2')]:
        job_id = row[j_col]
        score = row[s_col]
        label = row[l_col]
        user_job_score[(uid, job_id)] = (score, label)

all_users = df['student_id'].tolist()
all_jobs = [f"J{i+1:04d}" for i in range(len(df.iloc[0]['label']))]

full_records = []
for job_id in all_jobs:
    top_user = djobs_df.loc[djobs_df['job_id']==job_id, 'top_user'].values[0]
    for user_id in all_users:
        score, label_pref = user_job_score.get((user_id, job_id), (0.0, 0))
        label_qual = 1 if user_id == top_user else 0
        full_records.append({
            "user_id": user_id,
            "job_id": job_id,
            "raw_match_score": score,
            "label_pref": label_pref,
            "label_qual": label_qual
        })

dfull_df = pd.DataFrame(full_records)
dfull_df.to_csv(DFULL_CSV, index=False, na_rep="None")
print(f"✅ Saved full user-job CSV to '{DFULL_CSV}' with {len(dfull_df)} rows")

# === Filter out (0,0) rows for training-ready CSV ===
dfull_filtered = dfull_df[~((dfull_df['label_pref']==0) & (dfull_df['label_qual']==0))].copy()
dfull_filtered.to_csv(DFULL_FILTERED_CSV, index=False, na_rep="None")
print(f"✅ Saved filtered full CSV to '{DFULL_FILTERED_CSV}' with {len(dfull_filtered)} rows")

# === Sanity Checks ===
print("\n=== Sanity Checks: d_full_filtered.csv ===")
assert dfull_filtered['label_pref'].isin([0,1]).all(), "label_pref invalid values"
assert dfull_filtered['label_qual'].isin([0,1]).all(), "label_qual invalid values"
assert dfull_filtered['job_id'].str.match(r"J\d{4}").all(), "Invalid job_id format"
assert pd.api.types.is_numeric_dtype(dfull_filtered['raw_match_score']), "raw_match_score not numeric"

violations = dfull_filtered[(dfull_filtered['label_qual']==1) & (dfull_filtered['label_pref']==0)]
assert len(violations)==0, "Found rows where label_qual=1 but label_pref=0"
print("✅ All sanity checks passed for d_full_filtered.csv")

# === Dataset Summary Statistics ===
total_rows = len(dfull_filtered)
print("\n=== Dataset Summary ===")
print(f"Total rows (user-job pairs): {total_rows}")

comb_counts = dfull_filtered.groupby(['label_pref','label_qual']).size().reset_index(name='count')
comb_counts['percentage'] = 100 * comb_counts['count'] / total_rows
print("\nCounts and percentages of label combinations:")
print(comb_counts)

print("\nRaw match score statistics:")
print(f"  Mean: {dfull_filtered['raw_match_score'].mean():.4f}")
print(f"  Min: {dfull_filtered['raw_match_score'].min():.4f}")
print(f"  Max: {dfull_filtered['raw_match_score'].max():.4f}")
print(f"  Median: {dfull_filtered['raw_match_score'].median():.4f}")
print(f"  Std: {dfull_filtered['raw_match_score'].std():.4f}")
