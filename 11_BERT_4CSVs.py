import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import os

# ======================
# SETTINGS
# ======================
USERS_FILE = 'Final_users.csv'
ITEMS_FILE = 'Final_items.csv'
D_FULL_FILE = 'd_full.csv'
OUTPUT_FOLDER = 'datasets_output'
EMBEDDING_FOLDER = 'embeddings_npy_combined'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(EMBEDDING_FOLDER, exist_ok=True)

USER_COLUMNS = ['student_llm_output', 'proj_1', 'proj_2', 'proj_3', 'extrac_1', 'extrac_2']
ITEM_COLUMN = 'job_llm_output'
TEXT_COLUMNS = USER_COLUMNS + [ITEM_COLUMN]
EMBEDDING_DIM = 768  # mpnet-base dimension

# ======================
# PERMANENTLY RENAME student_id -> user_id
# ======================
for file in [USERS_FILE, D_FULL_FILE]:
    df = pd.read_csv(file)
    if 'student_id' in df.columns:
        df.rename(columns={'student_id': 'user_id'}, inplace=True)
        df.to_csv(file, index=False)
        print(f"Updated {file}: 'student_id' -> 'user_id'")
    else:
        print(f"No 'student_id' column in {file}, nothing changed.")

# ======================
# LOAD CSVs
# ======================
print("\nLoading CSV files...")
users_df = pd.read_csv(USERS_FILE)
items_df = pd.read_csv(ITEMS_FILE)
d_full = pd.read_csv(D_FULL_FILE)

# ======================
# MERGE DATA
# ======================
print("Merging datasets...")
merged = d_full.merge(users_df, on='user_id', how='left')
merged = merged.merge(items_df, on='job_id', how='left')
print(f"Merged shape: {merged.shape}")

# ======================
# CREATE CSV DATASETS
# ======================
print("\nCreating CSV datasets...")

# label_pref
df_pref = merged.copy()
df_pref = df_pref.rename(columns={'label_pref': 'label'})
df_pref = df_pref.drop(columns=['label_qual', 'raw_match_score'], errors='ignore')

# label_qual
df_qual = merged[merged['label_pref'] == 1].copy()
df_qual = df_qual.rename(columns={'label_qual': 'label'})
df_qual = df_qual.drop(columns=['label_pref', 'raw_match_score'], errors='ignore')

# 1. label_pref_text.csv
df_pref_text = df_pref.copy()
df_pref_text[TEXT_COLUMNS] = df_pref_text[TEXT_COLUMNS].fillna('')
df_pref_text.to_csv(os.path.join(OUTPUT_FOLDER, 'label_pref_text.csv'), index=False)

# 2. label_pref_no_text.csv
df_pref_no_text = df_pref.drop(columns=TEXT_COLUMNS, errors='ignore')
df_pref_no_text.to_csv(os.path.join(OUTPUT_FOLDER, 'label_pref_no_text.csv'), index=False)

# 3. label_qual_text.csv
df_qual_text = df_qual.copy()
df_qual_text[TEXT_COLUMNS] = df_qual_text[TEXT_COLUMNS].fillna('')
df_qual_text.to_csv(os.path.join(OUTPUT_FOLDER, 'label_qual_text.csv'), index=False)

# 4. label_qual_no_text.csv
df_qual_no_text = df_qual.drop(columns=TEXT_COLUMNS, errors='ignore')
df_qual_no_text.to_csv(os.path.join(OUTPUT_FOLDER, 'label_qual_no_text.csv'), index=False)

print("✓ 4 CSV datasets created successfully in folder:", OUTPUT_FOLDER)

# ======================
# GENERATE EMBEDDINGS
# ======================
print("\nLoading SentenceTransformer model...")
model = SentenceTransformer('all-mpnet-base-v2')
print("Model loaded successfully!")

# ---- USERS EMBEDDINGS ----
print("\nProcessing user embeddings...")
unique_users = users_df.drop_duplicates('user_id').reset_index(drop=True)
num_users = len(unique_users)
num_user_columns = len(USER_COLUMNS)

user_id_to_index = {uid: idx for idx, uid in enumerate(unique_users['user_id'])}
np.save(os.path.join(EMBEDDING_FOLDER, 'user_id_to_index.npy'), user_id_to_index)
print(f"Saved user_id_to_index.npy mapping for {num_users} users")

user_embeddings_combined = np.zeros((num_users, num_user_columns, EMBEDDING_DIM), dtype=np.float32)

for col_idx, col in enumerate(USER_COLUMNS):
    print(f"  Generating embeddings for {col}...")
    texts = unique_users[col].fillna('').astype(str).tolist()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    user_embeddings_combined[:, col_idx, :] = np.array(embeddings, dtype=np.float32)

np.save(os.path.join(EMBEDDING_FOLDER, 'user_embeddings.npy'), user_embeddings_combined)
print(f"Saved combined user embeddings: {user_embeddings_combined.shape}")

# ---- JOB EMBEDDINGS ----
print("\nProcessing job embeddings...")
unique_jobs = items_df.drop_duplicates('job_id').reset_index(drop=True)
num_jobs = len(unique_jobs)

job_id_to_index = {jid: idx for idx, jid in enumerate(unique_jobs['job_id'])}
np.save(os.path.join(EMBEDDING_FOLDER, 'job_id_to_index.npy'), job_id_to_index)
print(f"Saved job_id_to_index.npy mapping for {num_jobs} jobs")

texts = unique_jobs[ITEM_COLUMN].fillna('').astype(str).tolist()
job_embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
job_embeddings = np.array(job_embeddings, dtype=np.float32)

np.save(os.path.join(EMBEDDING_FOLDER, 'job_embeddings.npy'), job_embeddings)
print(f"Saved job embeddings: {job_embeddings.shape}")

# ======================
# VALIDATION
# ======================
print("\nVALIDATION: Loading embeddings to verify...")
loaded_user_embeddings = np.load(os.path.join(EMBEDDING_FOLDER, 'user_embeddings.npy'))
loaded_user_map = np.load(os.path.join(EMBEDDING_FOLDER, 'user_id_to_index.npy'), allow_pickle=True).item()
test_uid = list(loaded_user_map.keys())[0]
idx = loaded_user_map[test_uid]
print(f"User {test_uid} embedding shape: {loaded_user_embeddings[idx].shape}")  # (6, 768)

loaded_job_embeddings = np.load(os.path.join(EMBEDDING_FOLDER, 'job_embeddings.npy'))
loaded_job_map = np.load(os.path.join(EMBEDDING_FOLDER, 'job_id_to_index.npy'), allow_pickle=True).item()
test_jid = list(loaded_job_map.keys())[0]
idx = loaded_job_map[test_jid]
print(f"Job {test_jid} embedding shape: {loaded_job_embeddings[idx].shape}")  # (768,)

print("\n✓ All embeddings saved and verified successfully!")
