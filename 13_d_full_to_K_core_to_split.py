import pandas as pd
import numpy as np
import os

print("=" * 80)
print("FULL PIPELINE: D_FULL → K-CORE FILTERING → TRAIN/VALID/TEST SPLITS")
print("=" * 80)

# -------------------------
# Configuration
# -------------------------
INPUT_FILE = "d_full.csv"
OUTPUT_DIR = "split_data"
K_CORE = 5  # Minimum positive interactions per user
VALID_RATIO = 0.1  # 10% of each user's interactions for validation
TEST_RATIO = 0.2   # 20% of each user's interactions for test
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# STEP 1: Load d_full and filter to positive interactions
# -------------------------
print("\n" + "=" * 80)
print("STEP 1: LOADING AND FILTERING TO POSITIVE INTERACTIONS")
print("=" * 80)
print(f"Loading {INPUT_FILE}...")
d_full = pd.read_csv(INPUT_FILE)
print(f"Total interactions: {len(d_full)}")
print(f"Positive interactions (label_pref=1): {(d_full['label_pref'] == 1).sum()}")

# Keep only positive interactions
positive_only = d_full[d_full['label_pref'] == 1][['user_id', 'job_id', 'label_pref', 'label_qual']].copy()
print(f"Positive-only dataset: {len(positive_only)} interactions")
print(f"Unique users: {positive_only['user_id'].nunique()}")
print(f"Unique jobs: {positive_only['job_id'].nunique()}")

# -------------------------
# STEP 2: Count positive interactions per user
# -------------------------
print("\n" + "=" * 80)
print("STEP 2: ANALYZING USER INTERACTION COUNTS")
print("=" * 80)
user_positive_counts = positive_only.groupby('user_id').size()
print(f"Total users: {len(user_positive_counts)}")
print(f"Min interactions per user: {user_positive_counts.min()}")
print(f"Max interactions per user: {user_positive_counts.max()}")
print(f"Mean interactions per user: {user_positive_counts.mean():.2f}")

users_less_than_k = (user_positive_counts < K_CORE).sum()
users_k_or_more = (user_positive_counts >= K_CORE).sum()

print(f"\nDistribution (K={K_CORE}):")
print(f"  Users with < {K_CORE} positive interactions: {users_less_than_k}")
print(f"  Users with ≥ {K_CORE} positive interactions: {users_k_or_more}")

# -------------------------
# STEP 3: Apply K-core filtering
# -------------------------
print("\n" + "=" * 80)
print(f"STEP 3: APPLYING K-CORE FILTERING (K={K_CORE})")
print("=" * 80)
users_with_k_or_more = set(user_positive_counts[user_positive_counts >= K_CORE].index)
users_with_exactly_k = set(user_positive_counts[user_positive_counts == K_CORE].index)

k_or_more = positive_only[positive_only['user_id'].isin(users_with_k_or_more)].copy()
exactly_k = positive_only[positive_only['user_id'].isin(users_with_exactly_k)].copy()

print(f"After K-core filtering:")
print(f"  K or more: {len(k_or_more)} interactions from {len(users_with_k_or_more)} users")
print(f"  Exactly K: {len(exactly_k)} interactions from {len(users_with_exactly_k)} users")

# Save both datasets for reference
k_or_more_file = os.path.join(OUTPUT_DIR, 'positive_only_k_or_more.csv')
exactly_k_file = os.path.join(OUTPUT_DIR, 'positive_only_exactly_5.csv')

k_or_more.to_csv(k_or_more_file, index=False)
exactly_k.to_csv(exactly_k_file, index=False)

print(f"\n✅ Saved intermediate files:")
print(f"   {k_or_more_file}")
print(f"   {exactly_k_file}")

# -------------------------
# STEP 4: Filter users with at least 3 interactions (for splitting)
# -------------------------
print("\n" + "=" * 80)
print("STEP 4: PREPARING FOR TRAIN/VALID/TEST SPLIT")
print("=" * 80)
interactions_per_user = k_or_more.groupby('user_id').size()

# Need at least 3 interactions per user for train/valid/test split
users_with_enough_data = interactions_per_user[interactions_per_user >= 3].index
df_filtered = k_or_more[k_or_more['user_id'].isin(users_with_enough_data)]

if len(df_filtered) < len(k_or_more):
    removed = len(k_or_more) - len(df_filtered)
    removed_users = len(interactions_per_user) - len(users_with_enough_data)
    print(f"⚠️  Filtered out {removed} interactions from {removed_users} users with <3 interactions")
    k_or_more = df_filtered
else:
    print("✅ All users have ≥3 interactions")

print(f"Final dataset: {len(k_or_more)} interactions from {k_or_more['user_id'].nunique()} users")

# -------------------------
# STEP 5: Split per user into train/valid/test
# -------------------------
print("\n" + "=" * 80)
print("STEP 5: SPLITTING INTO TRAIN/VALID/TEST")
print("=" * 80)

train_list = []
valid_list = []
test_list = []

for user_id, user_data in k_or_more.groupby('user_id'):
    # Shuffle user's interactions with fixed random state
    user_data = user_data.sample(frac=1, random_state=RANDOM_STATE)
    n = len(user_data)
    
    # Calculate split sizes
    n_valid = max(1, int(n * VALID_RATIO))
    n_test = max(1, int(n * TEST_RATIO))
    n_train = n - n_valid - n_test
    
    # Ensure at least 1 interaction in train
    if n_train < 1:
        n_train = max(1, n - 2)
        n_valid = 1
        n_test = 1 if n > 2 else 0
    
    # Split the data
    train_list.append(user_data.iloc[:n_train])
    valid_list.append(user_data.iloc[n_train:n_train+n_valid])
    if n_test > 0:
        test_list.append(user_data.iloc[n_train+n_valid:])

# Concatenate all splits
df_train = pd.concat(train_list, ignore_index=True)
df_valid = pd.concat(valid_list, ignore_index=True)
df_test = pd.concat(test_list, ignore_index=True)

print(f"Split complete:")

# -------------------------
# STEP 6: Verify splits
# -------------------------
print("\n" + "=" * 80)
print("STEP 6: VERIFYING SPLITS")
print("=" * 80)
print(f"Train: {len(df_train)} interactions, {df_train['user_id'].nunique()} users")
print(f"Valid: {len(df_valid)} interactions, {df_valid['user_id'].nunique()} users")
print(f"Test:  {len(df_test)} interactions, {df_test['user_id'].nunique()} users")

# Check for data leakage (same user-job pairs across splits)
train_pairs = set(zip(df_train['user_id'], df_train['job_id']))
valid_pairs = set(zip(df_valid['user_id'], df_valid['job_id']))
test_pairs = set(zip(df_test['user_id'], df_test['job_id']))

overlap_train_valid = train_pairs & valid_pairs
overlap_train_test = train_pairs & test_pairs
overlap_valid_test = valid_pairs & test_pairs

if len(overlap_train_valid) > 0 or len(overlap_train_test) > 0 or len(overlap_valid_test) > 0:
    print("\n⚠️  WARNING: Data leakage detected!")
else:
    print("\n✅ No data leakage - all splits are disjoint")

# -------------------------
# STEP 7: Save splits
# -------------------------
print("\n" + "=" * 80)
print("STEP 7: SAVING SPLIT FILES")
print("=" * 80)

train_file = os.path.join(OUTPUT_DIR, 'train.csv')
valid_file = os.path.join(OUTPUT_DIR, 'valid.csv')
test_file = os.path.join(OUTPUT_DIR, 'test.csv')

df_train.to_csv(train_file, index=False)
df_valid.to_csv(valid_file, index=False)
df_test.to_csv(test_file, index=False)

print(f"✅ Saved {train_file}")
print(f"✅ Saved {valid_file}")
print(f"✅ Saved {test_file}")

# -------------------------
# FINAL SUMMARY
# -------------------------
print("\n" + "=" * 80)
print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 80)
print(f"\nInput: {INPUT_FILE}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"\nFiles created:")
print(f"  - {k_or_more_file}")
print(f"  - {exactly_k_file}")
print(f"  - {train_file}")
print(f"  - {valid_file}")
print(f"  - {test_file}")
print(f"\nFinal counts:")
print(f"  Train: {len(df_train)} interactions")
print(f"  Valid: {len(df_valid)} interactions")
print(f"  Test:  {len(df_test)} interactions")
print("=" * 80)
