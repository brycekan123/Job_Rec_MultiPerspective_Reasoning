import pandas as pd

# Read the three CSV files
d_full = pd.read_csv('./data/d_full.csv')
final_users = pd.read_csv('./data/Final_users.csv')
final_items = pd.read_csv('./data/Final_items.csv')

# Strip whitespace from column names (common CSV issue)
d_full.columns = d_full.columns.str.strip()
final_users.columns = final_users.columns.str.strip()
final_items.columns = final_items.columns.str.strip()

# Rename student_id to user_id in Final_users for consistency
final_users = final_users.rename(columns={'student_id': 'user_id'})

# Merge d_full with Final_users on user_id
merged = pd.merge(
    d_full,
    final_users,
    on='user_id',
    how='left'
)

# Merge the result with Final_items on job_id
merged_final = pd.merge(
    merged,
    final_items,
    on='job_id',
    how='left'
)

# Save the merged dataframe to a new CSV
merged_final.to_csv('merged_complete.csv', index=False)

print(f"Merge complete!")
print(f"Original d_full rows: {len(d_full)}")
print(f"Merged CSV rows: {len(merged_final)}")
print(f"Total columns: {len(merged_final.columns)}")
print(f"\nOutput saved to: merged_complete.csv")

# ============================================
# Create datasets with different label columns
# ============================================

# Create dataset with label_pref as label
df_pref = merged_final.copy()
df_pref = df_pref.rename(columns={'label_pref': 'label'})
df_pref = df_pref.drop(columns=['label_qual', 'raw_match_score'])

# Create dataset with label_qual as label
df_qual = merged_final[merged_final['label_pref'] == 1].copy()
df_qual = df_qual.rename(columns={'label_qual': 'label'})
df_qual = df_qual.drop(columns=['label_pref', 'raw_match_score'])

# Save both datasets
df_pref.to_csv('./data/d_full_label_pref.csv', index=False)
df_qual.to_csv('./data/d_full_label_qual.csv', index=False)

print("\n" + "="*50)
print("Label split complete!")
print("="*50)

print(f"\nd_full_label_pref.csv:")
print(f"  Rows: {len(df_pref)}")
print(f"  Columns: {len(df_pref.columns)}")
print(f"  Label class balance:")
label_pref_counts = df_pref['label'].value_counts().sort_index()
for label_value in [0, 1]:
    count = label_pref_counts.get(label_value, 0)
    percentage = (count / len(df_pref)) * 100
    print(f"    Class {label_value}: {count:,} ({percentage:.2f}%)")
print(f"  Class ratio (0:1): {label_pref_counts.get(0, 0) / max(label_pref_counts.get(1, 1), 1):.2f}:1")

print(f"\nd_full_label_qual.csv:")
print(f"  Rows: {len(df_qual)}")
print(f"  Columns: {len(df_qual.columns)}")
print(f"  Label class balance:")
label_qual_counts = df_qual['label'].value_counts().sort_index()
for label_value in [0, 1]:
    count = label_qual_counts.get(label_value, 0)
    percentage = (count / len(df_qual)) * 100
    print(f"    Class {label_value}: {count:,} ({percentage:.2f}%)")
print(f"  Class ratio (0:1): {label_qual_counts.get(0, 0) / max(label_qual_counts.get(1, 1), 1):.2f}:1")

print("\nAll files saved successfully!")