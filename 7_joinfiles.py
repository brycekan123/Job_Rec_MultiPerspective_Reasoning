import pandas as pd

# Load both CSVs
df_extra = pd.read_csv("users_with_projects_extrac.csv")
df_desc = pd.read_csv("users_with_desc.csv")

# Select only the columns to transfer + the join column
cols_to_transfer = ["row_id", "proj_1", "proj_2", "proj_3", "extrac_1", "extrac_2"]
df_extra = df_extra[cols_to_transfer]

# Merge on row_id
merged = pd.merge(df_desc, df_extra, on="row_id", how="left")

# Save the merged file
merged.to_csv("users_with_desc_merged.csv", index=False,na_rep="None")

print("✅ Merged file saved as users_with_desc_merged.csv")