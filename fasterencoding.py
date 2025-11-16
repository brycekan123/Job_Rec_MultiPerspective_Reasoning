import pandas as pd
import numpy as np
import ast
import argparse
from tqdm import tqdm

tqdm.pandas()  # enable progress_apply


# ----------------------------
# HELPER FUNCTIONS
# ----------------------------
def safe_eval_list(val):
    """Safely evaluate string representation of list"""
    if pd.isna(val) or val == 'None':
        return []
    if isinstance(val, list):
        return val
    try:
        return ast.literal_eval(val)
    except:
        return []


def multihot_encode_column(df, column_name, prefix=None):
    """Vectorized multi-hot encoding"""
    if prefix is None:
        prefix = column_name

    # Get all unique values
    all_values = set()
    for val in df[column_name]:
        val_list = safe_eval_list(val) if isinstance(val, str) else (val if isinstance(val, list) else [val])
        all_values.update([v for v in val_list if v not in [None, '', 'None']])
    all_values = sorted(list(all_values))
    val_to_idx = {v: i for i, v in enumerate(all_values)}

    # Create NumPy array
    n_rows = len(df)
    n_cols = len(all_values)
    arr = np.zeros((n_rows, n_cols), dtype=np.uint8)

    # Fill array
    for i, val in enumerate(tqdm(df[column_name], desc=f"Multi-hot {column_name}", unit="row")):
        val_list = safe_eval_list(val) if isinstance(val, str) else (val if isinstance(val, list) else [val])
        for v in val_list:
            if v in val_to_idx:
                arr[i, val_to_idx[v]] = 1

    col_names = [f"{prefix}_{v}" for v in all_values]
    return pd.DataFrame(arr, columns=col_names)


def onehot_encode_column(df, column_name, prefix=None):
    """Vectorized one-hot encoding, robust to mixed types"""
    if prefix is None:
        prefix = column_name

    # Convert all non-null values to string for safe sorting
    unique_values = df[column_name].dropna().map(str).unique()
    unique_values = [v for v in unique_values if v not in ['', 'None']]
    unique_values = sorted(unique_values)

    col_to_idx = {v: i for i, v in enumerate(unique_values)}
    arr = np.zeros((len(df), len(unique_values)), dtype=np.uint8)

    for i, val in enumerate(tqdm(df[column_name], desc=f"One-hot {column_name}", unit="row")):
        val_str = str(val)
        if val_str in col_to_idx:
            arr[i, col_to_idx[val_str]] = 1

    col_names = [f"{prefix}_{v}" for v in unique_values]
    return pd.DataFrame(arr, columns=col_names)


def encode_boolean_column(df, column_name):
    """Vectorized boolean encoding"""
    return df[column_name].isin([True, 'True', '1', 1]).astype(int)


def encode_academic_level(df, column_name, prefix=None):
    """Vectorized academic level encoding"""
    if prefix is None:
        prefix = column_name
    level_hierarchy = ['UG1', 'UG2', 'UG3', 'UG4', 'MS1']
    df_levels = pd.get_dummies(df[column_name])
    # ensure all levels exist
    for lvl in level_hierarchy:
        if lvl not in df_levels.columns:
            df_levels[lvl] = 0
    df_levels = df_levels[level_hierarchy]
    df_levels.columns = [f"{prefix}_{lvl}" for lvl in level_hierarchy]
    return df_levels


# ----------------------------
# MAIN PROCESSING FUNCTION
# ----------------------------
def process_combined_data(input_file, output_file):
    print("\n" + "="*60)
    print("PROCESSING COMBINED STUDENT AND JOB DATA")
    print("="*60)

    # Read CSV
    print(f"Reading {input_file}...")
    df = pd.read_csv(input_file)
    print(f"Original shape: {df.shape}")
    print(f"Original columns: {list(df.columns)}")

    student_columns = [
        'masters_major', 'second_major', 'undergrad_major',
        'in_person_commitment', 'commit_to_summer',
        'interests', 'skills', 'academic_level'
    ]

    job_columns = [
        'industry', 'required_skills', 'acceptable_majors',
        'job_in_person_commitment', 'min_academic_level'
    ]

    columns_to_encode = student_columns + job_columns

    # Keep original columns not being encoded
    encoded_df = df[[c for c in df.columns if c not in columns_to_encode]].copy()

    # ----------------------------
    # STUDENT ENCODING
    # ----------------------------
    print("\nEncoding student features...")

    # Single-value one-hot
    for col in ['masters_major', 'second_major', 'undergrad_major', 'in_person_commitment']:
        if col in df.columns:
            encoded_df = pd.concat([encoded_df, onehot_encode_column(df, col, col)], axis=1)

    # Boolean
    if 'commit_to_summer' in df.columns:
        encoded_df['commit_to_summer'] = encode_boolean_column(df, 'commit_to_summer')

    # Academic level
    if 'academic_level' in df.columns:
        encoded_df = pd.concat([encoded_df, encode_academic_level(df, 'academic_level', 'academic_level')], axis=1)

    # Multi-hot
    for col, prefix in [('interests', 'interest'), ('skills', 'skill')]:
        if col in df.columns:
            encoded_df = pd.concat([encoded_df, multihot_encode_column(df, col, prefix)], axis=1)

    # ----------------------------
    # JOB ENCODING
    # ----------------------------
    print("\nEncoding job features...")

    # Single-value one-hot
    for col in ['industry', 'job_in_person_commitment']:
        if col in df.columns:
            encoded_df = pd.concat([encoded_df, onehot_encode_column(df, col, col)], axis=1)

    # Min academic level
    if 'min_academic_level' in df.columns:
        encoded_df = pd.concat([encoded_df, encode_academic_level(df, 'min_academic_level', 'min_academic_level')], axis=1)

    # Multi-hot
    for col, prefix in [('required_skills', 'required_skill'), ('acceptable_majors', 'acceptable_major')]:
        if col in df.columns:
            encoded_df = pd.concat([encoded_df, multihot_encode_column(df, col, prefix)], axis=1)

    # Save
    print(f"\nFinal shape: {encoded_df.shape}")
    print(f"Saving to {output_file}...")
    encoded_df.to_csv(output_file, index=False)

    print("\n" + "="*60)
    print("✓ ENCODING COMPLETE!")
    print("="*60)
    print(f"  Original features: {df.shape[1]}")
    print(f"  Encoded features: {encoded_df.shape[1]}")
    print(f"  Total columns replaced with encoded versions: {len([c for c in columns_to_encode if c in df.columns])}")


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Multi-hot encode combined student and job features')
    parser.add_argument('--input', type=str, default='combined_data.csv',
                        help='Input CSV filename with both student and job data (default: combined_data.csv)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV filename (default: input filename + _onehotenc.csv)')
    
    args = parser.parse_args()

    # If no output is provided, create it from input
    if args.output is None:
        import os
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_onehotenc{ext}"
    
    try:
        process_combined_data(args.input, args.output)
    except Exception as e:
        print(f"\n❌ Error processing data: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("ENCODING COMPLETE")
    print("="*60)
