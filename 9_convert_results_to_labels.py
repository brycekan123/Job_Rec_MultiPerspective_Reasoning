import pandas as pd
import ast
import re
import argparse

def parse_numpy_list(list_str):
    """Parse a string containing numpy float32 values into a regular Python list"""
    # Replace np.float32(...) with just the number
    cleaned = re.sub(r'np\.float32\(([-\d.e]+)\)', r'\1', list_str)
    # Now it's a regular list we can parse
    return ast.literal_eval(cleaned)

def convert_scores_to_labels(input_csv, output_csv):
    """
    Convert raw_match_score lists to binary labels.
    Scores > 14 -> 1
    Scores <= 14 -> 0
    """
    
    print(f"Reading {input_csv}...")
    df = pd.read_csv(input_csv)
    
    # Check if raw_match_score column exists
    if 'raw_match_score' not in df.columns:
        raise ValueError("Column 'raw_match_score' not found in CSV")
    
    print("Converting raw_match_score strings to lists...")
    # Convert string representation to actual lists (handling np.float32)
    df['raw_match_score'] = df['raw_match_score'].apply(parse_numpy_list)
    
    # Check length of first row
    first_row_length = len(df.loc[0, 'raw_match_score'])
    print(f"\nLength check: First row has {first_row_length} scores")
    
    if first_row_length != 100:
        print(f"⚠️  WARNING: Expected 100 scores, but found {first_row_length}")
    else:
        print("✓ Confirmed: 100 scores per user")
    
    # Verify all rows have same length
    all_lengths = df['raw_match_score'].apply(len)
    if all_lengths.nunique() > 1:
        print(f"⚠️  WARNING: Inconsistent lengths found: {all_lengths.value_counts().to_dict()}")
    else:
        print(f"✓ All rows have consistent length: {all_lengths.iloc[0]}")
    
    print("\nConverting scores to binary labels (>14 -> 1, <=14 -> 0)...")
    # Convert to binary labels while preserving list order
    df['label'] = df['raw_match_score'].apply(
        lambda scores: [1 if score > 14 else 0 for score in scores]
    )
    
    # Show statistics
    print("\nLabel distribution:")
    all_labels = [label for label_list in df['label'] for label in label_list]
    num_ones = sum(all_labels)
    num_zeros = len(all_labels) - num_ones
    print(f"  Label 1 (score > 14): {num_ones} ({num_ones/len(all_labels)*100:.1f}%)")
    print(f"  Label 0 (score <= 14): {num_zeros} ({num_zeros/len(all_labels)*100:.1f}%)")
    
    # Save results
    print(f"\nSaving to {output_csv}...")
    df.to_csv(output_csv, index=False,na_rep='None')
    
    print(f"✅ Completed! Saved to '{output_csv}'")
    print(f"Total users: {len(df)}")
    print(f"Each user has {len(df.loc[0, 'label'])} labels")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Convert raw_match_score to binary labels (>14 -> 1, <=14 -> 0)'
    )
    parser.add_argument('--input', type=str, required=True, help='Input CSV file with raw_match_score column')
    parser.add_argument('--output', type=str, required=True, help='Output CSV file')
    
    args = parser.parse_args()
    
    convert_scores_to_labels(args.input, args.output)