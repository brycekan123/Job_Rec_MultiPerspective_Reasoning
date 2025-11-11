import pandas as pd
import re
import argparse

def extract_sentences(text):
    """Extract all complete sentences from text."""
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string and remove \n characters
    cleaned = str(text).replace('\\n', ' ').replace('\n', ' ')
    
    # Remove extra whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    # Remove leading/trailing quotes and brackets
    cleaned = re.sub(r'^[\[\'"]+|[\]\'"]+$', '', cleaned)
    
    # Cut off everything after [INST] if it exists
    if '[INST]' in cleaned:
        cleaned = cleaned.split('[INST]')[0].strip()
    
    # Simple split on periods
    sentences = cleaned.split('.')
    
    # Filter out empty strings and strip whitespace
    # Only keep sentences that look complete (have some reasonable length)
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
    
    # If no sentences found, return empty
    if not sentences:
        return ''
    
    # Join all sentences
    extracted = '. '.join(sentences)
    
    # Add final period if not present
    if extracted and not extracted.endswith('.'):
        extracted += '.'
    
    return extracted

def process_sentences(csv_file, column_name):
    """Extract all complete sentences from specified column and replace it."""
    # Read the CSV file
    df = pd.read_csv(csv_file, keep_default_na=False, na_values=[''])
    
    # Check if column exists
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in CSV. Available columns: {list(df.columns)}")
    
    # Replace column with cleaned sentences
    df[column_name] = df[column_name].apply(extract_sentences)
    
    # Overwrite the same CSV file
    df.to_csv(csv_file, index=False, na_rep='None')
    
    print("Processing complete!")
    print(f"Processed {len(df)} rows")
    print(f"Extracted all complete sentences and replaced column: {column_name}")
    print(f"Updated file: {csv_file}")
    print("\n=== Sample output (first row) ===")
    print(df[column_name].iloc[0])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract all complete sentences from a column in CSV')
    parser.add_argument('--csv', type=str, required=True, help='CSV filename to process')
    parser.add_argument('--column', type=str, required=True, help='Column name to extract sentences from')
    args = parser.parse_args()
    
    process_sentences(args.csv, args.column)