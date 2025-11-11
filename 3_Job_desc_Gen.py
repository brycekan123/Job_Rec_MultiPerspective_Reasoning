import pandas as pd
import re
from pathlib import Path
import torch
from mistral_inference.transformer import Transformer
from mistral_inference.generate import generate
from sentencepiece import SentencePieceProcessor
import argparse


def load_jobs_data(csv_path: str) -> pd.DataFrame:
    """Load jobs data from CSV file"""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Parse lists from string representation if needed
    if isinstance(df['required_skills'].iloc[0], str):
        df['required_skills'] = df['required_skills'].apply(eval)
    if isinstance(df['acceptable_majors'].iloc[0], str):
        df['acceptable_majors'] = df['acceptable_majors'].apply(eval)
    
    print(f"Loaded {len(df)} jobs")
    return df


def load_mistral_model(model_path: str):
    """Load Mistral model and tokenizer"""
    print("\nLoading Mistral-7B model from local path...")
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model path doesn't exist: {model_path}")
    
    try:
        # Load the model in FP16 to save GPU memory
        print("📄 Loading transformer (FP16)...")
        transformer = Transformer.from_folder(model_path, dtype=torch.float16)
        
        # Load tokenizer
        print("📄 Loading tokenizer...")
        tokenizer = SentencePieceProcessor()
        tokenizer.load(str(model_path / "tokenizer.model.v3"))
        
        print("✅ Model and tokenizer loaded!")
        return transformer, tokenizer
        
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")


def generate_job_description(row: pd.Series, transformer, tokenizer) -> str:
    """Generate a single job description"""
    # Format data for prompt
    required_skills_str = ", ".join(row['required_skills'])
    
    prompt = f"""<s>[INST] Generate a brief job description.
Industry: {row['industry']}
Required Skills: {required_skills_str}
Write exactly 3 complete sentences describing the responsibilities and what the candidate will work on. 
Use natural paragraph format, no bullet points or job titles. 
Focus on the tasks and technical work involved. [/INST]"""

    # Tokenize the prompt
    tokens = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    
    # Generate with mistral_inference
    generated_tokens = generate(
        [tokens],
        transformer,
        max_tokens=150,
        temperature=0.7,
        eos_id=tokenizer.eos_id()
    )
    
    # Decode the output
    output = tokenizer.decode(generated_tokens[0])
    
    # Remove the prompt from output if it's included
    if prompt in output:
        output = output.replace(prompt, "")
    
    return output


def generate_job_descriptions(df: pd.DataFrame, transformer, tokenizer) -> pd.DataFrame:
    """Generate job descriptions for all unique jobs"""
    job_descriptions = {}
    unique_jobs = df['job_id'].unique()
    
    print(f"\nGenerating job descriptions for {len(unique_jobs)} unique jobs...")
    
    for idx, row in df.iterrows():
        job_id = row['job_id']
        
        # Skip if we already generated for this job
        if job_id in job_descriptions:
            continue
        
        # Generate description
        description = generate_job_description(row, transformer, tokenizer)
        job_descriptions[job_id] = description
        
        if len(job_descriptions) % 5 == 0:
            print(f"  Generated {len(job_descriptions)}/{len(unique_jobs)} jobs...")
    
    # Map job descriptions to all rows
    df['job_llm_output'] = df['job_id'].map(job_descriptions)
    
    print(f"\n✅ Generated descriptions for {len(job_descriptions)} unique jobs")
    return df


def save_results(df: pd.DataFrame, output_path: str):
    """Save results to CSV"""
    df.to_csv(output_path, index=False, na_rep='None')
    print(f"✅ Saved to {output_path}")


def display_samples(df: pd.DataFrame, num_samples: int = 3):
    """Display sample job descriptions"""
    print("\n" + "="*80)
    print("Sample Job Descriptions:")
    print("="*80)
    
    for i in range(min(num_samples, len(df))):
        print(f"\nJob {df.iloc[i]['job_id']}:")
        print(f"Industry: {df.iloc[i]['industry']}")
        print(f"Required Skills: {', '.join(df.iloc[i]['required_skills'][:5])}")
        print(f"LLM Output: {df.iloc[i]['job_llm_output']}")


def main():
    parser = argparse.ArgumentParser(description='Generate LLM descriptions for jobs')
    parser.add_argument('--input', type=str, required=True, 
                       help='Input jobs CSV filename')
    parser.add_argument('--output', type=str, required=True, 
                       help='Output CSV filename with LLM descriptions')
    parser.add_argument('--model_path', type=str, 
                       default="/u/bkan/mistral_models/7B-Instruct-v0.3",
                       help='Path to Mistral model')
    parser.add_argument('--num_samples', type=int, default=3,
                       help='Number of sample outputs to display')
    args = parser.parse_args()
    
    # Load data
    df = load_jobs_data(args.input)
    
    # Load model
    transformer, tokenizer = load_mistral_model(args.model_path)
    
    # Generate descriptions
    df = generate_job_descriptions(df, transformer, tokenizer)
    
    # Save results
    save_results(df, args.output)
    
    # Display samples
    display_samples(df, args.num_samples)
    
    print("\n" + "="*80)
    print(f"Done! Dataset shape: {df.shape}")
    print("="*80)


if __name__ == "__main__":
    main()