import pandas as pd
import re
from pathlib import Path
import torch
from mistral_inference.transformer import Transformer
from mistral_inference.generate import generate
from sentencepiece import SentencePieceProcessor
import argparse


def generate_student_projects(input_csv='users.csv', 
                               output_csv='users_with_projects.csv'):
    """
    Load student CSV and generate unique project descriptions for each student.
    Ensures no duplicate projects across students.
    """
    # Load the data
    print(f"Loading data from {input_csv}...")
    df = pd.read_csv(input_csv)
    
    # Parse lists from string representation if needed
    if isinstance(df['interests'].iloc[0], str):
        df['interests'] = df['interests'].apply(eval)
    if isinstance(df['skills'].iloc[0], str):
        df['skills'] = df['skills'].apply(eval)
    
    print(f"Loaded {len(df)} students")
    
    # Load model from local path
    print("\nLoading Mistral-7B model from local path...")
    model_path = Path("/u/bkan/mistral_models/7B-Instruct-v0.3")
    
    if not model_path.exists():
        print(f"❌ Model path doesn't exist: {model_path}")
        return
    
    try:
        # Load the model in FP16 to save GPU memory
        print("📄 Loading transformer (FP16)...")
        transformer = Transformer.from_folder(model_path, dtype=torch.float16)
        
        # Load tokenizer
        print("📄 Loading tokenizer...")
        tokenizer = SentencePieceProcessor()
        tokenizer.load(str(model_path / "tokenizer.model.v3"))
        
        print("✅ Model and tokenizer loaded!")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Track generated projects to ensure uniqueness
    generated_projects = set()
    
    print("\nGenerating unique project descriptions...")
    student_projects = []
    
    for idx, row in df.iterrows():
        max_attempts = 5  # Try up to 5 times to get a unique project
        attempt = 0
        unique_project = None
        
        while attempt < max_attempts:
            # Format data for prompt
            interests_str = ", ".join(row['interests'])
            skills_str = ", ".join(row['skills'])  # Use all skills
            
            # Handle major - masters_major takes priority if not None
            masters = str(row['masters_major'])
            undergrad = str(row['undergrad_major'])
            
            if masters != 'None' and masters != 'nan':
                major = masters
            else:
                major = undergrad
            
            # Convert academic level to readable format
            academic_level = row['academic_level']
            if academic_level.startswith('MS'):
                year = academic_level[2:]  # Extract year number
                level_text = f"Masters student year {year}"
            elif academic_level.startswith('UG'):
                year = academic_level[2:]  # Extract year number
                level_text = f"Undergraduate student year {year}"
            else:
                level_text = academic_level
            
            # Add variation to prompt based on attempt number to get different outputs
            variation = f" Focus on project #{attempt + 1}." if attempt > 0 else ""
            
            prompt = f"""<s>[INST] Generate a brief research project description for a resume.

Student: {level_text} in {major}
Research Interests: {interests_str}
Technical Skills: {skills_str}{variation}

Write exactly 3 complete sentences describing a realistic research project they worked on. Use natural paragraph format, no bullet points. Focus on what they built/analyzed and the impact. [/INST]"""

            # Tokenize the prompt
            tokens = tokenizer.encode(prompt, add_bos=False, add_eos=False)
            
            # Generate with mistral_inference
            generated_tokens = generate(
                [tokens],
                transformer,
                max_tokens=150,
                temperature=0.7 + (attempt * 0.1),  # Increase temperature for more variation
                eos_id=tokenizer.eos_id()
            )
            
            # Decode the output
            decoded_output = tokenizer.decode(generated_tokens[0])
            
            # Handle if decode returns a list (convert to string)
            if isinstance(decoded_output, list):
                output = decoded_output[0] if decoded_output else ""
            else:
                output = decoded_output
            
            # Remove the prompt from output if it's included
            if prompt in output:
                output = output.replace(prompt, "")
            
            # Check if this project is unique
            if output not in generated_projects:
                unique_project = output
                generated_projects.add(output)
                break
            
            attempt += 1
            print(f"  ⚠️ Duplicate detected for student {idx + 1}, retrying (attempt {attempt + 1}/{max_attempts})...")
        
        # If we couldn't get a unique project after max attempts, use the last one anyway
        if unique_project is None:
            unique_project = output
            print(f"  ⚠️ Using non-unique project for student {idx + 1} after {max_attempts} attempts")
        
        student_projects.append(unique_project)
        
        # Print first 10 generated projects with their prompts
        if idx < 10:
            print(f"\n{'='*80}")
            print(f"Student {idx + 1} - Prompt:")
            print(f"{'='*80}")
            print(prompt)
            print(f"\n{'='*80}")
            print(f"Student {idx + 1} - Generated Project:")
            print(f"{'='*80}")
            print(unique_project)
            print()
        
        # After first 10, just show progress every 5 students
        elif (idx + 1) % 5 == 0:
            print(f"  Generated {idx + 1}/{len(df)} projects... ({len(generated_projects)} unique)")
    
    # Add projects to dataframe
    df['student_llm_output'] = student_projects
    
    print(f"\n✅ Generated projects for {len(df)} students")
    print(f"✅ Total unique projects: {len(generated_projects)}/{len(df)}")
    
    # Save output
    df.to_csv(output_csv, index=False, na_rep='None')
    print(f"✅ Saved to {output_csv}")
    
    # Show sample projects
    print("\n" + "="*80)
    print("Sample Projects:")
    print("="*80)
    for i in range(min(5, len(df))):
        print(f"\nStudent {i + 1} ({df.iloc[i]['academic_level']} in {df.iloc[i]['undergrad_major']}):")
        print(f"Interests: {', '.join(df.iloc[i]['interests'])}")
        print(f"LLM Output: {df.iloc[i]['student_llm_output']}")
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate unique LLM project descriptions for students')
    parser.add_argument('--input', type=str, default='users.csv', help='Input users CSV filename')
    parser.add_argument('--output', type=str, default='users_with_projects.csv', help='Output CSV filename with project descriptions')
    args = parser.parse_args()
    
    df = generate_student_projects(
        input_csv=args.input,
        output_csv=args.output
    )
    print("\n" + "="*80)
    print(f"Done! Dataset shape: {df.shape}")
    print("="*80)