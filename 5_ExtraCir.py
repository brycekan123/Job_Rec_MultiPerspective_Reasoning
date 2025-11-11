import pandas as pd
import torch
from pathlib import Path
from mistral_inference.transformer import Transformer
from mistral_inference.generate import generate
from sentencepiece import SentencePieceProcessor
import argparse


def generate_content(df, student_id, row, content_type, transformer, tokenizer):
    """
    Generate either projects or extracurriculars for a single student.
    
    content_type: 'projects' or 'extracurriculars'
    """
    num_items = 3 if content_type == 'projects' else 2
    prefix = 'proj' if content_type == 'projects' else 'extrac'
    
    # Prepare student context
    if content_type == 'projects':
        masters_major = str(row['masters_major'])
        undergrad_major = str(row['undergrad_major'])
        if masters_major != "None" and undergrad_major != "None":
            major_str = f"{masters_major} (MS), {undergrad_major} (BS)"
        else:
            major_str = masters_major if masters_major != "None" else undergrad_major
        interests = ", ".join(row['interests'])
        skills = ", ".join(row['skills'])  # Use all skills
        
        prompt_template = """
You are generating a single, résumé-style project for a student. 
Each project should be exactly 1 sentence.

Student background:
- Major(s): {major_str}
- Interests: {interests}
- Skills: {skills}

Previous projects (for uniqueness): {prev_text}

Generate a project that is completely different from any previous project.
Make sure to highlight at least one of the student's skills in the project.
Describe what was built/studied, tools/techniques used, and the outcome/achievement.
"""
    else:  # extracurriculars
        # Convert academic level to readable format
        academic_level = row['academic_level']
        if academic_level.startswith('MS'):
            year = academic_level[2:]
            level_text = f"Masters student year {year}"
        elif academic_level.startswith('UG'):
            year = academic_level[2:]
            level_text = f"Undergraduate student year {year}"
        else:
            level_text = academic_level
        
        prompt_template = """
You are generating realistic extracurricular activities for a student. 
Each activity should be exactly 1 sentence describing a role or contribution.

Student background:
- Academic level: {academic_level}

Previous activities (for uniqueness): {prev_text}

Highlight soft skills

Generate exactly 1 activity that is different from any previous activity.
Do not include dates or institutions.

"""
    
    # Generate content
    outputs = []
    for item_num in range(1, num_items + 1):
        for attempt in range(5):
            prev_text = "\n".join(outputs) if outputs else "None"
            
            if content_type == 'projects':
                prompt = prompt_template.format(
                    major_str=major_str,
                    interests=interests,
                    skills=skills,
                    prev_text=prev_text
                )
            else:
                prompt = prompt_template.format(
                    academic_level=level_text,
                    prev_text=prev_text
                )
            
            tokens = tokenizer.encode(prompt, add_bos=False, add_eos=False)
            generated_tokens = generate(
                [tokens],
                transformer,
                max_tokens=60,
                temperature=0.7 + 0.1 * attempt,
                eos_id=tokenizer.eos_id()
            )
            
            decoded_output = tokenizer.decode(generated_tokens[0])
            output = " ".join(decoded_output).strip() if isinstance(decoded_output, list) else decoded_output.strip()
            output = output.replace(prompt, "").strip()
            
            if output not in outputs:
                outputs.append(output)
                break
            else:
                print(f"⚠️ Duplicate detected for student {student_id}, {prefix}_{item_num}, retry ({attempt+1}/5)...")
        else:
            outputs.append(output)
    
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Generate unique LLM project descriptions and extracurriculars for students.")
    parser.add_argument("--input", type=str, required=True, help="Input CSV filename")
    parser.add_argument("--output", type=str, required=True, help="Output CSV filename")
    args = parser.parse_args()

    # Load CSV
    print(f"📄 Loading data from {args.input}...")
    df = pd.read_csv(args.input)
    print(f"✅ Loaded {len(df)} rows with {df['student_id'].nunique()} unique students")

    # Convert lists stored as strings if needed
    for col in ['interests', 'skills']:
        if col in df.columns and isinstance(df[col].iloc[0], str):
            df[col] = df[col].apply(eval)

    # Load Mistral model
    print("\n🚀 Loading Mistral-7B model...")
    model_path = Path("/u/bkan/mistral_models/7B-Instruct-v0.3")
    if not model_path.exists():
        raise FileNotFoundError(f"❌ Model path not found: {model_path}")

    transformer = Transformer.from_folder(model_path, dtype=torch.float16)
    tokenizer = SentencePieceProcessor()
    tokenizer.load(str(model_path / "tokenizer.model.v3"))
    print("✅ Model and tokenizer loaded successfully!")

    # Generate content for unique students
    student_data = {}
    total_students = df['student_id'].nunique()

    print("\n" + "="*60)
    print("GENERATING PROJECTS AND EXTRACURRICULARS")
    print("="*60)

    for idx, row in df.iterrows():
        student_id = row['student_id']
        if student_id in student_data:
            continue

        # Generate projects
        projects = generate_content(df, student_id, row, 'projects', transformer, tokenizer)
        
        # Generate extracurriculars
        extracurriculars = generate_content(df, student_id, row, 'extracurriculars', transformer, tokenizer)
        
        student_data[student_id] = {
            'proj_1': projects[0],
            'proj_2': projects[1],
            'proj_3': projects[2],
            'extrac_1': extracurriculars[0],
            'extrac_2': extracurriculars[1]
        }
        
        # Print first 10 students as they're generated
        if len(student_data) <= 10:
            print(f"\n{'='*80}")
            print(f"Student {len(student_data)}: ID {student_id}")
            print(f"Level: {row['academic_level']} | Major: {row['undergrad_major']}")
            print(f"{'='*80}")
            
            print("\nPROJECTS:")
            print(f"  proj_1: {projects[0]}")
            print(f"  proj_2: {projects[1]}")
            print(f"  proj_3: {projects[2]}")
            
            print("\nEXTRACURRICULARS:")
            print(f"  extrac_1: {extracurriculars[0]}")
            print(f"  extrac_2: {extracurriculars[1]}")
            print()

        if len(student_data) % 5 == 0:
            print(f"\n✅ Generated {len(student_data)}/{total_students} students")

    # Add generated columns to dataframe
    for col in ['proj_1', 'proj_2', 'proj_3', 'extrac_1', 'extrac_2']:
        df[col] = df['student_id'].map(lambda x: student_data[x][col])

    # Save results
    df.to_csv(args.output, index=False, na_rep='None')

    print(f"\n✅ Generated content for {len(student_data)} students")
    print(f"✅ Saved to {args.output}")
    print("\n" + "="*60)
    print("ALL DONE! ✨")
    print("="*60)


if __name__ == "__main__":
    main()