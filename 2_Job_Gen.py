import pandas as pd
import numpy as np
import random
import argparse


# Define industries/domains matching student interests
INDUSTRIES = [
    'Applications (Other)',
    'Reinforcement Learning',
    'Theory',
    'NLP',
    'CV',
    'Robotics'
]

# Skills mapped to each industry
SKILLS_BY_INDUSTRY = {
    'Applications (Other)': [
        'Data Analysis', 'Statistical Modeling', 'Time Series Analysis', 'Bioinformatics',
        'Healthcare Analytics', 'Privacy-Preserving ML', 'Differential Privacy', 'Federated Learning',
        'Ethics in AI', 'Fairness in ML', 'Explainable AI', 'Clinical Data Analysis',
        'Genomics', 'Drug Discovery', 'Medical Imaging', 'Signal Processing',
        'Anomaly Detection', 'Causal Inference', 'A/B Testing', 'Experimental Design',
        'Data Privacy', 'HIPAA Compliance', 'Forecasting', 'Epidemiology', 'Survival Analysis'
    ],
    'Reinforcement Learning': [
        'Q-Learning', 'Deep Q-Networks', 'Policy Gradient', 'Actor-Critic', 'PPO',
        'TRPO', 'SAC', 'TD3', 'Multi-Agent RL', 'Inverse RL',
        'Model-Based RL', 'Monte Carlo Methods', 'Temporal Difference', 'OpenAI Gym',
        'Unity ML-Agents', 'Reward Shaping', 'Exploration Strategies', 'DDPG',
        'Bandit Algorithms', 'Markov Decision Process', 'Dynamic Programming', 'Value Iteration',
        'Bellman Equation', 'Off-Policy Learning', 'Experience Replay'
    ],
    'Theory': [
        'Algorithm Design', 'Computational Complexity', 'Optimization Theory', 'Convex Optimization',
        'Linear Algebra', 'Probability Theory', 'Information Theory', 'Statistical Learning Theory',
        'PAC Learning', 'VC Dimension', 'Approximation Algorithms', 'Graph Theory',
        'Combinatorial Optimization', 'Game Theory', 'Online Learning', 'Regret Analysis',
        'Concentration Inequalities', 'High-Dimensional Statistics', 'Random Matrix Theory',
        'Compressed Sensing', 'Sparse Recovery', 'Mathematical Proofs', 'Formal Methods',
        'Theoretical CS', 'Computational Learning Theory'
    ],
    'NLP': [
        'Transformers', 'BERT', 'GPT', 'Text Classification', 'Named Entity Recognition',
        'Sentiment Analysis', 'Machine Translation', 'Question Answering', 'Text Generation',
        'Language Modeling', 'Word Embeddings', 'Attention Mechanisms', 'Seq2Seq',
        'Tokenization', 'POS Tagging', 'Dependency Parsing', 'Information Extraction',
        'Topic Modeling', 'Document Clustering', 'Text Summarization', 'Speech Recognition',
        'Dialog Systems', 'Chatbots', 'Prompt Engineering', 'Fine-tuning LLMs'
    ],
    'CV': [
        'Convolutional Neural Networks', 'Object Detection', 'Image Segmentation', 'YOLO',
        'R-CNN', 'Mask R-CNN', 'Image Classification', 'Transfer Learning', 'ResNet',
        'VGG', 'Inception', 'EfficientNet', 'Data Augmentation', 'GAN', 'VAE',
        'Image Generation', 'Style Transfer', 'Super Resolution', 'Pose Estimation',
        'Facial Recognition', 'OCR', '3D Vision', 'Stereo Vision', 'SLAM',
        'Point Cloud Processing'
    ],
    'Robotics': [
        'ROS', 'Motion Planning', 'Path Planning', 'SLAM', 'Localization',
        'Sensor Fusion', 'Computer Vision for Robotics', 'Control Systems', 'PID Control',
        'Inverse Kinematics', 'Forward Kinematics', 'Trajectory Optimization', 'Manipulation',
        'Grasping', 'Navigation', 'Obstacle Avoidance', 'State Estimation', 'Kalman Filters',
        'Particle Filters', 'Gazebo Simulation', 'V-REP', 'MuJoCo', 'Robot Learning',
        'Imitation Learning', 'Dynamics Modeling'
    ]
}

def generate_min_gpa():
    """Generate minimum GPA requirement - range from 2.0 to 3.8"""
    return round(random.uniform(2.0, 3.8), 2)

def generate_min_experience():
    """Generate minimum months of experience - range from 0 to 36"""
    return random.randint(0, 36)

def generate_min_academic_level():
    """Generate minimum academic level - excludes MS2 to be lower than student range"""
    levels = ['UG1', 'UG2', 'UG3', 'UG4', 'MS1']
    return random.choice(levels)

def get_required_skills(industry, num_skills=10):
    """Get required skills randomly from the industry's skill pool"""
    available_skills = SKILLS_BY_INDUSTRY[industry]
    num_to_select = min(num_skills, len(available_skills))
    return random.sample(available_skills, num_to_select)

def generate_min_hours_per_week():
    """Generate minimum hours per week - range from 1 to 40"""
    return random.randint(1, 40)

def generate_min_length_of_commitment():
    """Generate minimum length of commitment - 80% at 1 or 2, rest at 3 or 4"""
    if random.random() < 0.8:
        return random.choice([1, 2])
    else:
        return random.choice([3, 4])

def generate_in_person_commitment():
    """Generate in-person commitment requirement"""
    return random.choice(['In Person', 'Online', 'Hybrid', 'No Preference'])

def generate_min_num_publications():
    """Generate minimum number of publications - range from 0 to 2"""
    return random.randint(0, 2)

def get_acceptable_majors(industry):
    """Get list of acceptable majors based on job industry"""
    
    if industry == 'Applications (Other)':
        # Random sample (uniform) for Applications (Other)
        all_majors = ['Computer Science', 'Applied Data Science', 'Electrical Engineering', 
                     'Applied Math', 'Statistics', 'Economics', 'Quantitative Biology']
        return random.sample(all_majors, 3)
    else:
        # For technical industries (RL, Theory, NLP, CV, Robotics), use weighted sampling
        technical_majors = ['Computer Science', 'Applied Data Science', 'Electrical Engineering', 
                           'Applied Math', 'Statistics']
        weights = [0.6, 0.1, 0.2, 0.05, 0.05]
        
        # Weighted sampling without replacement
        return [str(x) for x in np.random.choice(technical_majors, size=3, replace=False, p=weights)]

def generate_job(job_id):
    """Generate a single job posting"""
    industry = random.choice(INDUSTRIES)
    
    job = {
        'job_id': job_id,
        'industry': industry,
        'required_skills': get_required_skills(industry),
        'acceptable_majors': get_acceptable_majors(industry), 
        'min_gpa': generate_min_gpa(),
        'min_months_experience': generate_min_experience(),
        'min_academic_level': generate_min_academic_level(),
        'min_hours_per_week': generate_min_hours_per_week(),
        'min_length_of_commitment': generate_min_length_of_commitment(),
        'job_in_person_commitment': generate_in_person_commitment(),
        'min_num_publications': generate_min_num_publications(),
    }
    
    return job


# Main execution
if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate job data')
    parser.add_argument('--output', type=str, required=True, help='Output job CSV filename')
    parser.add_argument('--num_jobs', type=int, default=50, help='Number of jobs to generate (default: 50)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Generate jobs
    print(f"Generating {args.num_jobs} jobs...")
    jobs = []
    for i in range(args.num_jobs):
        job_id = f'J{str(i+1).zfill(4)}'
        jobs.append(generate_job(job_id))
    
    final_df = pd.DataFrame(jobs)
    
    # Display summary
    print("\n" + "="*50)
    print("JOB DATASET SUMMARY")
    print("="*50)
    print(f"\nDataset Shape: {final_df.shape}")
    print(f"Total Jobs: {len(final_df)}")
    
    print("\n\nJob Feature Statistics:")
    print(f"Min GPA - Mean: {final_df['min_gpa'].mean():.2f}, Range: [{final_df['min_gpa'].min():.2f}, {final_df['min_gpa'].max():.2f}]")
    print(f"Min Experience - Mean: {final_df['min_months_experience'].mean():.2f}, Range: [{final_df['min_months_experience'].min()}, {final_df['min_months_experience'].max()}]")
    print(f"Min Hours/Week - Mean: {final_df['min_hours_per_week'].mean():.2f}, Range: [{final_df['min_hours_per_week'].min()}, {final_df['min_hours_per_week'].max()}]")
    
    print("\n\nIndustry Distribution:")
    print(final_df['industry'].value_counts())
    
    print("\n\nMin Academic Level Distribution:")
    print(final_df['min_academic_level'].value_counts())
    
    print("\n\nJob In-Person Commitment Distribution:")
    print(final_df['job_in_person_commitment'].value_counts())
    
    print("\n\nMin Length of Commitment Distribution:")
    print(final_df['min_length_of_commitment'].value_counts())
    
    print("\n\nMin Publications Distribution:")
    print(final_df['min_num_publications'].value_counts())
    
    print("\n\nTop 20 Required Skills:")
    skill_counts = {}
    for skills_list in final_df['required_skills']:
        for skill in skills_list:
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
    for skill, count in sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:20]:
        print(f"{skill}: {count}")
    
    # Sample jobs
    print("\n\nSample Jobs (first 5 rows):")
    print(final_df[['job_id', 'industry', 'min_gpa', 'min_months_experience']].head())
    
    # Save to CSV
    final_df.to_csv(args.output, index=False)
    print("\n\n" + "="*50)
    print(f"Dataset saved to '{args.output}'")
    print("="*50)