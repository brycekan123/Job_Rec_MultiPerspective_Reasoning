import pandas as pd
import numpy as np
import random
import argparse


# Define interest domains and corresponding skills
INTEREST_DOMAINS = [
    'Applications (Other)',  # Bio, Privacy, Ethics, Time series
    'Reinforcement Learning',
    'Theory',
    'NLP',
    'CV',
    'Robotics'
]

# Skills mapped to each interest domain (25 skills per domain, pick 5)
SKILLS_BY_DOMAIN = {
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

def weighted_random_choice(options, weights):
    """Select a random option based on weights"""
    return random.choices(options, weights=weights, k=1)[0]

def generate_gpa():
    """Generate GPA - 90% between 2.5-4.0, 10% between 2.0-2.5"""
    if random.random() < 0.9:
        return round(random.uniform(2.5, 4.0), 2)
    else:
        return round(random.uniform(2.0, 2.5), 2)

def get_masters_major(academic_level):
    """Get masters major based on academic level"""
    if academic_level in ['MS1', 'MS2']:
        majors = ['Computer Science', 'Applied Data Science', 'Electrical Engineering', 
                  'Applied Math', 'Statistics', 'Economics', 'Quantitative Biology']
        weights = [0.6, 0.1, 0.2, 0.025, 0.025, 0.025, 0.025]
        return weighted_random_choice(majors, weights)
    return 'None'

def get_second_major(academic_level, masters_major):
    """Get second major with specified distribution, ensuring it differs from masters major"""
    # If undergrad, return None
    if academic_level not in ['MS1', 'MS2']:
        return 'None'
    
    # If no masters major, return None
    if masters_major == 'None':
        return 'None'
    
    rand = random.random()
    
    if rand < 0.6:
        # 60% chance: choose from [Applied Math, Stats, Econ, Quant Bio, None]
        # 80% of this 60% should be None
        if random.random() < 0.8:
            second = 'None'
        else:
            # 20% of the 60%: choose from the four majors
            second = random.choice(['Applied Math', 'Statistics', 'Economics', 'Quantitative Biology'])
    elif rand < 0.8:
        # 20% chance
        second = 'Applied Data Science'
    elif rand < 0.9:
        # 10% chance
        second = 'Computer Science'
    else:
        # 10% chance
        second = 'Electrical Engineering'
    
    # If second major is same as masters major, return None instead
    if second == masters_major:
        return 'None'
    
    return second

def get_undergrad_major():
    """Get undergrad major with specified probabilities"""
    majors = ['Computer Science', 'Applied Data Science', 'Electrical Engineering', 
              'Applied Math', 'Statistics', 'Economics', 'Quantitative Biology']
    weights = [0.6, 0.1, 0.2, 0.025, 0.025, 0.025, 0.025]
    return weighted_random_choice(majors, weights)

def get_interests():
    """Randomly select 1-3 interest domains"""
    num_interests = random.randint(1, 3)
    return random.sample(INTEREST_DOMAINS, num_interests)

def get_skills(interests):
    """
    Get exactly 10 skills total, distributed across the interest domains
    Skills are randomly selected from the corresponding domain lists
    """
    all_skills = []
    
    # Get all available skills from all interest domains
    available_skills = []
    for interest in interests:
        available_skills.extend(SKILLS_BY_DOMAIN[interest])
    
    # Remove duplicates if any
    available_skills = list(set(available_skills))
    
    # Randomly select 10 skills from the available pool
    num_skills_to_select = min(10, len(available_skills))
    selected_skills = random.sample(available_skills, num_skills_to_select)
    
    return selected_skills

# TODO: Project/Research Areas - Requires LLM (Mistral-7B or similar)
# Implementation approach:
# 1. Use multi-turn prompting with skills, interests, and major as context
# 2. Generate 2-3 realistic project descriptions (resume-style)
# 3. Consider using sentence-transformers for embeddings
# Example prompt: "Generate a research project description for a {academic_level} student 
#                  majoring in {major} with interests in {interests} and skills in {skills}"


def get_hours_per_week():
    """Generate hours per week - 60% between 8-20 hours, 40% between 1-40"""
    if random.random() < 0.6:
        return random.randint(8, 20)
    else:
        return random.randint(1, 40)

def get_length_of_commitment():
    """Generate length of commitment in months"""
    return random.choice([1, 2, 3, 4])

def get_commit_to_summer():
    """Generate summer commitment - True or False"""
    return random.choice([True, False])

def get_in_person_commitment():
    """Generate in-person commitment preference"""
    return random.choice(['In Person', 'Online', 'No Preference'])

def get_num_publications():
    """Generate number of publications (0-4)"""
    return random.randint(0, 4)

def generate_student(student_id):
    """Generate a single student's features"""
    academic_levels = ['UG1', 'UG2', 'UG3', 'UG4', 'MS1', 'MS2']
    level = random.choice(academic_levels)
    
    masters_major = get_masters_major(level)
    interests = get_interests()
    skills = get_skills(interests)
    
    student = {
        'student_id': student_id,
        'gpa': generate_gpa(),
        'months_experience': random.randint(0, 60),
        'academic_level': level,
        'masters_major': masters_major,
        'second_major': get_second_major(level, masters_major),
        'undergrad_gpa': generate_gpa(),
        'undergrad_major': get_undergrad_major(),
        'interests': interests,  # List of 1-3 domains
        'skills': skills,  # List of exactly 10 skills
        'hours_per_week': get_hours_per_week(),  # 1-40, 60% in 8-20
        'length_of_commitment': get_length_of_commitment(),  # 1, 2, 3, or 4 months
        'commit_to_summer': get_commit_to_summer(),  # True or False
        'in_person_commitment': get_in_person_commitment(),  # In Person, Online, No Preference
        'num_publications': get_num_publications(),  # 0-4
        # 'projects': None,  # TODO: Implement with LLM
        # 'historical_applications': []  # TODO: Implement after job features
    }
    
    return student

def generate_dataset(num_students):
    """
    Generate synthetic dataset with unique students only
    
    Parameters:
    - num_students: Total number of unique students to generate
    
    Returns:
    - DataFrame with student features
    """
    
    dataset = []
    
    for student_num in range(1, num_students + 1):
        student_id = f'S{str(student_num).zfill(4)}'
        student_data = generate_student(student_id)
        student_data['row_id'] = student_num
        dataset.append(student_data)
    
    # Convert to DataFrame
    df = pd.DataFrame(dataset)
    
    return df

# Generate the dataset
parser = argparse.ArgumentParser(description='Generate synthetic student data')
parser.add_argument('--num_students', type=int, required=True, help='Number of unique students to generate')
parser.add_argument('--output', type=str, required=True, help='Output CSV filename')
parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
args = parser.parse_args()

# Set random seed
np.random.seed(args.seed)
random.seed(args.seed)

# Generate the dataset
df = generate_dataset(args.num_students)

# Display summary
print("Dataset Shape:", df.shape)
print("\nFirst 10 rows:")
print(df.head(10))

print("\n\nStudent Distribution (how many times each student appears):")
print(df['student_id'].value_counts().head(10))

print("\n\nFeature Statistics:")
print(df.describe())

print("\n\nCategorical Feature Distributions:")
print("\nAcademic Level:")
print(df['academic_level'].value_counts())

print("\n\nMasters Major:")
print(df['masters_major'].value_counts())

print("\n\nUndergrad Major:")
print(df['undergrad_major'].value_counts())

print("\n\nInterests Distribution:")
interest_counts = {}
for interests_list in df['interests']:
    for interest in interests_list:
        interest_counts[interest] = interest_counts.get(interest, 0) + 1
for interest, count in sorted(interest_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"{interest}: {count}")

print("\n\nTop 20 Skills:")
skill_counts = {}
for skills_list in df['skills']:
    for skill in skills_list:
        skill_counts[skill] = skill_counts.get(skill, 0) + 1
for skill, count in sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:20]:
    print(f"{skill}: {count}")

print("\n\nLogistic Features:")
print(f"\nHours per week - Mean: {df['hours_per_week'].mean():.2f}, Median: {df['hours_per_week'].median()}")
print(f"Length of commitment - Distribution:\n{df['length_of_commitment'].value_counts().sort_index()}")
print(f"\nCommit to summer:\n{df['commit_to_summer'].value_counts()}")
print(f"\nIn-person commitment:\n{df['in_person_commitment'].value_counts()}")
print(f"\nNumber of publications - Mean: {df['num_publications'].mean():.2f}")
print(df['num_publications'].value_counts().sort_index())

# Save to CSV
df.to_csv(args.output, index=False)
print(f"\n\nDataset saved to '{args.output}'")
