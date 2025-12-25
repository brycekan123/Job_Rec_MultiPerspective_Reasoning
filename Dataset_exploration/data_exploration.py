import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# ============================================================
# HARD-CODED FILE PATHS
# ============================================================
USER_FILE = "Final_users.csv"
ITEM_FILE = "Final_items.csv"
TRAIN_FILE = "train.csv"           # preference: user, item, label_pref
TEST_FILE = "test.csv"             # preference: user, item, label_pref
QUAL_TRAIN_FILE = "qual_train.csv" # qualification: user, item, label_qual
QUAL_TEST_FILE = "qual_test.csv"   # qualification: user, item, label_qual

# ============================================================
# CONSTANTS FOR BATCHING ANALYSIS (MATCH STAGE 2)
# ============================================================
NEGATIVES_PER_USER = 49
NUM_TRAIN_BATCHES  = 68   # sampled pref train batches in Stage 2

PLOTS_DIR = "plots"


# ============================================================
# HELPERS
# ============================================================
def ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    return PLOTS_DIR


def print_header(title: str):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def explode_column(df, col):
    """
    Turn a list-like string column into a flat Series of tokens.

    Handles formats like:
      "['CV', 'Robotics']" or "CV, Robotics"
    """
    return (
        df[col]
        .dropna()
        .astype(str)
        .str.replace("[\\[\\]']", "", regex=True)  # remove [ ] '
        .str.replace("  ", " ", regex=False)
        .str.split(",")
        .explode()
        .str.strip()
        .replace("", pd.NA)
        .dropna()
    )


# ============================================================
# PREF BATCHING LOGIC (MATCHES STAGE 2)
# ============================================================
def prepare_pref_batches(df, negatives_per_user=49):
    """
    Prepare user-centric batches for preference data.
    Each batch: 1 user, 1 positive job + N negative jobs.
    Uses 'label_pref' column.
    """
    batches = []
    user_groups = df.groupby('user')

    for user_id, group in user_groups:
        positives = group[group['label_pref'] == 1]
        negatives = group[group['label_pref'] == 0]

        if len(positives) > 0 and len(negatives) >= negatives_per_user:
            for pos_idx in range(len(positives)):
                pos_sample = positives.iloc[pos_idx]

                start_idx = (pos_idx * negatives_per_user) % len(negatives)

                if start_idx + negatives_per_user <= len(negatives):
                    neg_samples = negatives.iloc[start_idx:start_idx + negatives_per_user]
                else:
                    needed = negatives_per_user - (len(negatives) - start_idx)
                    neg_samples = pd.concat([
                        negatives.iloc[start_idx:],
                        negatives.iloc[:needed]
                    ])

                batches.append({
                    'user_id': user_id,
                    'positive_item': pos_sample['item'],
                    'negative_items': neg_samples['item'].tolist()[:negatives_per_user]
                })

    return batches


# ============================================================
# QUAL PER-JOB STATS
# ============================================================
def qual_job_stats(df, name, max_neg=NEGATIVES_PER_USER):
    """
    Compute per-job applicant stats for qualification data.
    Returns dict of Series.
    """
    job_groups = df.groupby("item")
    total_applicants = job_groups.size()
    neg_counts = job_groups.apply(lambda g: (g["label_qual"] == 0).sum())
    pos_counts = job_groups.apply(lambda g: (g["label_qual"] == 1).sum())
    neg_capped = neg_counts.clip(upper=max_neg)
    batch_size_used = pos_counts + neg_capped  # what the batch actually sees

    print(f"\n{name}:")
    print(f"  # jobs: {len(job_groups)}")
    print("  Total applicants per job (describe):")
    print(total_applicants.describe())
    print("  Negatives per job before cap (describe):")
    print(neg_counts.describe())
    print("  Negatives per job AFTER cap at 49 (describe):")
    print(neg_capped.describe())
    print("  Batch size used per job (pos + capped neg) (describe):")
    print(batch_size_used.describe())

    return {
        "total_applicants": total_applicants,
        "neg_counts": neg_counts,
        "neg_capped": neg_capped,
        "batch_size_used": batch_size_used,
    }


def plot_qual_batch_sizes(stats, name_prefix):
    """
    stats is output of qual_job_stats(...)
    name_prefix is 'qual_train' or 'qual_test'
    """
    batch_sizes = stats["batch_size_used"]
    size_counts = batch_sizes.value_counts().sort_index()

    # ---- PIE CHART ----
    fig_pie, ax_pie = plt.subplots(figsize=(7, 7))
    ax_pie.pie(
        size_counts.values,
        labels=[f"{sz} apps" for sz in size_counts.index],
        autopct="%1.1f%%",
        startangle=90
    )
    ax_pie.set_title(f"QUAL {name_prefix.upper()}: Batch Size Distribution")

    pie_path = os.path.join(PLOTS_DIR, f"{name_prefix}_batch_sizes_pie.png")
    fig_pie.savefig(pie_path, dpi=300, bbox_inches="tight")
    plt.close(fig_pie)
    print(f"Saved -> {pie_path}")

    # ---- BAR CHART ----
    fig_bar, ax_bar = plt.subplots(figsize=(9, 5))
    ax_bar.bar(size_counts.index.astype(str), size_counts.values)
    ax_bar.set_title(f"QUAL {name_prefix.upper()}: Batch Sizes (# applicants per job)")
    ax_bar.set_xlabel("Batch Size (Applicants per Job)")
    ax_bar.set_ylabel("# of Jobs")
    ax_bar.tick_params(axis="x", rotation=45)
    ax_bar.grid(alpha=0.3, linestyle="--")

    bar_path = os.path.join(PLOTS_DIR, f"{name_prefix}_batch_sizes_bar.png")
    fig_bar.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close(fig_bar)
    print(f"Saved -> {bar_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    ensure_plots_dir()

    # -----------------------------
    # Load data
    # -----------------------------
    print_header("LOADING DATA")
    users = pd.read_csv(USER_FILE)
    items = pd.read_csv(ITEM_FILE)
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    qual_train = pd.read_csv(QUAL_TRAIN_FILE)
    qual_test = pd.read_csv(QUAL_TEST_FILE)

    print(f"Users: {len(users):,}")
    print(f"Items: {len(items):,}")
    print(f"Train interactions:      {len(train):,}")
    print(f"Test interactions:       {len(test):,}")
    print(f"Qual train interactions: {len(qual_train):,}")
    print(f"Qual test interactions:  {len(qual_test):,}")

    # ========================================================
    # USER COMPOSITE FIGURE
    # ========================================================
    print_header("CREATING USER DATASET OVERVIEW PLOT")

    fig_user, axes_user = plt.subplots(2, 3, figsize=(16, 8))
    (ax_gpa, ax_acad_pie, ax_summer_pie), (ax_skills, ax_interests, ax_hours) = axes_user

    # GPA histogram
    ax_gpa.hist(users["gpa"].dropna(), bins=20)
    ax_gpa.set_title("Student GPA Distribution")
    ax_gpa.set_xlabel("GPA")
    ax_gpa.set_ylabel("Count")

    # Academic level pie
    acad_counts = users["academic_level"].value_counts()
    ax_acad_pie.pie(acad_counts.values, labels=acad_counts.index, autopct="%1.1f%%")
    ax_acad_pie.set_title("Academic Level Distribution")

    # Commit to summer pie
    if "commit_to_summer" in users.columns:
        summer_counts = users["commit_to_summer"].value_counts()
        ax_summer_pie.pie(summer_counts.values, labels=summer_counts.index, autopct="%1.1f%%")
        ax_summer_pie.set_title("Commit to Summer")
    else:
        ax_summer_pie.axis("off")
        ax_summer_pie.set_title("Commit to Summer (missing)")

    # Skills bar
    skills = explode_column(users, "skills")
    top_skills = skills.value_counts().head(10)
    ax_skills.bar(top_skills.index, top_skills.values)
    ax_skills.set_title("Top 10 Student Skills")
    ax_skills.set_xlabel("Skill")
    ax_skills.set_ylabel("Count")
    ax_skills.tick_params(axis="x", rotation=45, labelsize=8)

    # Interests bar
    interests = explode_column(users, "interests")
    top_interests = interests.value_counts().head(10)
    ax_interests.bar(top_interests.index, top_interests.values)
    ax_interests.set_title("Top 10 Student Interests")
    ax_interests.set_xlabel("Interest")
    ax_interests.set_ylabel("Count")
    ax_interests.tick_params(axis="x", rotation=45, labelsize=8)

    # Hours-per-week hist
    if "hours_per_week" in users.columns:
        ax_hours.hist(users["hours_per_week"].dropna(), bins=20)
        ax_hours.set_title("Hours per Week Commitment")
        ax_hours.set_xlabel("Hours / Week")
        ax_hours.set_ylabel("Count")
    else:
        ax_hours.axis("off")
        ax_hours.set_title("Hours per Week (missing)")

    fig_user.suptitle("User Dataset Overview", fontsize=16)
    fig_user.tight_layout(rect=[0, 0.03, 1, 0.95])

    user_out_path = os.path.join(PLOTS_DIR, "user_dataset_overview.png")
    fig_user.savefig(user_out_path, dpi=300)
    plt.close(fig_user)
    print(f"Saved user composite plot -> {user_out_path}")

    # ========================================================
    # JOB COMPOSITE FIGURE
    # ========================================================
    print_header("CREATING JOB DATASET OVERVIEW PLOT")

    fig_job, axes_job = plt.subplots(2, 2, figsize=(14, 8))
    (ax_industry_pie, ax_min_gpa), (ax_req_skills, ax_min_acad) = axes_job

    # Industry pie
    industry_counts = items["industry"].value_counts()
    ax_industry_pie.pie(industry_counts.values, labels=industry_counts.index, autopct="%1.1f%%")
    ax_industry_pie.set_title("Job Industry Distribution")

    # Min GPA hist
    ax_min_gpa.hist(items["min_gpa"].dropna(), bins=15)
    ax_min_gpa.set_title("Job Minimum GPA Requirements")
    ax_min_gpa.set_xlabel("Min GPA")
    ax_min_gpa.set_ylabel("Count")

    # Required skills bar
    req_skills = explode_column(items, "required_skills")
    top_req_skills = req_skills.value_counts().head(10)
    ax_req_skills.bar(top_req_skills.index, top_req_skills.values)
    ax_req_skills.set_title("Top 10 Required Job Skills")
    ax_req_skills.set_xlabel("Skill")
    ax_req_skills.set_ylabel("Count")
    ax_req_skills.tick_params(axis="x", rotation=45, labelsize=8)

    # Min academic level bar
    min_acad_counts = items["min_academic_level"].value_counts()
    ax_min_acad.bar(min_acad_counts.index, min_acad_counts.values)
    ax_min_acad.set_title("Min Academic Level Required")
    ax_min_acad.set_xlabel("Academic Level")
    ax_min_acad.set_ylabel("Count")
    ax_min_acad.tick_params(axis="x", rotation=45)

    fig_job.suptitle("Job Dataset Overview", fontsize=16)
    fig_job.tight_layout(rect=[0, 0.03, 1, 0.95])

    job_out_path = os.path.join(PLOTS_DIR, "job_dataset_overview.png")
    fig_job.savefig(job_out_path, dpi=300)
    plt.close(fig_job)
    print(f"Saved job composite plot -> {job_out_path}")

    # ========================================================
    # DETAILED TRAIN/TEST PREFERENCE STATS
    # ========================================================
    print_header("DETAILED TRAIN/TEST PREFERENCE LABEL & USER STATS")

    print("\nTRAIN label_pref distribution:")
    if "label_pref" in train.columns:
        print(train["label_pref"].value_counts(dropna=False))
    else:
        print("label_pref column missing in train.csv")

    print("\nTEST label_pref distribution:")
    if "label_pref" in test.columns:
        print(test["label_pref"].value_counts(dropna=False))
    else:
        print("label_pref column missing in test.csv")

    if "user" in train.columns and "user" in test.columns:
        train_user_counts = train.groupby("user").size()
        test_user_counts = test.groupby("user").size()

        print("\nNumber of users in TRAIN:", train_user_counts.shape[0])
        print("Train interactions per user (describe):")
        print(train_user_counts.describe())
        print("Min interactions per user (train):", train_user_counts.min())
        print("Max interactions per user (train):", train_user_counts.max())

        print("\nNumber of users in TEST:", test_user_counts.shape[0])
        print("Test interactions per user (describe):")
        print(test_user_counts.describe())
        print("Min interactions per user (test):", test_user_counts.min())
        print("Max interactions per user (test):", test_user_counts.max())

        train_pos = (train["label_pref"] == 1).sum()
        train_neg = (train["label_pref"] == 0).sum()
        test_pos = (test["label_pref"] == 1).sum()
        test_neg = (test["label_pref"] == 0).sum()

        print("\nTRAIN: positives / negatives:")
        print(f"  Positives: {train_pos}")
        print(f"  Negatives: {train_neg}")
        print(f"  Positives per user (avg): {train_pos / train_user_counts.shape[0]:.2f}")

        print("\nTEST: positives / negatives:")
        print(f"  Positives: {test_pos}")
        print(f"  Negatives: {test_neg}")
        print(f"  Positives per user (avg): {test_pos / test_user_counts.shape[0]:.2f}")
    # ========================================================
    # PREF BATCHING ANALYSIS — SHOW 6026, 68, 1402
    # ========================================================
    print_header("PREF BATCHING ANALYSIS (ALL CANDIDATES vs STAGE 2 SUBSET)")

    # Build ALL candidate batches
    pref_train_batches_all = prepare_pref_batches(train, NEGATIVES_PER_USER)
    pref_test_batches_all  = prepare_pref_batches(test, NEGATIVES_PER_USER)

    n_train_batches_all = len(pref_train_batches_all)   # ~6026
    n_test_batches_all  = len(pref_test_batches_all)    # ~1402

    print(f"Total candidate PREF train batches: {n_train_batches_all:,}")
    print(f"Total candidate PREF test  batches: {n_test_batches_all:,}")

    # Stage 2 SUBSET of 68 train batches
    np.random.seed(42)
    pref_train_indices = np.random.choice(
        n_train_batches_all, size=NUM_TRAIN_BATCHES, replace=False
    )
    pref_train_batches_used = [pref_train_batches_all[i] for i in pref_train_indices]
    pref_test_batches_used  = pref_test_batches_all  # all 1402

    print(f"\nStage 2 used {NUM_TRAIN_BATCHES} PREF train batches (subset of {n_train_batches_all})")
    print(f"Stage 2 used {len(pref_test_batches_used)} PREF test batches (all candidates).")

    # ------- Count batches per user --------
    train_users_all  = [b['user_id'] for b in pref_train_batches_all]     # 6026
    train_users_used = [b['user_id'] for b in pref_train_batches_used]    # 68
    test_users_all   = [b['user_id'] for b in pref_test_batches_all]      # 1402

    train_all_counts  = Counter(train_users_all)
    train_used_counts = Counter(train_users_used)
    test_all_counts   = Counter(test_users_all)

    # Convert to numeric arrays for hist
    train_all_vals  = np.array(list(train_all_counts.values()))
    train_used_vals = np.array(list(train_used_counts.values()))
    test_all_vals   = np.array(list(test_all_counts.values()))


    # ========================================================
    # NEW 2×2 HISTOGRAM GRID + BARCHART
    # ========================================================
    fig = plt.subplots(figsize=(18, 10))[0]
    grid = fig.add_gridspec(2, 3, width_ratios=[1,1,1.2])

    # Top-left: Train ALL (6026)
    ax1 = fig.add_subplot(grid[0,0])
    ax1.hist(train_all_vals, bins=range(1, train_all_vals.max()+2))
    ax1.set_title("PREF TRAIN (ALL 6026): Batches per User")
    ax1.set_xlabel("# batches for user")
    ax1.set_ylabel("Count of users")

    # Top-middle: Train USED (68)
    ax2 = fig.add_subplot(grid[0,1])
    ax2.hist(train_used_vals, bins=range(1, train_used_vals.max()+2))
    ax2.set_title("PREF TRAIN (USED 68): Batches per User")
    ax2.set_xlabel("# batches for user")
    ax2.set_ylabel("Count of users")

    # Bottom-left: TEST ALL (1402)
    ax3 = fig.add_subplot(grid[1,0])
    ax3.hist(test_all_vals, bins=range(1, test_all_vals.max()+2))
    ax3.set_title("PREF TEST (ALL 1402): Batches per User")
    ax3.set_xlabel("# batches for user")
    ax3.set_ylabel("Count of users")

    # Bottom-middle: TEST USED (identical to ALL)
    ax4 = fig.add_subplot(grid[1,1])
    ax4.hist(test_all_vals, bins=range(1, test_all_vals.max()+2))
    ax4.set_title("PREF TEST (USED = ALL): Batches per User")
    ax4.set_xlabel("# batches for user")
    ax4.set_ylabel("Count of users")

    # Right panel: bar chart (6026 vs 68 vs 1402)
    ax_bar = fig.add_subplot(grid[:,2])
    labels = ["Train (all 6026)", "Train (used 68)", "Test (all 1402)"]
    values = [n_train_batches_all, NUM_TRAIN_BATCHES, n_test_batches_all]
    ax_bar.bar(labels, values)
    ax_bar.set_title("PREF: Number of Batches")
    ax_bar.set_ylabel("# batches")
    ax_bar.tick_params(axis="x", rotation=20)

    fig.suptitle("Preference Batching Overview (6026 / 68 / 1402)", fontsize=16)
    fig.tight_layout(rect=[0,0,1,0.95])

    pref_batch_plot_path = os.path.join(PLOTS_DIR, "pref_batching_overview.png")
    fig.savefig(pref_batch_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved PREF batching overview plot -> {pref_batch_plot_path}")
    # ========================================================
    # QUAL APPLICANT STATS + BATCH SIZE PLOTS
    # ========================================================
    print_header("QUAL APPLICANT COUNTS & BATCH SIZE DISTRIBUTION (TRAIN vs TEST)")

    qual_train_stats = qual_job_stats(qual_train, "QUAL TRAIN", max_neg=NEGATIVES_PER_USER)
    qual_test_stats  = qual_job_stats(qual_test,  "QUAL TEST",  max_neg=NEGATIVES_PER_USER)

    # Pie + bar for train
    plot_qual_batch_sizes(qual_train_stats, "qual_train")
    # Pie + bar for test
    plot_qual_batch_sizes(qual_test_stats, "qual_test")

    # ========================================================
    # DONE
    # ========================================================
    print("\n✅ Exploration and batching analysis complete.")
    print(f"User overview PNG:        {user_out_path}")
    print(f"Job overview PNG:         {job_out_path}")
    print(f"PREF batching overview:   {pref_batch_plot_path}")
    print("QUAL train/test batch size pies & bars saved in 'plots/'.")


if __name__ == "__main__":
    main()