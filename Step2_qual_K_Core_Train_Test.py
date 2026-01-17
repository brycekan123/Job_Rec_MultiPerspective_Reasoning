import pandas as pd
import numpy as np

SEED = 42
TRAIN_RATIO = 0.7
MAX_NEG = 49

INPUT_CSV = "label_qual_K_Core_filtered_CORRECT.csv"
OUTPUT_TRAIN = "qual_train.csv"
OUTPUT_TEST = "qual_test.csv"


def cap_negatives_per_job(df, max_neg=49, seed=42):
    """
    Cap negatives per job:
    - keep all positives
    - filter negatives to label_pref=1 FIRST
    - then randomly sample up to max_neg
    """
    chunks = []
    
    for job in df['item'].unique():
        group = df[df['item'] == job].copy()
        
        positives = group[group["label_qual"] == 1]
        negatives = group[group["label_qual"] == 0]
        
        # Filter to label_pref=1 before sampling
        if 'label_pref' in negatives.columns:
            negatives = negatives[negatives["label_pref"] == 1]
        
        chunks.append(positives)

        if len(negatives) > max_neg:
            negatives = negatives.sample(n=max_neg, random_state=seed)

        chunks.append(negatives)

    return pd.concat(chunks, ignore_index=True)


def main():
    print("=" * 80)
    print("REBUILDING LABEL_QUAL (JOB-CENTRIC, POSITIVE-ONLY FILTERING)")
    print("=" * 80)

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------
    df = pd.read_csv(INPUT_CSV)

    print(f"\n📂 Loaded {INPUT_CSV}")
    print(f"  Rows: {len(df):,}")
    print(f"  Users: {df['user'].nunique():,}")
    print(f"  Jobs:  {df['item'].nunique():,}")
    print(f"  Positives: {(df['label_qual'] == 1).sum():,}")
    print(f"  Negatives: {(df['label_qual'] == 0).sum():,}")
    
    if 'label_pref' in df.columns:
        negs = df[df['label_qual'] == 0]
        print(f"  Negatives with label_pref=0: {(negs['label_pref'] == 0).sum():,}")
        print(f"  Negatives with label_pref=1: {(negs['label_pref'] == 1).sum():,}")

    # --------------------------------------------------
    # POSITIVE-ONLY JOB FILTERING
    # --------------------------------------------------
    print("\n🔍 Filtering jobs with ≥1 positive...")

    job_pos_counts = (
        df[df["label_qual"] == 1]
        .groupby("item")
        .size()
    )

    valid_jobs = job_pos_counts.index.to_numpy()

    print(f"  Valid jobs: {len(valid_jobs):,}")

    df_filtered = df[df["item"].isin(valid_jobs)].copy()

    # --------------------------------------------------
    # JOB-CENTRIC 70/30 SPLIT (DETERMINISTIC)
    # --------------------------------------------------
    print("\n📊 Splitting jobs (70/30, seed=42)...")

    np.random.seed(SEED)
    np.random.shuffle(valid_jobs)

    n_jobs = len(valid_jobs)
    n_train = int(n_jobs * TRAIN_RATIO)

    train_jobs = set(valid_jobs[:n_train])
    test_jobs = set(valid_jobs[n_train:])

    print(f"  Train jobs: {len(train_jobs):,}")
    print(f"  Test jobs:  {len(test_jobs):,}")

    assert train_jobs.isdisjoint(test_jobs)

    # --------------------------------------------------
    # BUILD SPLITS (ALL ROWS PER JOB)
    # --------------------------------------------------
    qual_train = df_filtered[df_filtered["item"].isin(train_jobs)].copy()
    qual_test = df_filtered[df_filtered["item"].isin(test_jobs)].copy()

    # --------------------------------------------------
    # CAP NEGATIVES (label_pref=1 filter + max 49)
    # --------------------------------------------------
    print("\n🔍 Filtering to label_pref=1 and capping negatives to 49 per job...")
    qual_train = cap_negatives_per_job(qual_train, max_neg=MAX_NEG, seed=SEED)
    qual_test = cap_negatives_per_job(qual_test, max_neg=MAX_NEG, seed=SEED)

    # --------------------------------------------------
    # SANITY CHECKS
    # --------------------------------------------------
    print("\n🧪 Sanity checks")

    for name, split in [("TRAIN", qual_train), ("TEST", qual_test)]:
        n_jobs_split = split["item"].nunique()
        n_pos = (split["label_qual"] == 1).sum()
        n_neg = (split["label_qual"] == 0).sum()

        print(f"  {name}:")
        print(f"    Rows: {len(split):,}")
        print(f"    Jobs: {n_jobs_split:,}")
        print(f"    Positives: {n_pos:,}")
        print(f"    Negatives: {n_neg:,}")

        assert n_pos == n_jobs_split, "Each job must have exactly 1 positive"
        
        # Verify label_pref filtering
        if 'label_pref' in split.columns:
            negs = split[split["label_qual"] == 0]
            print(f"    Negatives with label_pref=1: {(negs['label_pref'] == 1).sum():,} (should be ALL)")

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------
    qual_train.to_csv(OUTPUT_TRAIN, index=False)
    qual_test.to_csv(OUTPUT_TEST, index=False)

    print("\n✅ Saved files:")
    print(f"  {OUTPUT_TRAIN}")
    print(f"  {OUTPUT_TEST}")
    print("\nDONE.")


if __name__ == "__main__":
    main()