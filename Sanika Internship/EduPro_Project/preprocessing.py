"""
EduPro — Data preprocessing module
-----------------------------------
Loads raw CSVs, cleans data, merges on UserID / CourseID,
builds learner-level features, and saves files for modeling.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths (project root = folder containing this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DEFAULT_USERS = DATASET_DIR / "Users.csv"
DEFAULT_COURSES = DATASET_DIR / "Courses.csv"
DEFAULT_TRANSACTIONS = DATASET_DIR / "Transactions.csv"

MERGED_DETAIL_PATH = OUTPUT_DIR / "merged_detail.csv"
PROCESSED_PATH = OUTPUT_DIR / "processed_dataset.csv"


def _ensure_output_dir() -> None:
    """Create outputs folder if it does not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv_safe(path: Path, name: str) -> pd.DataFrame:
    """
    Load a CSV with clear error handling for missing or empty files.

    Raises FileNotFoundError with a helpful message if the file is missing.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {name} at '{path}'. "
            f"Place {path.name} in the dataset folder or check the file path."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{name} is empty — add rows before continuing.")
    return df


def preprocess_and_merge(
    users_path: Path | None = None,
    courses_path: Path | None = None,
    transactions_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full preprocessing pipeline:
      1. Load Users, Courses, Transactions
      2. Handle missing values (simple imputation)
      3. Remove duplicate rows
      4. Merge on UserID and CourseID
      5. Aggregate learner features: TotalSpend, CoursesTaken, Age

    Returns:
        merged_detail: one row per transaction with user + course columns
        processed: one row per user with modeling features

    Saves:
        outputs/merged_detail.csv
        outputs/processed_dataset.csv
    """
    users_path = users_path or DEFAULT_USERS
    courses_path = courses_path or DEFAULT_COURSES
    transactions_path = transactions_path or DEFAULT_TRANSACTIONS

    _ensure_output_dir()

    # --- Load ---
    users = load_csv_safe(users_path, "Users.csv")
    courses = load_csv_safe(courses_path, "Courses.csv")
    transactions = load_csv_safe(transactions_path, "Transactions.csv")

    required_users = {"UserID", "Age", "Gender", "Email"}
    required_courses = {"CourseID", "CourseCategory", "CourseLevel", "Rating"}
    required_tx = {"UserID", "CourseID", "Amount", "PurchaseDate"}

    missing_u = required_users - set(users.columns)
    missing_c = required_courses - set(courses.columns)
    missing_t = required_tx - set(transactions.columns)
    if missing_u or missing_c or missing_t:
        raise ValueError(
            "Column mismatch. Expected columns:\n"
            f"  Users: {sorted(required_users)}, missing: {sorted(missing_u)}\n"
            f"  Courses: {sorted(required_courses)}, missing: {sorted(missing_c)}\n"
            f"  Transactions: {sorted(required_tx)}, missing: {sorted(missing_t)}"
        )

    # --- Missing values (beginner-friendly defaults) ---
    # Numeric: Age median; categorical: 'Unknown'
    if users["Age"].isna().any():
        users["Age"] = users["Age"].fillna(users["Age"].median())
    users["Gender"] = users["Gender"].fillna("Unknown")
    users["Email"] = users["Email"].fillna("unknown@example.com")

    courses["CourseCategory"] = courses["CourseCategory"].fillna("General")
    courses["CourseLevel"] = courses["CourseLevel"].fillna("Beginner")
    courses["Rating"] = courses["Rating"].fillna(courses["Rating"].median())

    transactions["Amount"] = transactions["Amount"].fillna(0.0)
    transactions["PurchaseDate"] = transactions["PurchaseDate"].fillna("")

    # --- Duplicates ---
    users = users.drop_duplicates(subset=["UserID"], keep="first")
    courses = courses.drop_duplicates(subset=["CourseID"], keep="first")
    transactions = transactions.drop_duplicates(
        subset=["UserID", "CourseID", "Amount", "PurchaseDate"], keep="first"
    )

    # --- Merge: transactions + users + courses ---
    merged = transactions.merge(users, on="UserID", how="left")
    merged = merged.merge(courses, on="CourseID", how="left")

    # --- Learner-level features ---
    spend = transactions.groupby("UserID")["Amount"].sum().rename("TotalSpend")
    taken = transactions.groupby("UserID")["CourseID"].nunique().rename("CoursesTaken")
    age_map = users.set_index("UserID")["Age"]

    processed = pd.DataFrame({"UserID": spend.index})
    processed = processed.merge(spend, on="UserID", how="left")
    processed = processed.merge(taken, on="UserID", how="left")
    processed["Age"] = processed["UserID"].map(age_map)

    processed["TotalSpend"] = processed["TotalSpend"].fillna(0.0)
    processed["CoursesTaken"] = processed["CoursesTaken"].fillna(0).astype(int)
    processed["Age"] = processed["Age"].fillna(users["Age"].median())

    # --- Save ---
    merged.to_csv(MERGED_DETAIL_PATH, index=False)
    processed.to_csv(PROCESSED_PATH, index=False)

    return merged, processed


def main() -> None:
    """Run preprocessing from the command line using default dataset paths."""
    print("EduPro - running preprocessing...")
    merged, processed = preprocess_and_merge()
    print(f"Saved merged detail ({len(merged)} rows) -> {MERGED_DETAIL_PATH}")
    print(f"Saved processed learners ({len(processed)} rows) -> {PROCESSED_PATH}")


if __name__ == "__main__":
    main()
