"""
EduPro — Rule-based course recommendations from clusters
---------------------------------------------------------
Maps each cluster to a course difficulty band (per project spec):
  Cluster 0 → Beginner Courses
  Cluster 1 → Intermediate Courses
  Cluster 2 → Advanced Courses

Adds a Recommendation column and saves the final CSV for the dashboard.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from model import CLUSTERED_PATH
from preprocessing import OUTPUT_DIR

FINAL_OUTPUT_PATH = OUTPUT_DIR / "final_output.csv"

# Fixed mapping required by the internship brief
CLUSTER_TO_LABEL = {
    0: "Beginner Courses",
    1: "Intermediate Courses",
    2: "Advanced Courses",
}


def load_clustered(clustered_path: Path | None = None) -> pd.DataFrame:
    """Load clustered dataset produced by model.py."""
    path = clustered_path or CLUSTERED_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Clustered file not found at '{path}'. Run model.py after preprocessing."
        )
    return pd.read_csv(path)


def build_recommendations(clustered_path: Path | None = None) -> pd.DataFrame:
    """
    Attach Recommendation text from cluster id and save final_output.csv.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clustered(clustered_path)
    if "Cluster" not in df.columns:
        raise ValueError("Expected a 'Cluster' column — train the model first.")

    # Only 0,1,2 are defined; coerce unexpected labels to Beginner with a safe default
    def label_cluster(c: int) -> str:
        try:
            cid = int(c)
        except (TypeError, ValueError):
            return CLUSTER_TO_LABEL[0]
        return CLUSTER_TO_LABEL.get(cid, CLUSTER_TO_LABEL[0])

    df = df.copy()
    df["Recommendation"] = df["Cluster"].map(label_cluster)

    df.to_csv(FINAL_OUTPUT_PATH, index=False)
    return df


def main() -> None:
    print("EduPro - building recommendations...")
    final_df = build_recommendations()
    print(f"Saved final output ({len(final_df)} rows) -> {FINAL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
