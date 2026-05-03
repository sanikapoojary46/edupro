"""
EduPro — K-Means clustering model
----------------------------------
Loads processed learner features, scales them, trains KMeans (k=3),
saves the sklearn Pipeline with pickle, and writes clustered data.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import OUTPUT_DIR, PROCESSED_PATH

CLUSTERED_PATH = OUTPUT_DIR / "clustered_dataset.csv"
MODEL_PATH = OUTPUT_DIR / "kmeans_model.pkl"

FEATURE_COLS = ["TotalSpend", "CoursesTaken", "Age"]


def load_processed(processed_path: Path | None = None) -> pd.DataFrame:
    """Load the processed dataset saved by preprocessing.py."""
    path = processed_path or PROCESSED_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Processed file not found at '{path}'. Run preprocessing.py first."
        )
    df = pd.read_csv(path)
    missing = set(FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Processed data missing columns: {sorted(missing)}")
    return df


def train_kmeans(
    processed_path: Path | None = None,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[Pipeline, pd.DataFrame]:
    """
    Scale features and train KMeans with k=3.

    Saves:
        outputs/kmeans_model.pkl   — fitted Pipeline(StandardScaler + KMeans)
        outputs/clustered_dataset.csv — processed rows + Cluster column
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_processed(processed_path)
    X = df[FEATURE_COLS].values

    # Pipeline keeps scaling and clustering aligned for future inference
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)),
        ]
    )
    pipeline.fit(X)
    labels = pipeline.named_steps["kmeans"].labels_

    out = df.copy()
    out["Cluster"] = labels

    with MODEL_PATH.open("wb") as f:
        pickle.dump(pipeline, f)

    out.to_csv(CLUSTERED_PATH, index=False)

    return pipeline, out


def main() -> None:
    print("EduPro - training K-Means (k=3)...")
    _, clustered = train_kmeans()
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved clustered data ({len(clustered)} rows) -> {CLUSTERED_PATH}")


if __name__ == "__main__":
    main()
