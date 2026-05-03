"""
EduPro — Streamlit dashboard
-----------------------------
Modern, simple UI to explore merged data, clusters, recommendations,
and charts (matplotlib). Supports bundled CSVs or uploaded files.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model import train_kmeans
from preprocessing import MERGED_DETAIL_PATH, preprocess_and_merge
from recommendation import FINAL_OUTPUT_PATH, build_recommendations

# Matplotlib + Streamlit: non-interactive backend
plt.switch_backend("Agg")

PROJECT_TITLE = "EduPro — Student Segmentation & Personalized Course Recommendation"


def run_full_pipeline(
    users_path: Path | None = None,
    courses_path: Path | None = None,
    transactions_path: Path | None = None,
) -> None:
    """Execute preprocessing → clustering → recommendations in order."""
    preprocess_and_merge(users_path, courses_path, transactions_path)
    train_kmeans()
    build_recommendations()


def load_table_safe(path: Path) -> pd.DataFrame | None:
    """Load CSV or return None if missing."""
    if not path.exists():
        return None
    return pd.read_csv(path)


def plot_cluster_bar(df: pd.DataFrame) -> plt.Figure:
    """Bar chart: number of users per cluster."""
    counts = df["Cluster"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors[: len(counts)])
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of students")
    ax.set_title("Students per cluster")
    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{int(h)}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    return fig


def plot_segmentation_scatter(df: pd.DataFrame) -> plt.Figure:
    """Scatter: Age vs TotalSpend, colored by cluster."""
    fig, ax = plt.subplots(figsize=(9, 5))
    palette = {0: "#4C78A8", 1: "#F58518", 2: "#54A24B"}
    for cl in sorted(df["Cluster"].dropna().unique()):
        sub = df[df["Cluster"] == cl]
        ax.scatter(
            sub["Age"],
            sub["TotalSpend"],
            label=f"Cluster {int(cl)}",
            alpha=0.75,
            s=42,
            color=palette.get(int(cl), "#888888"),
        )
    ax.set_xlabel("Age")
    ax.set_ylabel("Total spend")
    ax.set_title("Student segmentation (Age vs Total spend)")
    ax.legend(title="Cluster")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="EduPro Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        f"""
        <style>
        .main-title {{
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }}
        .subtitle {{
            color: #5f6368;
            font-size: 1rem;
            margin-bottom: 1.25rem;
        }}
        </style>
        <div class="main-title">{PROJECT_TITLE}</div>
        <div class="subtitle">K-Means clustering + personalized course difficulty bands</div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Data & pipeline")
        st.markdown("Use the sample files in `dataset/` or upload your own CSVs.")

        uploader_u = st.file_uploader("Users.csv", type=["csv"])
        uploader_c = st.file_uploader("Courses.csv", type=["csv"])
        uploader_t = st.file_uploader("Transactions.csv", type=["csv"])

        run_clicked = st.button("Run full pipeline", type="primary")

    # Resolve paths: uploaded files → temp paths; else defaults inside preprocess_and_merge
    users_path = courses_path = transactions_path = None
    temp_paths: list[Path] = []

    try:
        if uploader_u and uploader_c and uploader_t:
            for up, name in [
                (uploader_u, "Users.csv"),
                (uploader_c, "Courses.csv"),
                (uploader_t, "Transactions.csv"),
            ]:
                tmp = Path(tempfile.mkstemp(suffix=f"_{name}")[1])
                tmp.write_bytes(up.getvalue())
                temp_paths.append(tmp)
            users_path, courses_path, transactions_path = temp_paths

        if run_clicked:
            with st.spinner("Running preprocessing → model → recommendations..."):
                if users_path and courses_path and transactions_path:
                    run_full_pipeline(users_path, courses_path, transactions_path)
                else:
                    run_full_pipeline()
            st.success("Pipeline finished. Outputs saved under `outputs/`.")
        elif not MERGED_DETAIL_PATH.exists() or not FINAL_OUTPUT_PATH.exists():
            st.info('Click **Run full pipeline** in the sidebar (uses `dataset/` CSVs if no upload).')

    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except ValueError as e:
        st.error(str(e))
        st.stop()
    finally:
        for p in temp_paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    merged = load_table_safe(MERGED_DETAIL_PATH)
    final_df = load_table_safe(FINAL_OUTPUT_PATH)

    if merged is None or final_df is None:
        st.warning(
            "No output tables found yet. Run the pipeline from the sidebar after placing CSV files in `dataset/`."
        )
        st.stop()

    st.subheader("Merged dataset (transactions + users + courses)")
    st.caption(f"{len(merged):,} rows — detail view before user-level aggregation.")
    st.dataframe(merged.head(200), use_container_width=True)

    st.divider()
    st.subheader("Clustered users & recommendations")
    st.dataframe(final_df, use_container_width=True)

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.pyplot(plot_cluster_bar(final_df))
    with col_chart2:
        st.pyplot(plot_segmentation_scatter(final_df))

    st.divider()
    st.subheader("Look up a student")
    user_ids = sorted(final_df["UserID"].astype(str).unique())
    selected = st.selectbox("Select UserID", options=user_ids, index=0)
    row = final_df[final_df["UserID"].astype(str) == selected].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Age", int(row["Age"]) if pd.notna(row["Age"]) else "—")
    m2.metric("Courses taken", int(row["CoursesTaken"]))
    m3.metric("Total spend", f'{float(row["TotalSpend"]):,.2f}')
    m4.metric("Cluster", int(row["Cluster"]))
    st.success(f"**Recommended track:** {row['Recommendation']}")


if __name__ == "__main__":
    main()
