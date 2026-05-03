# EduPro — Student Segmentation & Personalized Course Recommendation System

## Project objective

EduPro is a beginner-friendly machine learning project that analyzes student learning behavior from tabular data. It merges user, course, and transaction records, builds simple learner features (**TotalSpend**, **CoursesTaken**, **Age**), groups students with **K-Means clustering** (3 clusters), and assigns a **personalized course difficulty recommendation** based on cluster membership.

## Technologies used

- **Python 3.10+** (recommended)
- **Pandas** — loading, cleaning, merging, and aggregating CSV data
- **Scikit-learn** — `StandardScaler` + `KMeans` inside a single **Pipeline** (saved with **pickle**)
- **Matplotlib** — bar chart (cluster sizes) and scatter plot (segmentation)
- **Streamlit** — interactive dashboard in `app.py`

## Folder structure

```
EduPro_Project/
│
├── dataset/
│   ├── Users.csv
│   ├── Courses.csv
│   └── Transactions.csv
│
├── preprocessing.py    # Load, clean, merge, feature engineering
├── model.py            # Scale features, train KMeans(k=3), save model + clustered CSV
├── recommendation.py   # Map clusters → Beginner / Intermediate / Advanced labels
├── app.py              # Streamlit dashboard
├── requirements.txt
├── README.md
└── outputs/            # Generated files (after you run the pipeline)
    ├── merged_detail.csv
    ├── processed_dataset.csv
    ├── kmeans_model.pkl
    ├── clustered_dataset.csv
    └── final_output.csv
```

## How to run the project

### 1. Create a virtual environment (optional but recommended)

```bash
cd EduPro_Project
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the pipeline from the command line (optional)

From the `EduPro_Project` folder:

```bash
python preprocessing.py
python model.py
python recommendation.py
```

### 4. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

In the sidebar, click **Run full pipeline** to regenerate outputs. If you do not upload files, the app uses the CSVs in `dataset/`. You can upload your own **Users.csv**, **Courses.csv**, and **Transactions.csv** as long as the columns match those described in the project brief.

## Cluster → recommendation mapping

| Cluster ID | Recommendation        |
|-----------:|------------------------|
| 0          | Beginner Courses       |
| 1          | Intermediate Courses   |
| 2          | Advanced Courses       |

## Using your own trained / processed file

If you already have a processed file such as `final_student_segmentation.csv` (with columns like `UserID`, `TotalSpend`, `CoursesTaken`, `Age`, `Cluster`, `Recommendation`), a copy is kept in this project as **`reference_final_student_segmentation.csv`** for comparison or presentations. The EduPro pipeline expects **raw** three-table inputs (`Users`, `Courses`, `Transactions`) to reproduce merges and training inside this project. Replace the files in `dataset/` with your own raw CSVs (same column names) and run the pipeline again.

## Notes for internships / demos

- All scripts include step-by-step comments suitable for learning.
- Errors such as **missing CSV files** or **wrong columns** are handled with clear messages in both CLI modules and the Streamlit app.
