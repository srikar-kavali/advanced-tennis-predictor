# Advanced Tennis Match Predictor

**CS 4375 Machine Learning Mini Project — Srikar Kavali**

Predicts ATP singles match winners using historical player statistics and a custom Elo rating system. This project uses scikit-learn to compare five classification models.

## Dataset

- Source: [Jeff Sackmann's ATP match data](https://github.com/JeffSackmann/tennis_atp)
- Years: **2015–2024**; **27,672** matches after cleaning
- Train: **2015–2022** (21,610 matches)
- Validation: **2023** (2,986 matches)
- Test: **2024** (3,076 matches)

Download `atp_matches_2015.csv` through `atp_matches_2024.csv` from the data source and place them in `data/raw/`. These CSV files are not included in this repository.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib jupyter pillow
jupyter notebook
```

Open the notebooks in the following order:

1. `notebooks/01_eda.ipynb` — data cleaning, exploratory analysis, and ranking baseline.
2. `notebooks/02_model_training.ipynb` — Elo features, chronological data split, five models, evaluation, tuning, and figures.

**Path note:** The notebooks run from the `notebooks/` directory in some IDEs. In that case, use `../data/raw` instead of `data/raw` when calling `load_matches()`.

## Features and models

Each match is represented by neutral Player A/Player B positions, with `target = 1` when Player A wins and `0` otherwise. The four training inputs are:

- `rank_difference`
- `age_difference`
- `rank_points_difference`
- `elo_difference`

The project includes a custom Elo rating updater (`src/elo.py`) with initial rating 1500 and K-factor 32. It compares **Logistic Regression, Decision Tree, Random Forest, RBF SVM, and Gradient Boosting**. Model pipelines impute missing numerical values; Logistic Regression and SVM also standardize the inputs.

## Results

| Model | 2023 validation accuracy | 2023 ROC-AUC |
|---|---:|---:|
| Logistic Regression | 63.76% | 0.7032 |
| Decision Tree | 64.23% | 0.6921 |
| Random Forest | 64.23% | 0.7031 |
| SVM (RBF) | 63.93% | 0.6900 |
| Gradient Boosting | 64.23% | 0.7026 |

Logistic Regression was selected using validation ROC-AUC and achieved **64.66% accuracy** and **0.7092 ROC-AUC** on the held-out 2024 test set. On the same 3,030 test matches with valid, unequal rankings, it achieved **64.85% accuracy** versus **63.86%** for a higher-ranked-player baseline.

Experiments also include an Elo feature ablation, Decision Tree depth tuning, surface-based robustness analysis, and prediction error/confidence analysis. See the project report for details.

## Repository layout

```text
src/
  data_loader.py     # Load, clean, and summarize ATP data
  features.py        # Construct neutral Player A/B features
  elo.py             # Historical Elo calculations
  train.py           # Chronological split and model pipelines
notebooks/
  01_eda.ipynb
  02_model_training.ipynb
data/
  raw/               # Download the annual ATP CSVs here
```

## Limitations

- Elo history is grouped by tournament start date, not exact match date. Overlapping tournaments and uncertain match order mean strict point-in-time correctness is **not guaranteed**.
- Preprocessing retained **736 retirements** and **162 walkovers** identified in score fields; these outcomes may affect both ratings and model results.
- Improvements over the ranking baseline are modest and have not been shown statistically significant.
- Current inputs omit surface-specific skill, recent form, and head-to-head history.

## Attribution

ATP match data: [Jeff Sackmann / tennis_atp](https://github.com/JeffSackmann/tennis_atp). Consult the dataset's usage and licensing notes before redistributing it. AI assistance and relevant prompts are documented separately in the course submission.
