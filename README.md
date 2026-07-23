# Student Health Risk Prediction

Kaggle Playground Series **S6E7** — [Predicting Student Health Risk](https://www.kaggle.com/competitions/playground-series-s6e7).

## Problem
Multiclass classification of `health_condition` into **3 classes**: `fit`, `at-risk`, `unhealthy`.
Built with an AI-assisted workflow (Claude Code as guide/reviewer; modeling decisions made by the developer).

## Dataset
- **Train:** 690,088 rows × 15 cols (incl. `id`, target) — synthetic Playground Series data.
- **Test:** 295,753 rows × 14 cols (no target).
- **Target balance:** `at-risk` 85.9% · `unhealthy` 8.4% · `fit` 5.8% — severely imbalanced, majority is the *middle* severity.
- **Features:** 7 numeric (sleep_duration, heart_rate, bmi, calorie_expenditure, step_count, exercise_duration, water_intake), 6 categorical (diet_type, stress_level, sleep_quality, physical_activity_level, smoking_alcohol, gender).

## Evaluation metric
**Balanced accuracy** — the mean of per-class recall. All three classes count equally, so the 85.9% majority is *not* a useful baseline (predicting all `at-risk` scores 0.333). Minority-class recall drives the score.

## Structure
```
data/raw/         train.csv, test.csv (git-ignored)
data/processed/   cleaned + feature CSVs, submission.csv (git-ignored)
notebooks/        01_eda → 02_data_cleaning → 03_feature_engineering → 04_modeling → 05_evaluation
models/           saved .pkl (git-ignored)
```

## Approach
_Filled in as each notebook is completed._

1. **EDA** (`01_eda.ipynb`) — _in progress_
2. **Data cleaning** (`02_data_cleaning.ipynb`)
3. **Feature engineering** (`03_feature_engineering.ipynb`)
4. **Modeling** (`04_modeling.ipynb`) — LightGBM, StratifiedKFold, train-only fitting
5. **Evaluation** (`05_evaluation.ipynb`)

## Results
_TBD._
