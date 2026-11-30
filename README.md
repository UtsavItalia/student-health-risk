# Student Health Risk Prediction

Kaggle Playground Series **S6E7**: [Predicting Student Health Risk](https://www.kaggle.com/competitions/playground-series-s6e7). A three-class classification of `health_condition` (`fit`, `at-risk`, `unhealthy`) from lifestyle and physiological features, done as a 10-day sprint: a complete first pass, then improvements.

Built with an AI-assisted workflow: Claude Code acted as guide and reviewer, and the modeling decisions were made by the author.

## Problem

- **Data:** 690,088 training rows and 295,753 test rows. It is synthetic, and the train and test null rates match to four decimals.
- **Target balance:** `at-risk` 85.9%, `unhealthy` 8.4%, `fit` 5.8%.
- **Metric:** balanced accuracy, the mean of the per-class recalls. Predicting `at-risk` for every row scores 0.333, so the majority class is not a useful baseline.

## Results

| Model | CV balanced accuracy (5-fold) | Kaggle public |
|---|---|---|
| LightGBM, 1000 trees, early stopping on logloss | 0.94604 | 0.94726 |
| LightGBM, 250 trees (best count for the real metric) | 0.94946 | 0.94985 |
| Final 4-way blend plus decision tuning | **0.94976** | **0.94997** |

Cross-validation and the leaderboard stayed within about 0.001 of each other throughout, so the CV was a reliable guide.

I set out to beat 0.95314 and did not reach it. The evidence points to the features, not the models: three tree models and a neural network with categorical embeddings all converged on about 0.950, with the same errors between adjacent classes. I chose not to probe the leaderboard to close the gap.

## What I learned

- **Early stopping on the wrong metric costs score.** Stopping on `multi_logloss` picked about 3,200 trees, and balanced accuracy peaked near 250. Logloss is dominated by the majority class, so the tree count has to be chosen on the metric that is actually scored.
- **Hand-built features can be dead weight.** Seven ratio and interaction features added +0.00004 to CV, because gradient boosting already models those interactions.
- **Models converging is a diagnostic.** As the neural network improved, its disagreement with the trees halved and it added nothing to the blend. That points to a limit in the data.

## Notebooks

| Notebook | What it does |
|---|---|
| `01_eda` | Confirms the data is synthetic and clean, finds the ordinal pattern in the classes |
| `02_data_cleaning` | Missing categories become an explicit level, then one-hot encoding |
| `03_feature_engineering` | Seven engineered features, a null result |
| `04_modeling` | LightGBM, stratified 5-fold CV, tree count chosen on balanced accuracy |
| `05_deep_learning` | PyTorch MLP with categorical embeddings, blended with the trees |
| `06_reconstruction` | Exploratory check against the original 50,000-row dataset; a nearest-neighbor reconstruction scored 0.668 balanced accuracy on train, far below the model |

## Run it

The data is not in this repository. Download the competition files into `data/raw/`.

```bash
pip install -r requirements.txt
```

Run the notebooks in order.
