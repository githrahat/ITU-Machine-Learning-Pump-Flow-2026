# Supplementary Evaluation

This folder contains additional model evaluation and robustness experiments for Case 1 and Task 0. Exploratory data analysis is handled separately in `Case1_EDA/case1_eda.py`.

## Experiments

- Feature ablation
- Cross-validation sensitivity
- FFNN random seed and training epoch sensitivity
- Alternative Random Forest, Ridge and SVR models
- Paired bootstrap comparison of FFNN and Histogram Gradient Boosting
- Regional prediction errors across flow ranges
- Residual analysis for all five final Case 1 models
- Task 0 coefficient stability and physical consistency
- Custom Decision Tree edge-case checks

## Running the evaluation

From the repository root:

`python Supplementary_Evaluation/supplementary_evaluation.py --data-dir DSA_M1_M2`

Required libraries: NumPy, pandas, scikit-learn, Matplotlib and threadpoolctl.

## Model evaluation

The final prediction analysis uses saved predictions from `M3_Final/results/predictions.csv`, covering:

- Task1: Linear Regression
- M1: Decision Tree
- M2: Feedforward Neural Network
- M3a: Histogram Gradient Boosting
- M3b: Support Vector Regression

## Methodological limitations

Candidate model experiments use training data only. Saved test predictions are used for retrospective error analysis, not further model selection.

Feature ablation and sensitivity experiments use fixed hyperparameters and are exploratory rather than nested cross-validation. Expanding time-series folds have smaller training sets than shuffled and blocked folds.

Bootstrap intervals are conditional on the fitted models and should not be interpreted as definitive significance tests.

Task 0 coefficient stability uses a fixed polynomial term subset. Physical consistency is checked at observed training points only.

Earlier training-only experiments retain their original configurations. Existing result files may act as checkpoints and must not be reused with different datasets. Full recomputation following repository restructuring remains to be verified.

