# Supplementary Evaluation

Case 1 | Additional Model Evaluation and Robustness Analysis

## Overview

This directory contains additional evaluation and robustness experiments for Case 1 and Task 0.

The experiments investigate model sensitivity, feature importance, validation strategies, prediction errors and implementation correctness.

Exploratory data analysis is handled separately in the Case1_EDA directory.

## File Structure

| File | Description |
|---|---|
| `supplementary_evaluation.py` | Additional model evaluation, sensitivity analysis and robustness experiments |
| `results/` | Generated experimental results, statistical analyses and evaluation plots |
| `README.md` | Documentation and execution instructions |

## Execution

The recommended approach is to run the complete Case 1 workflow from the repository root:

```bash
python run_case1.py
```

Alternatively, execute the supplementary evaluation independently:

```bash
python Supplementary_Evaluation/supplementary_evaluation.py --data-dir Data
```

The independent execution requires the preceding Case 1 model results to be available.

Required libraries include NumPy, pandas, scikit-learn, Matplotlib and threadpoolctl. Dependencies are specified in the root requirements.txt file.

## Experiments

| Experiment | Purpose |
|---|---|
| Feature ablation | Investigate the contribution of different input feature configurations |
| Cross-validation sensitivity | Compare shuffled, blocked and expanding validation strategies |
| FFNN random seed sensitivity | Evaluate sensitivity to neural network initialization |
| FFNN training epoch sensitivity | Investigate the effect of training duration |
| Alternative models | Explore Random Forest, Ridge Regression and SVR |
| Paired bootstrap comparison | Estimate uncertainty in performance differences between FFNN and Histogram Gradient Boosting |
| Regional prediction errors | Evaluate prediction accuracy across different flow ranges |
| Residual analysis | Investigate prediction errors for all five final Case 1 models |
| Task 0 coefficient stability | Assess the stability of selected polynomial coefficients |
| Task 0 physical consistency | Evaluate physical consistency at observed training points |
| Decision Tree edge-case checks | Assess custom implementation behaviour under specific input conditions |

## Model Evaluation

The final prediction analysis uses saved predictions from:

`M3_Final/results/predictions.csv`

The analysis covers all five primary Case 1 models:

- **Task 1:** Linear Regression.
- **M1:** Decision Tree.
- **M2:** Feedforward Neural Network.
- **M3a:** Histogram Gradient Boosting.
- **M3b:** Support Vector Regression.

Supplementary experiments provide additional insight into model behaviour and robustness. They do not replace the primary model configurations or final performance comparison.

## Methodological Limitations

- Candidate model experiments use training data only.
- Saved test predictions are used for retrospective error analysis, not further model selection.
- Feature ablation and sensitivity experiments use fixed hyperparameters and are exploratory rather than nested cross-validation.
- Expanding time-series folds have smaller training sets than shuffled and blocked folds, which limits direct comparability.
- Bootstrap intervals are conditional on the fitted models and should not be interpreted as definitive significance tests.
- Task 0 coefficient stability is evaluated using a fixed polynomial term subset.
- Physical consistency is checked at observed training points only and does not guarantee physically consistent extrapolation.

## Reproducibility

Earlier training-only experiments retain their original configurations and may reuse previously generated results.

Final prediction diagnostics were regenerated using the updated Case 1 predictions.

Not all supplementary training experiments have been independently recomputed in the final environment. Cached results must not be reused with different datasets.

## Results and Navigation

- [Supplementary evaluation results](results/)
- [Final Case 1 model comparison](../M3_Final/results/comparison.csv)
- [Final Case 1 predictions](../M3_Final/results/predictions.csv)
- [Case 1 exploratory data analysis](../Case1_EDA/)
- [Task 0: Pump Physics Recovery](../Task0/)
- [Task 1, M1 and M2](../M1_M2_final/)
- [M3: Additional Machine Learning Models](../M3_Final/)
- [Main project README](../README.md)
