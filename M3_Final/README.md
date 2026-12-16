# M3: Additional Machine Learning Models

Case 1 | Task 2 | Pump Flow Prediction


## File Structure

| File | Description |
|---|---|
| `M3.py` | M3a: Histogram Gradient Boosting, feature engineering, model training and evaluation. |
| `finalize.py` | M3b: Support Vector Regression, hyperparameter selection, convergence checks and final Case 1 model comparison. |
| `comparison.csv` | Input performance metrics from the preceding Case 1 models. |
| `predictions.csv` | Input test predictions from the preceding Case 1 models. |
| `results/` | Final model comparison, predictions, hyperparameter search results and evaluation outputs. |
| `requirements.txt` | Python dependencies required for the M3 implementations. |
| `README.md` | Documentation and execution instructions. |

## Overview

Two additional machine learning models are evaluated for pump flow prediction:

- **M3a:** Histogram Gradient Boosting (HGB).
- **M3b:** Support Vector Regression (SVR).

Both models use six input features derived from rotational speed, power and differential pressure.

## File Structure

| File | Description |
|---|---|
| `M3.py` | Histogram Gradient Boosting implementation |
| `finalize.py` | SVR training, evaluation and final model comparison |
| `comparison.csv` | Input comparison results from earlier Case 1 models |
| `predictions.csv` | Input predictions from earlier Case 1 models |
| `results/` | Generated model results and evaluation outputs |
| `requirements.txt` | Python dependencies |

## Execution

The recommended approach is to run the complete Case 1 workflow from the repository root:

```bash
python run_case1.py
```

This ensures that the preceding model results are generated and synchronized before the final comparison.

## Model Selection

Hyperparameters are selected using five-fold cross-validation on the training dataset.

SVR uses standardization fitted within each cross-validation fold. Convergence is checked during hyperparameter selection and final training.

The selected SVR hyperparameters are:

| Hyperparameter | Value |
|---|---|
| C | 6000 |
| Gamma | scale |
| Epsilon | 0.2 |
| Solver tolerance | 0.01 |
| Maximum iterations | 2,000,000 |

## Final Results

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| M3a: Histogram Gradient Boosting | 1.0744 | 0.7110 | 0.8847 | 0.994629 |
| M3b: Support Vector Regression | 0.6888 | 0.4674 | 0.6252 | 0.997318 |

Flow prediction errors are expressed in m³/h.

SVR achieved the lowest CV RMSE and test RMSE among the evaluated Case 1 models.

## Limitations

- The selected SVR value of C lies at the upper boundary of the search grid.
- Validation sensitivity experiments use fixed selected hyperparameters rather than nested cross-validation.
- The test dataset was inspected during earlier development.
- Lower observed prediction errors do not establish statistical superiority.

## Results and Navigation

- [Final model comparison](results/comparison.csv)
- [Final model predictions](results/predictions.csv)
- [All evaluation results](results/)
- [Main project README](../README.md)
