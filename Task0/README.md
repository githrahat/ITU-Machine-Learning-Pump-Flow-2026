# Task 0: Recovering Pump Physics

Case 1 | Polynomial Regression and Feature Selection

## Overview

Task 0 investigates the relationship between pump rotational speed, volumetric flow rate and power consumption.

The objective is to recover a sparse polynomial expression that predicts pump power using measured rotational speed and flow rate.

## File Structure

| File | Description |
|---|---|
| `task0_recover_pump_physics.py` | Polynomial feature generation, feature selection, model training and evaluation |
| `results/` | Generated coefficients, model predictions, evaluation metrics and plots |
| `README.md` | Documentation and execution instructions |

### Results Directory

| File | Description |
|---|---|
| `task0_coefficients.csv` | Selected polynomial coefficients in original physical units |
| `task0_config.json` | Model configuration, validation settings and dataset checksums |
| `task0_cv_results.csv` | Cross-validation results for the backward elimination procedure |
| `task0_equation.txt` | Recovered polynomial expression |
| `task0_metrics.csv` | Final model performance metrics |
| `task0_model.joblib` | Saved trained regression model |
| `task0_predictions.csv` | Actual power, predicted power and residuals |
| `task0_residuals_vs_flow.png` | Test prediction errors plotted against measured flow |

## Execution

The recommended approach is to run the complete Case 1 workflow from the repository root:

```bash
python run_case1.py
```

Alternatively, execute Task 0 independently:

```bash
python Task0/task0_recover_pump_physics.py --data-dir Data
```

The script uses `train1.csv` and `test1.csv` from the Data directory.

Generated outputs are saved in `Task0/results/`.

## Model Methodology

### Polynomial Representation

Pump power is represented using a bivariate polynomial:

$$
\hat{P}(n,Q)=\sum_{i=0}^{3}\sum_{j=0}^{3}\alpha_{ij}n^iQ^j
$$

Where:

- $P$ is pump power in watts (W).
- $n$ is rotational speed in thousands of revolutions per minute (krpm).
- $Q$ is volumetric flow rate in cubic metres per hour (m³/h).
- $\alpha_{ij}$ represents the polynomial coefficients.

The initial candidate space contains 15 polynomial features and an intercept.

### Feature Selection

Polynomial terms are selected using greedy backward elimination and the one-standard-error rule.

The selection procedure consists of:

1. Generate all 15 candidate polynomial features.
2. Evaluate the full model using five-fold cross-validation.
3. Iteratively remove the feature whose exclusion produces the lowest cross-validation RMSE.
4. Identify the model with the minimum mean cross-validation RMSE.
5. Select the smallest model within one standard error of the minimum.
6. Refit the selected model using the complete training dataset.
7. Evaluate the final model on the test dataset.

Standardization is fitted within each cross-validation fold to prevent preprocessing leakage.

The final coefficients are converted back to their original physical units.

## Model Configuration

| Parameter | Value |
|---|---|
| Regression method | Ordinary Least Squares |
| Feature selection | Greedy backward elimination |
| Selection criterion | One-standard-error rule |
| Cross-validation | Five-fold shuffled KFold |
| Random seed | 42 |
| Initial polynomial features | 15 |
| Selected polynomial features | 8 |
| Training observations | 480 |
| Test observations | 120 |

The intercept is retained separately from the selected polynomial features.

## Final Results

| Metric | Value |
|---|---:|
| Test MAE (W) | 8.3223 |
| Test RMSE (W) | 10.8594 |
| Test R² | 0.999593 |
| Mean signed test residual (W) | -0.6263 |

The recovered polynomial provides a close approximation of measured pump power within the evaluated operating conditions.

The complete recovered expression is available in [task0_equation.txt](results/task0_equation.txt).

## Implementation Verification

The implementation includes checks for:

- Required dataset columns and finite numerical values.
- Correct conversion of rotational speed from rpm to krpm.
- Correct generation of all 15 polynomial features.
- Independence of input features from the target power values.
- Separation of training and validation observations.
- Consistency between saved and reloaded model predictions.
- Agreement between the recovered original-unit polynomial and the trained regression pipeline.

## Methodological Limitations

- Backward elimination is a greedy feature selection procedure and does not guarantee a globally optimal polynomial subset.
- Shuffled cross-validation may not fully account for temporal dependencies.
- Polynomial coefficients may be sensitive to correlations between polynomial features.
- High predictive accuracy does not establish that the recovered expression is the true physical generating law.
- Extrapolation beyond the observed operating conditions may produce unreliable predictions.
- Coefficient stability and physical consistency diagnostics are documented separately in the supplementary evaluation.

## Results and Navigation

- [Recovered polynomial equation](results/task0_equation.txt)
- [Polynomial coefficients](results/task0_coefficients.csv)
- [Cross-validation results](results/task0_cv_results.csv)
- [Final evaluation metrics](results/task0_metrics.csv)
- [Test predictions](results/task0_predictions.csv)
- [Residuals versus flow](results/task0_residuals_vs_flow.png)
- [Supplementary evaluation](../Supplementary_Evaluation/)
- [Main project README](../README.md)
