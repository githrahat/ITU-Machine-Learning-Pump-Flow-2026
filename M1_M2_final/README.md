# Task 1, M1 and M2: Pump Flow Prediction

Case 1 | Tasks 1 and 2 | Single-Pump Analysis

## Overview

This directory contains the Linear Regression baseline and two custom machine learning models for predicting pump flow rates:

- **Task 1:** Linear Regression.
- **M1:** Decision Tree Regressor.
- **M2:** Feedforward Neural Network (FFNN).

The Decision Tree and Feedforward Neural Network are implemented from scratch using NumPy. Scikit-learn reference implementations are used for correctness checks.

## File Structure

| File | Description |
|---|---|
| `task1.py` | Linear Regression features and baseline implementation |
| `models.py` | Custom Decision Tree and Feedforward Neural Network implementations |
| `compare.py` | Cross-validation, hyperparameter selection, correctness checks, model training and evaluation |
| `results/` | Generated model results, predictions and validation outputs |
| `README.md` | Documentation and execution instructions |

### Results Directory

| File | Description |
|---|---|
| `comparison.csv` | Model performance metrics |
| `predictions.csv` | Actual and predicted test flow rates |
| `cv_results.csv` | Cross-validation results for all evaluated configurations |
| `selected.json` | Selected model hyperparameters |
| `correctness.json` | Custom model correctness and reference implementation checks |

## Execution

The recommended approach is to run the complete Case 1 workflow from the repository root:

```bash
python run_case1.py
```

Alternatively, execute the model comparison script independently:

```bash
python M1_M2_final/compare.py --data-dir Data
```

The comparison script evaluates Linear Regression, Decision Tree, Feedforward Neural Network and Histogram Gradient Boosting. Support Vector Regression is evaluated separately in the M3 directory.

## Model Methodology

### Task 1: Linear Regression

Linear Regression provides a baseline for comparing the nonlinear machine learning models.

The model uses features derived from rotational speed, power and differential pressure, including polynomial and interaction terms.

Three feature configurations containing 3, 6 and 10 features are evaluated using cross-validation.

The selected configuration contains 10 features.

### M1: Decision Tree

The custom Decision Tree recursively partitions the feature space to minimize prediction error.

Tree depth and minimum leaf size are selected using cross-validation.

| Hyperparameter | Selected Value |
|---|---|
| Maximum depth | 10 |
| Minimum samples per leaf | 1 |

### M2: Feedforward Neural Network

The custom Feedforward Neural Network uses fully connected layers, forward propagation, backpropagation and gradient descent.

Input features and target values are standardized using training data within each cross-validation fold.

| Hyperparameter | Selected Value |
|---|---|
| Hidden layers | 2 |
| Hidden layer sizes | 32, 16 |
| Activation function | ReLU |
| Learning rate | 0.05 |
| Training epochs | 2000 |

## Model Selection and Validation

All models are evaluated using a common validation procedure:

- Five-fold shuffled cross-validation.
- Random seed of 42 for fold generation.
- Hyperparameter selection based on mean cross-validation RMSE.
- Final training using all 480 training observations.
- Evaluation on the 120 test observations.

The custom implementations are additionally checked using:

- Decision Tree comparison against scikit-learn.
- Numerical gradient checking for the neural network.
- Neural network comparison against a scikit-learn reference implementation under matched training conditions.

## Final Results

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Task 1: Linear Regression | 1.2378 | 0.8337 | 1.1215 | 0.991370 |
| M1: Decision Tree | 1.6412 | 1.1619 | 1.4131 | 0.986299 |
| M2: Feedforward Neural Network | 0.9337 | 0.8079 | 1.0012 | 0.993122 |

Flow prediction errors are expressed in m³/h.

The Feedforward Neural Network achieved the lowest cross-validation RMSE and test RMSE among these three models.

## Limitations

- Hyperparameter selection is restricted to the evaluated search grids.
- Shuffled cross-validation may not fully represent temporal dependencies.
- The test dataset was inspected during earlier development.
- Additional neural network sensitivity experiments are documented separately and are not incorporated into the primary model configuration.
- Lower observed prediction errors do not establish statistical superiority.

## Results and Navigation

- [Model comparison](results/comparison.csv)
- [Model predictions](results/predictions.csv)
- [Cross-validation results](results/cv_results.csv)
- [Selected hyperparameters](results/selected.json)
- [Implementation correctness checks](results/correctness.json)
- [M3: Additional machine learning models](../M3_Final/)
- [Final Case 1 model comparison](../M3_Final/results/comparison.csv)
- [Supplementary evaluation](../Supplementary_Evaluation/)
- [Main project README](../README.md)
