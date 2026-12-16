"""Optional corrected Task 1 reference solution for review with the Task 1 owner.

Unlike the earlier uploaded notebook, evaluates all official test1 observations
and fits the final model on all 480 training observations after CV selection.
Only n, P, delta_p and deterministic transforms are used. Training selection
uses train1 only. Not a modification of the teammates' GitHub files.

Usage: python task1_linear_regression_review_version.py --data-dir DIR
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def make_features(df):
    n = df['speed_rpm'] / 1000  # krpm, improves coefficient scales
    p = df['power_w']
    dp = df['outlet_pressure_bar'] - df['inlet_pressure_bar']
    return pd.DataFrame({
        'n_krpm': n,
        'P_w': p,
        'delta_p_bar': dp,
        'n_times_P': n * p,
        'n_times_delta_p': n * dp,
        'P_times_delta_p': p * dp,
        'n_sq': n ** 2,
        'P_sq': p ** 2,
        'delta_p_sq': dp ** 2,
        'n_cu': n ** 3,
    }, index=df.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'task1_review_results')
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    train, test = (pd.read_csv(args.data_dir / f) for f in ('train1.csv', 'test1.csv'))
    X, Xt = make_features(train), make_features(test)
    y, yt = train.flow_m3_h.to_numpy(), test.flow_m3_h.to_numpy()
    for arr in (X, Xt, y, yt):
        if not np.isfinite(np.asarray(arr, dtype=float)).all():
            raise ValueError('Missing or non-finite data')
    assert X.columns.tolist() == Xt.columns.tolist()
    pd.testing.assert_frame_equal(X, make_features(train.assign(flow_m3_h=-999)))

    # Pre-registered candidate families: ordinary linear, plus interactions,
    # plus polynomial terms. Select using training-only CV, not test error.
    candidates = {
        'raw_three': list(X.columns[:3]),
        'with_interactions': list(X.columns[:6]),
        'polynomial_degree_2_plus_n3': list(X.columns),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    records = []
    for name, cols in candidates.items():
        model = make_pipeline(StandardScaler(), LinearRegression())
        fold_rmse = -cross_val_score(model, X[cols], y, cv=cv,
                                    scoring='neg_root_mean_squared_error', error_score='raise')
        records.append({'feature_set': name, 'features': cols, 'cv_rmse_m3_h': float(fold_rmse.mean()),
                        'cv_sd_m3_h': float(fold_rmse.std(ddof=1))})
    chosen = min(records, key=lambda a: a['cv_rmse_m3_h'])
    features = chosen['features']
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X[features], y)
    pred = model.predict(Xt[features])
    residual = yt - pred
    results = {'model': 'Task 1 Linear Regression with engineered features',
               'chosen_family': chosen['feature_set'],
               'cv_rmse_m3_h': chosen['cv_rmse_m3_h'],
               'test_count': len(test),
               'test_MAE_m3_h': float(mean_absolute_error(yt, pred)),
               'test_RMSE_m3_h': float(np.sqrt(mean_squared_error(yt, pred))),
               'test_R2': float(r2_score(yt, pred))}
    sc, reg = model.named_steps['standardscaler'], model.named_steps['linearregression']
    coefficients = reg.coef_ / sc.scale_
    intercept = float(reg.intercept_ - coefficients @ sc.mean_)
    coefficient_df = pd.DataFrame({'feature': ['intercept', *features],
                                   'coefficient': [intercept, *coefficients]})
    coefficient_df.to_csv(args.output_dir / 'task1_coefficients.csv', index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'features'} for r in records]).to_csv(
        args.output_dir / 'task1_cv.csv', index=False)
    test.assign(predicted_flow_m3_h=pred, residual_m3_h=residual).to_csv(
        args.output_dir / 'task1_test_predictions.csv', index=False)
    pd.DataFrame([results]).to_csv(args.output_dir / 'task1_metrics.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(yt, residual, s=22, alpha=.7)
    ax.axhline(0, color='black', linestyle='--')
    ax.set(xlabel='Actual flow (m³/h)', ylabel='Actual − predicted (m³/h)', title='Task 1 residuals')
    fig.tight_layout(); fig.savefig(args.output_dir / 'task1_residuals.png', dpi=200); plt.close(fig)
    print(json.dumps(results, indent=2))
    print(coefficient_df.to_string(index=False))


if __name__ == '__main__':
    main()
