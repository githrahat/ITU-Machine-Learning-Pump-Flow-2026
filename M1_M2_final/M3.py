"""Case 1, Task 2 (M3): histogram gradient boosting for pump flow.
AI-assisted implementation; review and acknowledge in the exam report.
Run: python M3.py [--data-dir PATH] [--output-dir PATH]
"""
import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from threadpoolctl import threadpool_limits

SEED = 42
TARGET = 'flow_m3_h'
RAW = ['speed_rpm', 'power_w', 'inlet_pressure_bar', 'outlet_pressure_bar']
GRID = {'max_iter': [100, 200, 400], 'learning_rate': [0.03, 0.1],
        'max_leaf_nodes': [7, 15], 'min_samples_leaf': [5, 10]}


def load_data(path):
    df = pd.read_csv(path)
    values = df[RAW + [TARGET]].apply(pd.to_numeric, errors='raise')
    if df.empty or not np.isfinite(values.to_numpy()).all():
        raise ValueError(f'{path}: empty data or non-finite required values')
    return df.assign(**{c: values[c] for c in values})


def make_features(df):
    n, p = df['speed_rpm'], df['power_w']
    dp = df['outlet_pressure_bar'] - df['inlet_pressure_bar']
    eps = 1e-12
    X = pd.DataFrame({'speed_rpm': n, 'power_w': p, 'delta_p_bar': dp,
                      'power_per_rpm': p / (n + eps),
                      'power_over_delta_p': p / (dp.abs() + eps),
                      'speed_x_delta_p': n * dp}, index=df.index)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Non-finite engineered features')
    return X


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=here / 'results')
    args = parser.parse_args()
    candidates = [here, here.parent / 'DSA_M1_M2', here.parent, Path.cwd()]
    data = args.data_dir or next((p for p in candidates if all((p / f).is_file() for f in ['train1.csv', 'test1.csv'])), None)
    if data is None:
        parser.error('Could not locate train1.csv and test1.csv; specify --data-dir')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    train = load_data(data / 'train1.csv')
    X, y = make_features(train), train[TARGET]
    # Verify that target values cannot influence engineered inputs.
    pd.testing.assert_frame_equal(X, make_features(train.assign(**{TARGET: -999.0})))
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in cv.split(X):
        assert not np.intersect1d(tr, va).size
    model = HistGradientBoostingRegressor(loss='squared_error', random_state=SEED, early_stopping=False)
    search = GridSearchCV(model, GRID, scoring='neg_root_mean_squared_error', cv=cv,
                          refit=True, n_jobs=1, error_score='raise')
    with threadpool_limits(limits=1):
        search.fit(X, y)
    results = pd.DataFrame(search.cv_results_)
    results['mean_cv_rmse'] = -results['mean_test_score']
    results['std_cv_rmse'] = results['std_test_score']
    for i in range(5):
        results[f'fold_{i+1}_rmse'] = -results[f'split{i}_test_score']
    cols = ['rank_test_score', *['param_' + k for k in GRID], 'mean_cv_rmse', 'std_cv_rmse', *[f'fold_{i+1}_rmse' for i in range(5)]]
    results.sort_values('rank_test_score')[cols].to_csv(out / 'm3_cv_results.csv', index=False)
    # GridSearchCV(refit=True) has already fitted the winner on all training rows.
    test = load_data(data / 'test1.csv')
    Xt, yt = make_features(test), test[TARGET].to_numpy()
    assert list(X.columns) == list(Xt.columns)
    with threadpool_limits(limits=1):
        pred = search.best_estimator_.predict(Xt)
        joblib.dump(search.best_estimator_, out / 'm3_model.joblib')
        np.testing.assert_allclose(pred, joblib.load(out / 'm3_model.joblib').predict(Xt), rtol=0, atol=0)
        repeated = sklearn.base.clone(search.best_estimator_).fit(X, y)
        np.testing.assert_allclose(pred, repeated.predict(Xt), rtol=0, atol=0)
    assert pred.shape == yt.shape and np.isfinite(pred).all()
    residual = yt - pred
    rmse = float(np.sqrt(mean_squared_error(yt, pred)))
    np.testing.assert_allclose(rmse, np.sqrt(np.mean(residual**2)))
    metrics = {'model': 'Histogram Gradient Boosting', 'train_rows': len(train), 'test_rows': len(test),
               'cv_rmse': -search.best_score_, 'mae': mean_absolute_error(yt, pred), 'rmse': rmse,
               'r2': r2_score(yt, pred), 'mean_residual': float(residual.mean())}
    pd.DataFrame([metrics]).to_csv(out / 'm3_test_results.csv', index=False)
    test.assign(predicted_flow_m3_h=pred, residual_m3_h=residual).to_csv(out / 'm3_predictions.csv', index=False)
    config = {'seed': SEED, 'cv': '5-fold shuffled KFold', 'features': list(X.columns),
              'grid': GRID, 'best_params': search.best_params_, 'sklearn_version': sklearn.__version__,
              'numpy_version': np.__version__, 'pandas_version': pd.__version__,
              'checks': 'finite inputs and predictions; target independence; disjoint folds; save/reload; deterministic refit; RMSE agreement'}
    (out / 'm3_config.json').write_text(json.dumps(config, indent=2) + '\n')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(yt, residual, s=22, alpha=.75)
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set(xlabel='Actual flow (m³/h)', ylabel='Residual: actual − predicted (m³/h)', title='M3: Test residuals')
    fig.tight_layout(); fig.savefig(out / 'm3_residuals.png', dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5))
    lo, hi = min(yt.min(), pred.min()), max(yt.max(), pred.max())
    ax.scatter(yt, pred, s=22, alpha=.75)
    ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1)
    ax.set(xlabel='Actual flow (m³/h)', ylabel='Predicted flow (m³/h)', title='M3: Actual vs predicted')
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout(); fig.savefig(out / 'm3_actual_vs_predicted.png', dpi=200); plt.close(fig)
    print(json.dumps({'best_params': search.best_params_, **metrics}, indent=2))
    print('All correctness checks passed. Results:', out)


if __name__ == '__main__':
    main()
