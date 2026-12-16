"""Task 0: recover a sparse bivariate cubic expression for shaft power.

Uses only speed (krpm) and observed flow (m^3/h) to predict power (W).
The 5-fold-CV backward-elimination path and one-standard-error rule are
performed using train1.csv only; test1.csv is used once for final evaluation.

AI-assisted: students must scrutinize and attribute use in exam report.

Usage: python Task0/task0_recover_pump_physics.py [--data-dir DIR] [--output-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = "power_w"
SPEED = "speed_rpm"
FLOW = "flow_m3_h"
# The constant α_00 is represented by LinearRegression(fit_intercept=True).
# The other fifteen terms complete the 4x4 polynomial candidate space.
TERMS = tuple((i, j) for i in range(4) for j in range(4) if (i, j) != (0, 0))


def load_dataset(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = (SPEED, FLOW, TARGET)
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    if data.empty:
        raise ValueError(f"{path}: empty CSV")
    for name in required:
        data[name] = pd.to_numeric(data[name], errors="raise")
    if not np.isfinite(data.loc[:, required].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: nonfinite speed, flow or power")
    return data


def polynomial_features(data: pd.DataFrame) -> pd.DataFrame:
    n = data[SPEED].to_numpy(dtype=float) / 1000.0  # REQUIRED: rpm to krpm
    q = data[FLOW].to_numpy(dtype=float)
    return pd.DataFrame(
        {f"n{i}_Q{j}": n ** i * q ** j for i, j in TERMS}, index=data.index
    )


def candidate_model():
    # Scaling fitted inside each CV fold avoids preprocessing leakage.
    return make_pipeline(StandardScaler(), LinearRegression(fit_intercept=True))


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate_data_dir(script: Path, user_data_dir: Path | None) -> Path:
    if user_data_dir is not None:
        if not all((user_data_dir / f).is_file() for f in ("train1.csv", "test1.csv")):
            raise FileNotFoundError(f"Missing train1.csv or test1.csv in {user_data_dir}")
        return user_data_dir
    guesses = [script.parent, script.parent.parent, script.parent.parent.parent,
               script.parent.parent.parent / "DSA_M1_M2", Path.cwd(),
               Path.cwd() / "DSA_M1_M2"]
    for folder in guesses:
        if all((folder / f).is_file() for f in ("train1.csv", "test1.csv")):
            return folder
    raise FileNotFoundError("Provide --data-dir with train1.csv and test1.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    data_dir = locate_data_dir(here, args.data_dir)
    output = args.output_dir or (here / "results")
    output.mkdir(parents=True, exist_ok=True)

    train_file, test_file = data_dir / "train1.csv", data_dir / "test1.csv"
    train, test = load_dataset(train_file), load_dataset(test_file)
    X, y = polynomial_features(train), train[TARGET].to_numpy(dtype=float)
    X_test, y_test = polynomial_features(test), test[TARGET].to_numpy(dtype=float)
    assert X.columns.tolist() == X_test.columns.tolist()
    assert len(X.columns) == 15 and len(set(X.columns)) == 15
    # Task 0 legitimately uses measured flow as a predictor for power.
    test_copy = train.copy()
    test_copy[TARGET] = -999
    pd.testing.assert_frame_equal(polynomial_features(train), polynomial_features(test_copy))

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X))
    for tr, va in folds:
        assert len(np.intersect1d(tr, va)) == 0

    @lru_cache(maxsize=None)
    def evaluate_subset(subset: tuple[str, ...]) -> tuple[float, ...]:
        errors = -cross_val_score(candidate_model(), X[list(subset)], y,
                                  cv=folds, scoring="neg_root_mean_squared_error",
                                  error_score="raise")
        return tuple(float(value) for value in errors)

    # Greedy backward elimination: at each size remove the term producing
    # the lowest *training-only* mean cross-validation RMSE.
    active = tuple(X.columns)
    history = []
    while True:
        fold_errors = np.asarray(evaluate_subset(active))
        record = {
            "number_of_terms": len(active),
            "cv_mean_rmse_W": float(np.mean(fold_errors)),
            "cv_standard_error_W": float(np.std(fold_errors, ddof=1) / np.sqrt(len(fold_errors))),
            "selected_terms": ";".join(active),
            **{f"fold_{i+1}_rmse_W": float(value) for i, value in enumerate(fold_errors)},
        }
        history.append(record)
        if len(active) == 1:
            break
        candidates = [tuple(term for term in active if term != dropped) for dropped in active]
        active = min(candidates, key=lambda x: np.mean(evaluate_subset(x)))

    best = min(history, key=lambda row: row["cv_mean_rmse_W"])
    cutoff = best["cv_mean_rmse_W"] + best["cv_standard_error_W"]
    selected = min((row for row in history if row["cv_mean_rmse_W"] <= cutoff),
                   key=lambda row: row["number_of_terms"])
    feature_names = selected["selected_terms"].split(";")
    fitted = candidate_model().fit(X[feature_names], y)
    pred = fitted.predict(X_test[feature_names])
    np.testing.assert_allclose(pred, pickle.loads(pickle.dumps(fitted)).predict(X_test[feature_names]), atol=0, rtol=0)

    residual = y_test - pred
    results = {
        "method": "Backward elimination + one-standard-error rule",
        "n_train": len(train), "n_test": len(test),
        "n_terms_excluding_intercept": len(feature_names),
        "min_cv_rmse_W": best["cv_mean_rmse_W"],
        "selected_cv_rmse_W": selected["cv_mean_rmse_W"],
        "selected_cv_se_W": selected["cv_standard_error_W"],
        "test_MAE_W": float(mean_absolute_error(y_test, pred)),
        "test_RMSE_W": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_R2": float(r2_score(y_test, pred)),
        "test_mean_signed_residual_W": float(np.mean(residual)),
    }

    # Recover original-unit coefficients, including α_00 (intercept).
    scaler, regressor = fitted.named_steps["standardscaler"], fitted.named_steps["linearregression"]
    coef = regressor.coef_ / scaler.scale_
    intercept = float(regressor.intercept_ - np.dot(coef, scaler.mean_))
    expression = ["P_hat [W] = sum(alpha_ij * (n_krpm)^i * (Q_m3h)^j)",
                  "All terms not listed have coefficient zero.",
                  f"alpha_00 = {intercept:.12g}"]
    coefficient_rows = [{"i": 0, "j": 0, "alpha": intercept}]
    for name, value in zip(feature_names, coef):
        i, j = (int(t) for t in name[1:].split("_Q"))
        coefficient_rows.append({"i": i, "j": j, "alpha": float(value)})
        expression.append(f"alpha_{i}{j} = {float(value):.12g}")
    expression += ["", "n_krpm = speed_rpm / 1000.",
                   "Physical-form caveat: this is a statistical estimate, not proof of the true generating law."]

    pd.DataFrame(history).to_csv(output / "task0_cv_results.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(output / "task0_coefficients.csv", index=False)
    pd.DataFrame({"flow_m3_h": test[FLOW], "actual_power_W": y_test,
                  "predicted_power_W": pred, "residual_W": residual}).to_csv(
                    output / "task0_predictions.csv", index=False)
    pd.DataFrame([results]).to_csv(output / "task0_metrics.csv", index=False)
    (output / "task0_equation.txt").write_text("\n".join(expression) + "\n", encoding="utf-8")
    joblib.dump({"model": fitted, "feature_names": feature_names}, output / "task0_model.joblib")
    reloaded = joblib.load(output / "task0_model.joblib")
    assert reloaded["feature_names"] == feature_names
    np.testing.assert_allclose(reloaded["model"].predict(X_test[feature_names]), pred, atol=0, rtol=0)
    metadata = {"seed": SEED, "cv": "KFold(5, shuffle=True)",
                "selection_rule": "smallest model within 1 SE of minimum mean CV RMSE",
                "scikit_learn_version": sklearn.__version__, "selected_terms": feature_names,
                "train1_sha256": checksum(train_file), "test1_sha256": checksum(test_file)}
    (output / "task0_config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(test[FLOW], residual, s=22, alpha=.72)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Measured flow Q (m³/h)",
           ylabel="Power residual: measured − predicted (W)",
           title="Task 0: test errors versus flow")
    fig.tight_layout()
    fig.savefig(output / "task0_residuals_vs_flow.png", dpi=200)
    plt.close(fig)

    # Check formula consistency in original units, independent of the pipeline.
    reconstructed = intercept + X_test[feature_names].to_numpy() @ coef
    np.testing.assert_allclose(pred, reconstructed, rtol=1e-11, atol=1e-7)
    print(json.dumps(results, indent=2))
    print("Final coefficients:", "\n".join(expression))
    print("Verified original-unit formula and saved artifacts:", output)


if __name__ == "__main__":
    main()
