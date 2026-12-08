import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import custom models directly from M1.py and M2.py in the same folder
from M1 import CustomDecisionTreeRegressor
from M2 import CustomMLPRegressor

EPS = 1e-12
TARGET = "flow_m3_h"


def make_features(df):
    out = pd.DataFrame(index=df.index)
    out["speed_rpm"] = df["speed_rpm"]
    out["power_w"] = df["power_w"]
    out["inlet_pressure_bar"] = df["inlet_pressure_bar"]
    out["outlet_pressure_bar"] = df["outlet_pressure_bar"]
    out["delta_p_bar"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]

    out["power_per_rpm"] = df["power_w"] / (df["speed_rpm"] + EPS)
    out["power_over_delta_p"] = df["power_w"] / (out["delta_p_bar"].abs() + EPS)
    out["speed_x_delta_p"] = df["speed_rpm"] * out["delta_p_bar"]
    return out


def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    max_err = float(np.max(np.abs(y_true - y_pred)))
    return rmse, mae, r2, max_err


if __name__ == "__main__":
    # 1. Load & prepare data (identical split for a fair comparison)
    df = pd.read_csv("train1.csv").sort_values(["pump_id", "elapsed_s"]).reset_index(drop=True)
    X_all = make_features(df)
    y_all = df[TARGET].values

    split = int(len(df) * 0.8)  # chronological 80/20 split
    X_tr_df, X_te_df = X_all.iloc[:split], X_all.iloc[split:]
    X_tr, X_te = X_tr_df.values, X_te_df.values
    y_tr, y_te = y_all[:split], y_all[split:]

    print(f"Dataset: {len(df)} rows | Train: {len(y_tr)} | Test: {len(y_te)} | Features: {X_all.shape[1]}\n")

    # 2. Train & evaluate M1: Custom Decision Tree Regressor
    print("-- Training M1: CustomDecisionTreeRegressor --")
    t0 = time.time()
    m1 = CustomDecisionTreeRegressor(max_depth=6, min_samples_leaf=5)
    m1.fit(X_tr, y_tr)
    t_fit_m1 = time.time() - t0

    t0 = time.time()
    pred_m1 = m1.predict(X_te)
    t_pred_m1 = (time.time() - t0) * 1000  # ms

    # 3. Train & evaluate M2: Custom MLP Regressor (with standardization)
    print("-- Training M2: CustomMLPRegressor --")
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(y_tr.reshape(-1, 1))
    Xs_tr, Xs_te = sx.transform(X_tr), sx.transform(X_te)
    ys_tr = sy.transform(y_tr.reshape(-1, 1)).ravel()
    inv = lambda p: sy.inverse_transform(np.array(p).reshape(-1, 1)).ravel()

    t0 = time.time()
    m2 = CustomMLPRegressor(hidden=(32, 16), activation="relu", lr=0.05, epochs=3000, seed=0)
    m2.fit(Xs_tr, ys_tr, verbose=False)
    t_fit_m2 = time.time() - t0

    t0 = time.time()
    pred_m2 = inv(m2.predict(Xs_te))
    t_pred_m2 = (time.time() - t0) * 1000  # ms

    # Baseline (mean predictor)
    pred_base = np.full_like(y_te, y_tr.mean())

    # 4. Numerical Comparison Table
    results = []
    for name, preds, t_fit, t_pred in [
        ("Baseline (Train Mean)", pred_base, 0.0, 0.0),
        ("M1: Custom Decision Tree", pred_m1, t_fit_m1, t_pred_m1),
        ("M2: Custom MLP Neural Net", pred_m2, t_fit_m2, t_pred_m2),
    ]:
        rmse, mae, r2, max_err = compute_metrics(y_te, preds)
        results.append({
            "Model": name,
            "RMSE [m3/h]": rmse,
            "MAE [m3/h]": mae,
            "R2": r2,
            "Max Err [m3/h]": max_err,
            "Fit Time [s]": t_fit,
            "Predict Time [ms]": t_pred
        })

    summary_df = pd.DataFrame(results)
    print("\n" + "=" * 88)
    print("HEAD-TO-HEAD COMPARISON ON TEST SET (train1.csv 20% holdout)")
    print("=" * 88)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 88)

    # Determine winner automatically based on RMSE and R2
    rmse_m1, mae_m1, r2_m1, _ = compute_metrics(y_te, pred_m1)
    rmse_m2, mae_m2, r2_m2, _ = compute_metrics(y_te, pred_m2)

    if rmse_m1 < rmse_m2:
        diff_pct = ((rmse_m2 - rmse_m1) / rmse_m2) * 100
        winner = f"M1 (Custom Decision Tree) is better by {diff_pct:.2f}% lower RMSE ({rmse_m1:.3f} vs {rmse_m2:.3f})"
    else:
        diff_pct = ((rmse_m1 - rmse_m2) / rmse_m1) * 100
        winner = f"M2 (Custom MLP) is better by {diff_pct:.2f}% lower RMSE ({rmse_m2:.3f} vs {rmse_m1:.3f})"

    print(f"\nVERDICT: {winner}\n")

    # 5. Comparison Plots
    res_m1 = y_te - pred_m1
    res_m2 = y_te - pred_m2

    # FIGURE 1: Metrics Bar Charts & Scatter Parity Plot (1x3)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))

    # Subplot 1: RMSE & MAE comparison
    models_labels = ["M1 (Decision Tree)", "M2 (MLP)"]
    x_idx = np.arange(len(models_labels))
    width = 0.35
    b1 = ax[0].bar(x_idx - width / 2, [rmse_m1, rmse_m2], width, label="RMSE [m3/h]", color="steelblue")
    b2 = ax[0].bar(x_idx + width / 2, [mae_m1, mae_m2], width, label="MAE [m3/h]", color="coral")
    ax[0].set_xticks(x_idx)
    ax[0].set_xticklabels(models_labels)
    ax[0].set_ylabel("Error [m3/h] (lower is better)")
    ax[0].set_title("Error Metrics: M1 vs M2")
    ax[0].legend()
    ax[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax[0].annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                       xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    # Subplot 2: R2 Score comparison
    b3 = ax[1].bar(models_labels, [r2_m1, r2_m2], width=0.45, color=["seagreen", "mediumpurple"])
    ax[1].set_ylim(min(0.0, min(r2_m1, r2_m2) - 0.1), 1.05)
    ax[1].set_ylabel("R2 Score (higher is better)")
    ax[1].set_title("Explained Variance (R2): M1 vs M2")
    ax[1].grid(axis="y", alpha=0.3)
    for bar in b3:
        h = bar.get_height()
        ax[1].annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                       xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    # Subplot 3: Predicted vs Actual scatter
    ax[2].scatter(y_te, pred_m1, s=14, alpha=0.6, color="steelblue", label=f"M1 Tree (R2={r2_m1:.3f})")
    ax[2].scatter(y_te, pred_m2, s=14, alpha=0.6, marker="x", color="darkorange", label=f"M2 MLP (R2={r2_m2:.3f})")
    lims = [y_te.min(), y_te.max()]
    ax[2].plot(lims, lims, "k--", lw=1.2, label="Ideal (y = x)")
    ax[2].set_xlabel("Actual Flow [m3/h]")
    ax[2].set_ylabel("Predicted Flow [m3/h]")
    ax[2].set_title("Predictions vs Actual (Test Set)")
    ax[2].legend()
    ax[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("m1_vs_m2_comparison.png", dpi=140)
    plt.close(fig)
    print("Saved comparison chart to: m1_vs_m2_comparison.png")

    # FIGURE 2: Temporal Tracking & Error Distribution (2x2)
    fig2, ax2 = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Temporal tracking (first 250 test samples)
    n_show = min(250, len(y_te))
    ax2[0, 0].plot(y_te[:n_show], color="black", lw=1.8, label="Actual [m3/h]")
    ax2[0, 0].plot(pred_m1[:n_show], "--", color="steelblue", lw=1.5, label="M1 (Decision Tree)")
    ax2[0, 0].plot(pred_m2[:n_show], ":", color="darkorange", lw=1.8, label="M2 (MLP)")
    ax2[0, 0].set_title(f"Time-Series Tracking (First {n_show} Test Samples)")
    ax2[0, 0].set_xlabel("Chronological Sample Index")
    ax2[0, 0].set_ylabel("Flow [m3/h]")
    ax2[0, 0].legend()
    ax2[0, 0].grid(True, alpha=0.3)

    # 2. Absolute Error over time
    ax2[0, 1].plot(np.abs(res_m1)[:n_show], color="steelblue", alpha=0.8, lw=1.2, label=f"M1 |Error| (MAE={mae_m1:.2f})")
    ax2[0, 1].plot(np.abs(res_m2)[:n_show], color="darkorange", alpha=0.8, lw=1.2, label=f"M2 |Error| (MAE={mae_m2:.2f})")
    ax2[0, 1].set_title(f"Absolute Error Over Time (First {n_show} Test Samples)")
    ax2[0, 1].set_xlabel("Chronological Sample Index")
    ax2[0, 1].set_ylabel("|Actual - Predicted| [m3/h]")
    ax2[0, 1].legend()
    ax2[0, 1].grid(True, alpha=0.3)

    # 3. Residuals distribution (Overlaid Histograms)
    bins = np.linspace(min(res_m1.min(), res_m2.min()), max(res_m1.max(), res_m2.max()), 35)
    ax2[1, 0].hist(res_m1, bins=bins, alpha=0.6, color="steelblue", edgecolor="white",
                   label=f"M1 Residuals (Std={res_m1.std():.2f})")
    ax2[1, 0].hist(res_m2, bins=bins, alpha=0.6, color="darkorange", edgecolor="white",
                   label=f"M2 Residuals (Std={res_m2.std():.2f})")
    ax2[1, 0].axvline(0, color="crimson", linestyle="--", lw=1.5)
    ax2[1, 0].set_title("Residuals Distribution Comparison")
    ax2[1, 0].set_xlabel("Residual (Actual - Predicted) [m3/h]")
    ax2[1, 0].set_ylabel("Frequency")
    ax2[1, 0].legend()
    ax2[1, 0].grid(True, alpha=0.3)

    # 4. Residuals vs Predicted
    ax2[1, 1].scatter(pred_m1, res_m1, s=14, alpha=0.55, color="steelblue", label="M1 (Tree)")
    ax2[1, 1].scatter(pred_m2, res_m2, s=14, alpha=0.55, marker="x", color="darkorange", label="M2 (MLP)")
    ax2[1, 1].axhline(0, color="crimson", linestyle="--", lw=1.5)
    ax2[1, 1].set_title("Residuals vs Predicted Values")
    ax2[1, 1].set_xlabel("Predicted Flow [m3/h]")
    ax2[1, 1].set_ylabel("Residual [m3/h]")
    ax2[1, 1].legend()
    ax2[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("m1_vs_m2_diagnostics.png", dpi=140)
    plt.close(fig2)
    print("Saved diagnostics chart to: m1_vs_m2_diagnostics.png")

    # 6. Optional: Evaluate both on test1.csv if target column exists
    if os.path.exists("test1.csv"):
        df_test = pd.read_csv("test1.csv")
        X_test_raw = make_features(df_test)[X_all.columns].values

        # Refit both on 100% of train1.csv
        m1_full = CustomDecisionTreeRegressor(max_depth=6, min_samples_leaf=5).fit(X_all.values, y_all)
        sx_full = StandardScaler().fit(X_all.values)
        sy_full = StandardScaler().fit(y_all.reshape(-1, 1))
        m2_full = CustomMLPRegressor(hidden=(32, 16), activation="relu", lr=0.05, epochs=3000, seed=0)
        m2_full.fit(sx_full.transform(X_all.values), sy_full.transform(y_all.reshape(-1, 1)).ravel())

        p1_test = m1_full.predict(X_test_raw)
        p2_test = sy_full.inverse_transform(m2_full.predict(sx_full.transform(X_test_raw)).reshape(-1, 1)).ravel()

        if TARGET in df_test.columns:
            y_test = df_test[TARGET].values
            print("\n" + "=" * 65)
            print("FINAL EVALUATION ON 'test1.csv'")
            print("=" * 65)
            for name, preds in [("M1: Custom Decision Tree", p1_test), ("M2: Custom MLP", p2_test)]:
                rmse, mae, r2, max_err = compute_metrics(y_test, preds)
                print(f"{name:<28} RMSE={rmse:7.3f} | MAE={mae:7.3f} | R2={r2:6.4f}")