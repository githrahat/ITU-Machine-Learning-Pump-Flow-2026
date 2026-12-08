import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
#----------------------------
#1. MLP FROM SCRATCH 
#----------------------------

def relu (z):
    return np.maximum(0.0, z)

def relu_grad(z):
    return (z > 0).astype(np.float64)

def tanh_grad(z):
    return 1.0 - np.tanh(z) ** 2

ACTIVATIONS = { 
    'relu': (relu, relu_grad),
    'tanh': (np.tanh, tanh_grad)
}

class CustomMLPRegressor:

#---constructor---
    def __init__(self, hidden=(32, 16), activation='relu', lr=0.05, epochs=3000, seed=0):
        self.hidden = tuple(hidden)
        self.act, self.act_grad = ACTIVATIONS[activation]
        self.activation = activation
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.W, self.b =  [], []
        self.loss_curve = []
        self.val_loss_curve = []


#---initialization---
    def init_weights(self, n_in):
        rng= np.random.RandomState(self.seed)
        sizes  = [n_in, *self.hidden, 1] #8, 32, 16, 1
        self.W, self.b =  [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            self.W.append(rng.uniform(-bound, bound, (fan_in, fan_out)))
            self.b.append(rng.uniform(-bound, bound, fan_out))


#---forward---
    def forward(self,X):
        A, Z = [X], []
        for l in range(len(self.W)):
            z = A[-1] @ self.W[l] + self.b[l]
            Z.append(z)
            A.append(self.act(z) if l < len(self.W) - 1 else z)  # last layer is linear
        return Z, A

    @staticmethod
    def _loss(y, y_hat):
        return 0.5 * np.mean((y_hat-y) ** 2)

    

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.forward(X)[1][-1].ravel()

    

    #---backward---
    def _gradients(self, X, y):
        Z, A = self.forward(X)
        N = len(X)
        y = y.reshape(-1, 1)
        loss = self._loss(y,A[-1])

        dW, db = [None] * len(self.W), [None] *len(self.W)
        delta = (A[-1] - y) / N
        for l in range(len(self.W) -1, -1, -1):
            dW[l] = A[l].T @ delta 
            db[l] = delta.sum(axis=0)
            if l > 0:
                delta = (delta @ self.W[l].T) * self.act_grad(Z[l-1])
        return loss, dW, db


    #---training---
    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if not self.W:
            self.init_weights(X.shape[1])
        self.loss_curve_, self.val_loss_curve_ = [], []

        for ep in range(self.epochs):
            loss, dW, db = self._gradients(X, y)
            for l in range(len(self.W)):
                self.W[l] -= self.lr * dW[l]
                self.b[l] -= self.lr * db[l]
            self.loss_curve_.append(loss)
            if X_val is not None:
                self.val_loss_curve_.append(self._loss(y_val.reshape(-1, 1), self.predict(X_val).reshape(-1, 1)))
            if verbose and ep % 500 == 0:
                print(f"epoch {ep:5d} loss={loss: .6f}")
        return self


#----------------------------
#2. Gradient check
#----------------------------

def gradient_check(n_in=8, seed=1):
    rng  = np.random.RandomState(seed)
    X, y = rng.randn(20, n_in), rng.randn(20)
    net = CustomMLPRegressor(hidden=(6,4), activation="tanh", seed=seed)
    net.init_weights(n_in)
    _, dW, db =  net._gradients(X, y)

    h, worst = 1e-6, 0.0
    for params, grads in ((net.W, dW), (net.b, db)):
        for P, G in zip(params, grads):
            it = np.nditer(P, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                old = P[idx]
                P[idx] = old + h; lp = net._loss(y.reshape(-1, 1), net.forward(X)[1][-1])
                P[idx] = old - h; lm = net._loss(y.reshape(-1, 1), net.forward(X)[1][-1])
                P[idx] = old
                num = (lp - lm) / (2*h)
                rel = abs(num - G[idx]) / max(1e-12, abs(num) + abs(G[idx]))
                worst =  max(worst, rel)
    return worst


#----------------------------
#3. Data
#----------------------------
EPS = 1e-6
TARGET = "flow_m3_h"

def make_features(df):
    out = pd.DataFrame(index=df.index)
    out["speed_rpm"] = df["speed_rpm"]
    out["power_w"] = df["power_w"]
    out["inlet_pressure_bar"] = df["inlet_pressure_bar"]
    out["outlet_pressure_bar"] =df["outlet_pressure_bar"]
    out["delta_p_bar"] =df["outlet_pressure_bar"] -  df["inlet_pressure_bar"]

    out["power_per_rpm"] = df["power_w"] / (df["speed_rpm"] + EPS)
    out["power_over_delta_p"] = df["power_w"] / (out["delta_p_bar"].abs() + EPS)
    out["speed_x_delta_p"] = df["speed_rpm"] * out["delta_p_bar"]
    return out

def metrics(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name: <34} RMSE={rmse:7.3f} MAE={mean_absolute_error(y_true, y_pred): 7.3f} R2={r2_score(y_true, y_pred):7.3f}")


if __name__ == "__main__":
    HIDDEN, ACT, LR, EPOCHS = (32, 16), "relu", 0.05, 3000

    #--3.1 Gradient check--
    print("--1. Gradient check --")
    err = gradient_check()
    print(f"Gradient check error={err:.2e} -> {'OK' if err < 1e-6 else 'FAIL'}\n")



    #--3.2 Data preparation & standardization--
    df = pd.read_csv("train1.csv").sort_values(["pump_id", "elapsed_s"]).reset_index(drop=True)
    X_all, y_all = make_features(df), df[TARGET].values
    split = int(len(df) * 0.8) #chronological 80/20 split
    X_tr, X_te = X_all.iloc[:split].values, X_all.iloc[split:].values
    y_tr, y_te = y_all[:split], y_all[split:]




    #--standardization--
    sx, sy = StandardScaler().fit(X_tr), StandardScaler().fit(y_tr.reshape(-1, 1))
    Xs_tr, Xs_te = sx.transform(X_tr), sx.transform(X_te)
    ys_tr = sy.transform(y_tr.reshape(-1, 1)).ravel()
    ys_te = sy.transform(y_te.reshape(-1, 1)).ravel()
    inv = lambda p: sy.inverse_transform(np.array(p).reshape(-1, 1)).ravel() #inverse standardization function




    #--3.3 MLP model from scratch--
    print("--2. MLP model from scratch --")
    mine = CustomMLPRegressor(HIDDEN, ACT, LR, EPOCHS, seed=0)
    mine.init_weights(Xs_tr.shape[1])
    W0 = [w.copy() for w in mine.W]
    b0 = [b.copy() for b in mine.b]
    mine.fit(Xs_tr, ys_tr, Xs_te, ys_te, verbose=True)





    #--3.4 Sklearn MLP model--
    print("\n--3. Sklearn MLP model --")
    sk = MLPRegressor(hidden_layer_sizes=HIDDEN, activation=ACT, solver="sgd", learning_rate="constant", learning_rate_init=LR,
                       momentum=0.0, batch_size=len(Xs_tr), alpha = 0.0, shuffle = False,random_state=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk.partial_fit(Xs_tr[:2], ys_tr[:2])
    sk.coefs_= [w.copy() for w in W0]
    sk.intercepts_= [b.copy() for b in b0]
    sk.loss_curve_ = []
    for _ in range(EPOCHS):
        sk.partial_fit(Xs_tr, ys_tr)





    #--3.5 Comparison: MLP from scratch VS sklearn--
    c_mine, c_sk = np.array(mine.loss_curve_), np.array(sk.loss_curve_)
    print(f"Max difference between loss curves: {np.max(np.abs(c_mine-c_sk)):.2e}")
    print(F"Final loss from scratch: {c_mine[-1]:.6f}  Final loss sklearn: {c_sk[-1]:.6f}")

    p_mine, p_sk = mine.predict(Xs_te), sk.predict(Xs_te)
    print(f"Max difference between predictions: {np.max(np.abs(inv(p_mine) - inv(p_sk))):.2e} m3/h")
    wdiff = max(np.max(np.abs(a-b)) for a, b in zip(mine.W, sk.coefs_))
    print(f"Max difference between weights: {wdiff:.2e} \n")

    print("--4. Results on test set 'train1.csv'--")
    metrics("MLP from scratch", y_te, inv(p_mine))
    metrics("MLP sklearn", y_te, inv(p_sk))
    ref = MLPRegressor(hidden_layer_sizes=HIDDEN, activation=ACT, solver="adam",max_iter=2000, random_state=0).fit(Xs_tr, ys_tr)
    metrics("MLP sklearn (adam, reference)", y_te, inv(ref.predict(Xs_te)))
    metrics("Baseline (train mean)", y_te, np.full_like(y_te, y_tr.mean()))


    

    # -- 3.6 Plots --
    y_pred_mine = inv(p_mine)
    y_pred_sk = inv(p_sk)
    y_pred_adam = inv(ref.predict(Xs_te))
    residuals = y_te - y_pred_mine

    # FIGURE 1: Mathematical validation (From Scratch vs. Scikit-Learn)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(c_mine, label="from scratch", lw=2)
    ax[0].plot(c_sk, "--", label="scikit-learn", lw=2)
    ax[0].set_yscale("log"); ax[0].set_title("Loss curve (train)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss = MSE/2 (standardized data)"); ax[0].legend()

    ax[1].plot(np.abs(c_mine - c_sk) + 1e-20, color="crimson")
    ax[1].set_yscale("log"); ax[1].set_title("|loss scratch − loss sklearn|")
    ax[1].set_xlabel("epoch")

    ax[2].scatter(y_te, y_pred_mine, s=14, alpha=0.7, label="from scratch")
    ax[2].scatter(y_te, y_pred_sk, s=14, marker="x", alpha=0.7, label="scikit-learn")
    lim = [y_te.min(), y_te.max()]
    ax[2].plot(lim, lim, "k--", lw=1)
    ax[2].set_title("Predictions vs actual (test)"); ax[2].set_xlabel("actual [m3/h]")
    ax[2].set_ylabel("predicted [m3/h]"); ax[2].legend()
    plt.tight_layout()
    plt.savefig("m2_loss_curves.png", dpi=130)
    plt.close(fig)
    print("\nPlot saved to m2_loss_curves.png")

    # FIGURE 2: Complete performance and residuals diagnostic (2x2)
    fig2, ax2 = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Generalization: Train Loss vs Test (Val) Loss
    ax2[0, 0].plot(mine.loss_curve_, label="Train loss", lw=2)
    ax2[0, 0].plot(mine.val_loss_curve_, label="Test (val) loss", lw=2, color="darkorange")
    ax2[0, 0].set_yscale("log")
    ax2[0, 0].set_title("Generalization: Train vs Test Loss")
    ax2[0, 0].set_xlabel("epoch"); ax2[0, 0].set_ylabel("MSE/2 (standardized)")
    ax2[0, 0].legend(); ax2[0, 0].grid(True, alpha=0.3)

    # 2. Temporal evolution (first 300 test samples)
    n_show = min(300, len(y_te))
    ax2[0, 1].plot(y_te[:n_show], label="Actual [m3/h]", lw=1.8, color="black")
    ax2[0, 1].plot(y_pred_mine[:n_show], "--", label="MLP scratch", lw=1.5, color="dodgerblue")
    ax2[0, 1].plot(y_pred_adam[:n_show], ":", label="MLP Adam (ref)", lw=1.5, color="mediumseagreen")
    ax2[0, 1].set_title(f"Temporal tracking on test (first {n_show} points)")
    ax2[0, 1].set_xlabel("chronological sample index"); ax2[0, 1].set_ylabel("flow [m3/h]")
    ax2[0, 1].legend(); ax2[0, 1].grid(True, alpha=0.3)

    # 3. Residuals vs Predicted values
    ax2[1, 0].scatter(y_pred_mine, residuals, s=14, alpha=0.5, color="slateblue")
    ax2[1, 0].axhline(0, color="crimson", linestyle="--", lw=1.5)
    ax2[1, 0].set_title("Residuals analysis (Actual − Predicted)")
    ax2[1, 0].set_xlabel("predicted [m3/h]"); ax2[1, 0].set_ylabel("residual [m3/h]")
    ax2[1, 0].grid(True, alpha=0.3)

    # 4. Error distribution + key statistics
    ax2[1, 1].hist(residuals, bins=35, color="teal", edgecolor="white", alpha=0.85)
    ax2[1, 1].axvline(0, color="crimson", linestyle="--", lw=1.5, label="Zero error")
    ax2[1, 1].axvline(residuals.mean(), color="gold", linestyle="-", lw=1.5,
                      label=f"Mean = {residuals.mean():.2f}")
    ax2[1, 1].set_title(f"Error distribution (Std = {residuals.std():.2f} m3/h)")
    ax2[1, 1].set_xlabel("error [m3/h]"); ax2[1, 1].set_ylabel("frequency")
    ax2[1, 1].legend(); ax2[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("m2_diagnostics.png", dpi=130)
    plt.close(fig2)
    print("Diagnostic plot saved to m2_diagnostics.png")

    #--3.7 Test on test1.csv--
    if os.path.exists("test1.csv"):
        df_t = pd.read_csv("test1.csv")
        Xt = sx.transform(make_features(df_t)[X_all.columns].values)
        pred = inv(mine.predict(Xt))
        if TARGET in df_t.columns:
            print("\n--Results on test set 'test1.csv'--")
            metrics("MLP from scratch", df_t[TARGET].values, pred)
        df_t["flow_m3_h_pred"] = pred
        df_t.to_csv("test1_pred_MLP.csv", index=False)
        print("Predictions saved to test1_pred_MLP.csv")