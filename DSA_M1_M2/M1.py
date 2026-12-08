import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error





class Node: 
    __slots__=("feature_idx", "threshold", "left", "right", "value")
    #feature_idx: index of the feature to split on
    #threshold: threshold value for the split   


    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class CustomDecisionTreeRegressor:

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, min_impurty_decrease=0.0):
        self.max_depth = max_depth if max_depth is not None else float('inf')
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurty_decrease = min_impurty_decrease
        self.root = None
        self.n_features = None



    def fit(self, X, y):
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        self.n_features = X.shape[1]
        self.root = self._build_tree(X, y, depth=0)
        return self



    def _build_tree(self, X, y, depth):
        n = len(y)

        # stopping criteria
        if(depth >= self.max_depth 
           or n < self.min_samples_split
           or n < 2* self.min_samples_leaf
           or np.ptp(y) == 0):  # ptp: peak to peak (max - min)
            return Node(value=np.mean(y))

        feat, thr, gain = self._best_split(X, y)
        if feat is None or gain < self.min_impurty_decrease:
            return Node(value=y.mean())

        mask = X[:, feat] <= thr
        return Node(
            feature_idx=feat,
            threshold=thr,
            left=self._build_tree(X[mask], y[mask], depth + 1),
            right=self._build_tree(X[~mask], y[~mask], depth + 1)
        )



    

    def _best_split(self, X, y):
        n = len(y)
        total_sum = y.sum()
        parent_score = total_sum **2 / n  
        best_score, best_feat, best_thr = parent_score, None, None
        msl = self.min_samples_leaf

        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="mergesort")
            xs, ys = X[order, j], y[order]

            n_left= np.arange(1, n)
            left_sum = np.cumsum(ys[:-1])
            n_right = n - n_left
            right_sum = total_sum - left_sum

            score = (left_sum ** 2 / n_left) + (right_sum ** 2 / n_right) 

            valid = (xs[1:] > xs[:-1]) & (n_left >= msl) & (n_right >= msl)
            if not valid.any():
                continue
            score = np.where(valid, score, -np.inf)

            i  = int(np.argmax(score))
            if(score[i] > best_score + 1e-12):  # add a small tolerance to avoid floating point issues
                best_score = score[i]
                best_feat = j
                best_thr = (xs[i] + xs[i + 1]) / 2.0

        if best_feat is None:
            return None, None, 0.0

        gain =(best_score - parent_score) / n
        return best_feat, best_thr, gain






    def _predict_bach (self, X, idx, node, out):

       if(node.value is not None):
            out[idx] = node.value
            return
       go_left = X[idx, node.feature_idx] <= node.threshold
       self._predict_bach(X, idx[go_left], node.left, out)
       self._predict_bach(X, idx[~go_left], node.right, out)



    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X))
        self._predict_bach(X, np.arange(len(X)), self.root, out)
        return out


    def depth(self, X):
        node = node or self.root
        if node.value is not None:
            return 0
        return 1 + max(self.depth(node.left), self.depth(node.right))


    
    #===========================================================================================

EPS = 1e-12  # Tolerance for floating point comparisons
TARGET = "flow_m3_h"

def make_features(df):
    out = pd.DataFrame(index=df.index)
    out["speed_rpm"] = df["speed_rpm"]
    out["power_w"] = df["power_w"]
    out["inlet_pressure_bar"] = df["inlet_pressure_bar"]
    out["outlet_pressure_bar"] = df["outlet_pressure_bar"]
    out["delta_p_bar"]= df["outlet_pressure_bar"] - df["inlet_pressure_bar"]

    out["power_per_rpm"] = df["power_w"] / (df["speed_rpm"] + EPS)
    out["power_over_delta_p"] = df["power_w"] / (out["delta_p_bar"].abs() + EPS)
    out["speed_x_delta_p"] = df["speed_rpm"] * out["delta_p_bar"]
    return out

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name: <28} RMSE:{rmse:7.3f} MAE:{mean_absolute_error(y_true, y_pred):7.3f} R2:{r2_score(y_true, y_pred):6.3f}")
    return rmse

if __name__ == "__main__":
    df = pd.read_csv("train1.csv")

    df = df.sort_values(["pump_id", "elapsed_s"]).reset_index(drop=True)

    X = make_features(df)
    y = df[TARGET].values
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features\n")

    #--split  80/20--
    split = int(len(df) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y[:split], y[split:]

    #-- custom VS sklearn--
    print("--Correctness check: custom VS sklearn (max_depth=6), min_samples_leaf=5--")
    t0 = time.time()
    mine = CustomDecisionTreeRegressor(max_depth=6, min_samples_leaf=5).fit(X_tr, y_tr) #mine = our tree 
    t_mine = time.time() - t0
    sk = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42).fit(X_tr, y_tr) #sk = sklearn tree  randomstate-42 for reproducibility

    p_mine, p_sk = mine.predict(X_te), sk.predict(X_te)
    evaluate("Custom (test)", y_te, p_mine)
    evaluate("Sklearn (test)", y_te, p_sk)
    print(f"Max |prediction difference|: {np.max(np.abs(p_mine - p_sk)):.2e} (custom fit time: {t_mine:.3f}s)\n")




    #--hyperparameters--
    print("--Hyperparameter tuning (TimeSeriesSplit, 5 folds)--")
    tscv = TimeSeriesSplit(n_splits=5)
    results = []
    for depth in [3, 4, 5, 6, 8, 10]:
        for leaf in [1, 3, 5, 10 ,20]:
            errs=[]
            for tr, va in tscv.split(X_tr):
                m = CustomDecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf)
                m.fit(X_tr.iloc[tr], y_tr[tr])
                errs.append(np.sqrt(mean_squared_error(y_tr[va], m.predict(X_tr.iloc[va]))))
            results.append((np.mean(errs), depth, leaf))
    results.sort()

    for rmse, d, l in results[:5]:
        print(f"max_depth={d:<3} min_samples_leaf={l:<3} CV-RMSE={rmse:.3f}")

    _, best_d, best_l = results[0]
    print(f"\nBest model: max_depth={best_d}, min_samples_leaf={best_l}\n")


    #--final model--
    print("--Final result for test set 'train1.csv'--")
    final = CustomDecisionTreeRegressor(max_depth=best_d, min_samples_leaf=best_l).fit(X_tr, y_tr)
    final_sk= DecisionTreeRegressor(max_depth=best_d, min_samples_leaf=best_l, random_state=42).fit(X_tr, y_tr)

    evaluate("Custom final", y_te, final.predict(X_te))
    evaluate("Sklearn final", y_te, final_sk.predict(X_te))
    evaluate("Baseline (train mean)", y_te, np.full_like(y_te, y_tr.mean()))




    # --TEST on test1.csv--
    final_full = CustomDecisionTreeRegressor(max_depth=best_d, min_samples_leaf=best_l).fit(X, y)

    df_test = pd.read_csv("test1.csv")
    X_test = make_features(df_test)[X.columns]

    pred =  final_full.predict(X_test)

    if TARGET in df_test.columns:
        print("\n--Final result for test set 'test1.csv'--")
        y_test = df_test[TARGET].values
        evaluate("Custom final (test1.csv)", y_test, pred)
        evaluate("Baseline (train mean)", y_test, np.full_like(y_test, y.mean()))