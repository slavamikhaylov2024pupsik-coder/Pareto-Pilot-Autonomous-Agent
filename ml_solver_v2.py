import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, r2_score

def make_features(X: pd.DataFrame, X_test: pd.DataFrame):
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            freq = X[col].astype(str).fillna("MISSING").value_counts(normalize=True)
            X[col + "_freq"] = X[col].astype(str).map(freq).fillna(0).astype(np.float32)
            X_test[col + "_freq"] = X_test[col].astype(str).map(freq).fillna(0).astype(np.float32)
            cats = pd.Index(X[col].astype(str).unique())
            X[col] = pd.Categorical(X[col].astype(str), categories=cats).codes
            X_test[col] = pd.Categorical(X_test[col].astype(str), categories=cats).codes
    top_num = num_cols[:5]
    for i in range(len(top_num)):
        for j in range(i + 1, len(top_num)):
            c1, c2 = top_num[i], top_num[j]
            X[f"{c1}_mul_{c2}"] = (X[c1] * X[c2]).astype(np.float32)
            X_test[f"{c1}_mul_{c2}"] = (X_test[c1] * X_test[c2]).astype(np.float32)
            X[f"{c1}_div_{c2}"] = (X[c1] / (X[c2].abs() + 1e-5)).astype(np.float32)
            X_test[f"{c1}_div_{c2}"] = (X_test[c1] / (X_test[c2].abs() + 1e-5)).astype(np.float32)
    return X.fillna(-999), X_test.fillna(-999)

def solve_multi(train_path, test_path, target_cols, id_col="id", out_path="submission.csv", n_splits=3):
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    if isinstance(target_cols, str): target_cols = [target_cols]
    features = [c for c in train.columns if c not in target_cols and c != id_col and c in test.columns]
    X, X_test = make_features(train[features].copy(), test[features].copy())
    X_arr, X_test_arr = X.to_numpy(dtype=np.float32), X_test.to_numpy(dtype=np.float32)
    sub = pd.DataFrame({id_col: test[id_col]} if id_col in test.columns else {})
    r2_scores = []
    for tcol in target_cols:
        y = train[tcol].to_numpy(dtype=np.float32)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        models = {
            "HistGBM": HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=42),
            "ExtraTrees": ExtraTreesRegressor(n_estimators=120, random_state=42, n_jobs=-1),
            "RandomForest": RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
        }
        oof = {k: np.zeros(len(y)) for k in models}
        preds = {k: np.zeros(len(X_test_arr)) for k in models}
        for tr_idx, va_idx in kf.split(X_arr):
            for k, m in models.items():
                m.fit(X_arr[tr_idx], y[tr_idx])
                oof[k][va_idx] = m.predict(X_arr[va_idx])
                preds[k] += m.predict(X_test_arr) / n_splits
        blend_oof = 0.5 * oof["HistGBM"] + 0.25 * oof["ExtraTrees"] + 0.25 * oof["RandomForest"]
        sc = r2_score(y, blend_oof) * 100
        r2_scores.append(sc)
        sub[tcol] = 0.5 * preds["HistGBM"] + 0.25 * preds["ExtraTrees"] + 0.25 * preds["RandomForest"]
        print(f"Target {tcol} -> R2*k100 = {sc:.2f}")
    sub.to_csv(out_path, index=False)
    print(f"MEAN_R2_X100 = {np.mean(r2_scores):.2f} | SEVED: {(out_path)}")

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 3000
    df = pd.DataFrame({"id": np.arange(n), "view": rng.exponential(100, n), "text": rng.choice(["a", "b", "c"], n), "photo": rng.integers(0, 10, n)})
    targets = ["like", "comment", "hide", "expand", "open_photo", "open", "share_to_message"]
    for i, t in enumerate(targets):
        df[t] = (0.01 * df["view"] + 0.05 * df["photo"] * (i + 1) + rng.normal(0, 0.5, n)).astype(np.float32)
    # "id", "view", "text", "photo"]]
    df.to_csv("train_sim.csv", index=False)
    df[["id", "view", "text", "photo"]].to_csv("test_sim.csv", index=False)
    solve_multi("train_sim.csv", "test_sim.csv", targets)


