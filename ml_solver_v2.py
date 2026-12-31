import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

def build_features(train_df, test_df):
    df = pd.concat((train_df, test_df), ignore_index=True)
    cat_cols = tuple(c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]))
    num_cols = tuple(c for c in df.columns if c not in cat_cols)
    for c in cat_cols:
        s = df[c].fillna('MISSING').astype(str)
        df[c + '_freq'] = s.map(s.value_counts())
        df[c] = pd.Categorical(s).codes
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            a, b = num_cols[i], num_cols[j]
            df[a + '_mul_' + b] = np.multiply(df[a], df[b])
            df[a + '_div_' + b] = np.divide(df[a], df[b].fillna(0) + 1e-5)
    return df.iloc[:len(train_df)].copy(), df.iloc[len(train_df):].copy()

def solve_multi_target(train_df, test_df, target_cols, n_splits=5):
    X_tr, X_te = build_features(train_df.drop(columns=list(target_cols)), test_df)
    Xa, Xta = X_tr.to_numpy(dtype=np.float32), X_te.to_numpy(dtype=np.float32)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores, preds = dict(), pd.DataFrame(index=test_df.index)
    for t in target_cols:
        y = train_df[t].to_numpy(dtype=np.float32)
        oh, oe, orf = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        ph, pe, prf = np.zeros(len(Xta)), np.zeros(len(Xta)), np.zeros(len(Xta))
        for tr, va in kf.split(Xa):
            m1 = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=42).fit(Xa[tr], y[tr])
            m2 = ExtraTreesRegressor(n_estimators=80, random_state=42, n_jobs=-1).fit(Xa[tr], y[tr])
            m3 = RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1).fit(Xa[tr], y[tr])
            oh[va], oe[va], orf[va] = m1.predict(Xa[va]), m2.predict(Xa[va]), m3.predict(Xa[va])
            ph += np.divide(m1.predict(Xta), n_splits)
            pe += np.divide(m2.predict(Xta), n_splits)
            prf += np.divide(m3.predict(Xta), n_splits)
        bl = np.multiply(0.55, oh) + np.multiply(0.25, oe) + np.multiply(0.20, orf)
        scores[t] = round(float(np.multiply(r2_score(y, bl), 100)), 2)
        preds[t] = np.multiply(0.55, ph) + np.multiply(0.25, pe) + np.multiply(0.20, prf)
    return preds, scores
