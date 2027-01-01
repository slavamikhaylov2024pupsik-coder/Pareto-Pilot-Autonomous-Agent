import time, numpy as np, pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
def run_v7(train_csv='train.csv', test_csv='test.csv', out_csv='submission.csv', n_splits=5):
	t0 = time.time(); tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
	id_col = te.columns.tolist().pop(0); target = [c for c in tr.columns if c not in te.columns].pop(0)
	y = tr[target].values; is_clf = tr[target].nunique() <= 20 and tr[target].dtype.kind in 'biuO'
	X = pd.get_dummies(tr.drop(columns=[id_col, target]), dummy_na=True).fillna(0)
	Xt = pd.get_dummies(te.drop(columns=[id_col]), dummy_na=True).reindex(columns=X.columns, fill_value=0)
	qt = QuantileTransformer(n_quantiles=min(500, len(X)), output_distribution='normal', random_state=42)
	X_s = qt.fit_transform(X); Xt_s = qt.transform(Xt)
	sel_m = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1) if is_clf else ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
	sel = SelectFromModel(sel_m.fit(X_s, y), prefit=True, threshold='0.5*mean')
	X_sel = sel.transform(X_s); Xt_sel = sel.transform(Xt_s)
	if X_sel.shape == 0: X_sel, Xt_sel = X_s, Xt_s
	cv = StratifiedKFold(n_splits, shuffle=True, random_state=42) if is_clf else KFold(n_splits, shuffle=True, random_state=42)
	preds = np.zeros(len(te))
	for tr_i, va_i in cv.split(X_sel, y):
		m1 = CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=42), cv=3) if is_clf else HistGradientBoostingRegressor(random_state=42)
		m2 = LogisticRegression(max_iter=1000) if is_clf else RidgeCV()
		m1.fit(X_sel[tr_i], y[tr_i]); m2.fit(X_sel[tr_i], y[tr_i])
		p1 = m1.predict_proba(Xt_sel)[:, 1] if is_clf and len(np.unique(y))==2 else m1.predict(Xt_sel)
		p2 = m2.predict_proba(Xt_sel)[:, 1] if is_clf and len(np.unique(y))==2 else m2.predict(Xt_sel)
		preds += (0.7 * p1 + 0.3 * p2) / n_splits
	if is_clf and len(np.unique(y))==2 and tr[target].dtype.kind in 'biu': preds = (preds >= 0.5).astype(int)
	pd.DataFrame({id_col: te[id_col], target: preds}).to_csv(out_csv, index=False)
	print('V7_TABULAR_DONE:', out_csv, round(time.time()-t0, 2))
