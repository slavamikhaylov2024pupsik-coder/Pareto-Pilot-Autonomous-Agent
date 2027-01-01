from sklearn.neural_network import MLPClassifier
import time, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, root_mean_squared_error
def build_features(tr, te, id_col, target):
	df = pd.concat([tr.drop(columns=[id_col, target]), te.drop(columns=[id_col])], ignore_index=True)
	num_cols = df.select_dtypes(include=[np.number]).columns.tolist(); df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
	cat_cols = [c for c in df.columns if c not in num_cols]
	txt_cols = [c for c in cat_cols if df[c].astype(str).str.len().mean() > 25]
	cat_cols = [c for c in cat_cols if c not in txt_cols]
	feats = [pd.get_dummies(df[num_cols + cat_cols], dummy_na=True).fillna(0)]
	for cc in cat_cols:
		freq = df[cc].fillna('MISSING').value_counts(normalize=True)
		feats.append(pd.DataFrame({f'{cc}_freq': df[cc].fillna('MISSING').map(freq).values}))
	if len(num_cols) >= 2:
		top_n = num_cols[:5]
		inter = pd.DataFrame(index=df.index)
		for i in range(len(top_n)):
			for j in range(i+1, len(top_n)):
				a, b = df[top_n[i]].fillna(0), df[top_n[j]].fillna(0)
				inter[f'{top_n[i]}x{top_n[j]}'] = a * b
				inter[f'{top_n[i]}d{top_n[j]}'] = a / (np.abs(b) + 1e-5)
		feats.append(inter)
	for tc in txt_cols:
		vec = TfidfVectorizer(max_features=500, ngram_range=(1,2))
		mat = vec.fit_transform(df[tc].fillna('').astype(str))
		k = min(16, mat.shape[1]-1)
		if k >= 2:
			svd = TruncatedSVD(n_components=k, random_state=42).fit_transform(mat)
			feats.append(pd.DataFrame(svd, columns=[f'{tc}svd{i}' for i in range(k)]))
	X_all = pd.concat(feats, axis=1).fillna(0).values
	return X_all[:len(tr)], X_all[len(tr):]
def run_cand(train_csv='train.csv', test_csv='test.csv', out_csv='submission.csv', n_splits=5):
	t0 = time.time(); tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
	id_col = te.columns.tolist().pop(0); target = [c for c in tr.columns if c not in te.columns].pop(0)
	y_raw = tr[target].values; is_clf = tr[target].nunique() <= 20 and tr[target].dtype.kind in 'biuO'
	classes = np.unique(y_raw) if is_clf else None
	y = np.searchsorted(classes, y_raw) if is_clf else y_raw.astype(float)
	is_bin = is_clf and len(classes) == 2
	is_multi = is_clf and len(classes) > 2
	X, Xt = build_features(tr, te, id_col, target)
	qt = QuantileTransformer(n_quantiles=min(500, len(X)), output_distribution='normal', random_state=42)
	X_s = qt.fit_transform(X); Xt_s = qt.transform(Xt)
	sel_m = ExtraTreesClassifier(n_estimators=120, random_state=42, n_jobs=-1) if is_clf else ExtraTreesRegressor(n_estimators=120, random_state=42, n_jobs=-1)
	sel = SelectFromModel(sel_m.fit(X_s, y), prefit=True, threshold='0.4*mean')
	X_sel = sel.transform(X_s); Xt_sel = sel.transform(Xt_s)
	if X_sel.shape[1] == 0: X_sel, Xt_sel = X_s, Xt_s
	cv = StratifiedKFold(n_splits, shuffle=True, random_state=42) if is_clf else KFold(n_splits, shuffle=True, random_state=42)
	if is_multi:
		nc = len(classes)
		oof = np.zeros((len(tr), nc, 3)); sub = np.zeros((len(te), nc, 3))
		for tr_i, va_i in cv.split(X_sel, y):
			models = (CalibratedClassifierCV(HistGradientBoostingClassifier(min_samples_leaf=8 if len(X) < 800 else 20, random_state=42), cv=3), ExtraTreesClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1), MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500, early_stopping=(len(X) >= 1000), random_state=42))
			for mi, m in enumerate(models):
				m.fit(X_sel[tr_i], y[tr_i])
				oof[va_i, :, mi] = m.predict_proba(X_sel[va_i])
				sub[:, :, mi] += m.predict_proba(Xt_sel) / n_splits
		def loss_m(w):
			w = np.array(w) / np.sum(w)
			p_m = np.tensordot(oof, w, axes=([2], [0]))
			p_m = np.clip(p_m, 1e-7, 1 - 1e-7)
			return -np.mean(np.log(p_m[np.arange(len(y)), y]))
		res = minimize(loss_m, [1/3, 1/3, 1/3], bounds=[(0, 1), (0, 1), (0, 1)])
		w = res.x / np.sum(res.x)
		p_sub = np.tensordot(sub, w, axes=([2], [0]))
		preds = classes[np.argmax(p_sub, axis=1)]
		cv_sc = float(np.mean(np.argmax(np.tensordot(oof, w, axes=([2], [0])), axis=1) == y))
	else:
		oof = np.zeros((len(tr), 3)); sub = np.zeros((len(te), 3))
		for tr_i, va_i in cv.split(X_sel, y):
			models = (CalibratedClassifierCV(HistGradientBoostingClassifier(min_samples_leaf=8 if len(X) < 800 else 20, random_state=42), cv=3), ExtraTreesClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1), MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500, early_stopping=(len(X) >= 1000), random_state=42)) if is_clf else (HistGradientBoostingRegressor(random_state=42), ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1), RidgeCV())
			for mi, m in enumerate(models):
				m.fit(X_sel[tr_i], y[tr_i])
				oof[va_i, mi] = m.predict_proba(X_sel[va_i])[:, 1] if is_bin else m.predict(X_sel[va_i])
				sub[:, mi] += (m.predict_proba(Xt_sel)[:, 1] if is_bin else m.predict(Xt_sel)) / n_splits
		def loss_w(w):
			w = np.array(w) / np.sum(w); p = oof @ w
			return -roc_auc_score(y, p) if is_bin else root_mean_squared_error(y, p)
		res = minimize(loss_w, [1/3, 1/3, 1/3], bounds=[(0, 1), (0, 1), (0, 1)])
		w = res.x / np.sum(res.x); preds = sub @ w; cv_sc = -res.fun if is_bin else res.fun
		if is_bin and tr[target].dtype.kind in 'biu': preds = np.round(preds, 6)
	pd.DataFrame({id_col: te[id_col], target: preds}).to_csv(out_csv, index=False)
	print(f'V_SWARM_E_MULTI_DONE: {out_csv} | CV={cv_sc:.4f} | W={[round(float(x),2) for x in w]} | {round(time.time()-t0,2)}s')

run_v = run_cand
