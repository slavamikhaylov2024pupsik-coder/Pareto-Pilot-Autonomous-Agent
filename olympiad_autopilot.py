import time, numpy as np, pandas as pd
from ml_solver_v2 import build_features
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score, roc_auc_score, f1_score
def extract_nlp(tr_df, te_df, text_cols):
 tr_out, te_out = pd.DataFrame(index=tr_df.index), pd.DataFrame(index=te_df.index)
 for c in text_cols:
  s_tr, s_te = tr_df[c].fillna('').astype(str), te_df[c].fillna('').astype(str)
  vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
  m_tr = vec.fit_transform(s_tr); m_te = vec.transform(s_te)
  k = min(12, list(m_tr.shape).pop() - 1)
  if k >= 2:
   svd = TruncatedSVD(n_components=k, random_state=42)
   z_tr, z_te = svd.fit_transform(m_tr), svd.transform(m_te)
   for j in range(k):
    tr_out[c + 'svd' + str(j)] = z_tr[:, j]
    te_out[c + 'svd' + str(j)] = z_te[:, j]
 return tr_out, te_out
def oof_te(tr_s, te_s, y):
 tr_s, te_s = tr_s.fillna('MISSING').astype(str), te_s.fillna('MISSING').astype(str)
 pr = float(np.mean(y)); oof = np.full(len(tr_s), pr, dtype=np.float32)
 for tri, vai in KFold(5, shuffle=True, random_state=42).split(tr_s):
  st = pd.DataFrame({'c': tr_s.iloc[tri], 'y': y[tri]}).groupby('c')['y'].agg(['count', 'mean'])
  sm = np.divide(np.multiply(st['count'], st['mean']) + np.multiply(10.0, pr), st['count'] + 10.0)
  oof[vai] = tr_s.iloc[vai].map(sm).fillna(pr).to_numpy()
 fst = pd.DataFrame({'c': tr_s, 'y': y}).groupby('c')['y'].agg(['count', 'mean'])
 fsm = np.divide(np.multiply(fst['count'], fst['mean']) + np.multiply(10.0, pr), fst['count'] + 10.0)
 return oof, te_s.map(fsm).fillna(pr).to_numpy(dtype=np.float32)
def run_autopilot(train_csv='train.csv', test_csv='test.csv', sub_csv='sample_submission.csv', out_csv='submission.csv'):
 t0 = time.time(); tr, te, sub = pd.read_csv(train_csv), pd.read_csv(test_csv), pd.read_csv(sub_csv)
 id_col = sub.columns.tolist().pop(0); targets = tuple(sub.columns.tolist()[1:]); feats = tuple(c for c in te.columns if c != id_col)
 raw_obj = tuple(c for c in feats if not pd.api.types.is_numeric_dtype(tr[c]))
 txt_cols = tuple(c for c in raw_obj if tr[c].nunique() > 30 and tr[c].fillna('').astype(str).str.len().mean() > 15)
 cat_cols = tuple(c for c in raw_obj if c not in txt_cols)
 tab_feats = tuple(c for c in feats if c not in txt_cols)
 X_tr, X_te = build_features(tr[list(tab_feats)], te[list(tab_feats)])
 if txt_cols:
  n_tr, n_te = extract_nlp(tr, te, txt_cols)
  X_tr, X_te = pd.concat((X_tr, n_tr), axis=1), pd.concat((X_te, n_te), axis=1)
 rep = list()
 for t in targets:
  y = tr[t].to_numpy(); X1, X2 = X_tr.copy(), X_te.copy()
  if np.issubdtype(y.dtype, np.number):
   for cc in cat_cols: X1[cc + 'te'], X2[cc + 'te'] = oof_te(tr[cc], te[cc], y)
  Xa, Xta = X1.to_numpy(dtype=np.float32), X2.to_numpy(dtype=np.float32)
  uniq = np.unique(y); is_int = np.all(np.equal(y, y.astype(int)))
  if is_int and len(uniq) == 2:
   o1, o2, o3 = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)); p1, p2, p3 = np.zeros(len(Xta), dtype=np.float64), np.zeros(len(Xta), dtype=np.float64), np.zeros(len(Xta), dtype=np.float64)
   for tri, vai in StratifiedKFold(5, shuffle=True, random_state=42).split(Xa, y):
    m1 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42).fit(Xa[tri], y[tri])
    m2 = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(Xa[tri], y[tri])
    m3 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(Xa[tri], y[tri])
    o1[vai], o2[vai], o3[vai] = m1.predict_proba(Xa[vai])[:, 1], m2.predict_proba(Xa[vai])[:, 1], m3.predict_proba(Xa[vai])[:, 1]
    p1 += np.divide(m1.predict_proba(Xta)[:, 1], 5); p2 += np.divide(m2.predict_proba(Xta)[:, 1], 5); p3 += np.divide(m3.predict_proba(Xta)[:, 1], 5)
   meta_X, meta_T = np.column_stack((o1, o2, o3)), np.column_stack((p1, p2, p3))
   meta = LogisticRegression().fit(meta_X, y)
   oof_m = meta.predict_proba(meta_X)[:, 1]; sc = round(roc_auc_score(y, oof_m), 4)
   line = f'[{t}] Stack ROC-AUC: {sc} | meta_coef={np.round(getattr(meta,'coef_').ravel(), 2).tolist()}'
   print(line); rep.append(line); sub[t] = meta.predict_proba(meta_T)[:, 1]
  elif is_int and 2 < len(uniq) <= 20:
   nc = len(uniq); op, pp = np.zeros((len(y), nc)), np.zeros((len(Xta), nc))
   for tri, vai in StratifiedKFold(5, shuffle=True, random_state=42).split(Xa, y):
    m1 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42).fit(Xa[tri], y[tri])
    m2 = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(Xa[tri], y[tri])
    m3 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(Xa[tri], y[tri])
    op[vai] = np.multiply(0.55, m1.predict_proba(Xa[vai])) + np.multiply(0.25, m2.predict_proba(Xa[vai])) + np.multiply(0.20, m3.predict_proba(Xa[vai]))
    pp += np.divide(np.multiply(0.55, m1.predict_proba(Xta)) + np.multiply(0.25, m2.predict_proba(Xta)) + np.multiply(0.20, m3.predict_proba(Xta)), 5)
   sc = round(f1_score(y, uniq[np.argmax(op, axis=1)], average='macro'), 4)
   line = f'[{t}] Multiclass Macro-F1: {sc}'
   print(line); rep.append(line); sub[t] = uniq[np.argmax(pp, axis=1)]
  else:
   o1, o2, o3 = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)); p1, p2, p3 = np.zeros(len(Xta), dtype=np.float64), np.zeros(len(Xta), dtype=np.float64), np.zeros(len(Xta), dtype=np.float64)
   for tri, vai in KFold(5, shuffle=True, random_state=42).split(Xa):
    m1 = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, random_state=42).fit(Xa[tri], y[tri])
    m2 = ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(Xa[tri], y[tri])
    m3 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(Xa[tri], y[tri])
    o1[vai], o2[vai], o3[vai] = m1.predict(Xa[vai]), m2.predict(Xa[vai]), m3.predict(Xa[vai])
    p1 += np.divide(m1.predict(Xta), 5); p2 += np.divide(m2.predict(Xta), 5); p3 += np.divide(m3.predict(Xta), 5)
   meta_X, meta_T = np.column_stack((o1, o2, o3)), np.column_stack((p1, p2, p3))
   meta = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)).fit(meta_X, y)
   oof_m = meta.predict(meta_X); sc = round(float(np.multiply(r2_score(y, oof_m), 100)), 2)
   line = f'[{t}] Stack R2 x 100: {sc} | meta_coef={np.round(getattr(meta,'coef_'), 2).tolist()}'
   print(line); rep.append(line); sub[t] = meta.predict(meta_T)
 sub.to_csv(out_csv, index=False)
 open('SUBMISSION_REPORT.txt', 'w', encoding='utf-8').write(chr(10).join(rep)+chr(10))
 print(out_csv, round(time.time()-t0, 1))
