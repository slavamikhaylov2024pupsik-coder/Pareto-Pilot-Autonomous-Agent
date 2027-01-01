import os, time, numpy as np, pandas as pd, torch, torchvision as tv
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def extract_feats(paths):
	feats = list()
	tf = tv.transforms.Resize((32, 32), antialias=True)
	for p in paths:
		im = tf(tv.io.read_image(p).float() / 255.0)
		g = im.mean(dim=0)
		gx = torch.abs(g[:, 1:] - g[:, :-1]).mean(dim=0).numpy()
		gy = torch.abs(g[1:, :] - g[:-1, :]).mean(dim=1).numpy()
		feats.append(np.concatenate((g.flatten().numpy(), gx, gy)))
	return np.array(feats, dtype=np.float32)
def run_v3_cv(train_csv='train.csv', test_csv='test.csv', img_dir='images', out_csv='submission.csv'):
	t0 = time.time(); tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
	id_col = te.columns.tolist().pop(0); target = [c for c in tr.columns if c not in te.columns].pop(0)
	X = extract_feats([os.path.join(img_dir, str(x)) for x in tr[id_col]])
	Xt = extract_feats([os.path.join(img_dir, str(x)) for x in te[id_col]])
	sc = StandardScaler(); Xs = sc.fit_transform(X); Xts = sc.transform(Xt)
	m1 = ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(Xs, tr[target])
	m2 = LogisticRegression(max_iter=1000, alpha=0.5).fit(Xs, tr[target])
	p = 0.5 * m1.predict_proba(Xts) + 0.5 * m2.predict_proba(Xts)
	preds = m1.classes_[p.argmax(axis=1)]
	pd.DataFrame({id_col: te[id_col], target: preds}).to_csv(out_csv, index=False)
	print('V3_CV_DONE:', out_csv, round(time.time()-t0, 2))
