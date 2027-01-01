import os, time, numpy as np, pandas as pd, torch, torchvision as tv
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def extract_feats(paths):
	feats = list(); tf = tv.transforms.Resize((32, 32), antialias=True)
	for p in paths:
		im = tf(tv.io.read_image(p, mode=tv.io.ImageReadMode.RGB).float() / 255.0); g = im.mean(dim=0)
		gx = torch.abs(g[:, 1:] - g[:, :-1]).mean(dim=0).numpy()
		gy = torch.abs(g[1:, :] - g[:-1, :]).mean(dim=1).numpy()
		feats.append(np.concatenate((g.flatten().numpy(), gx, gy, im.mean(dim=(1,2)).numpy())))
	return np.array(feats, dtype=np.float32)
def run_v4_cv(train_csv='train.csv', test_csv='test.csv', img_dir='images', out_csv='submission.csv'):
	t0 = time.time(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
	tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
	id_col = te.columns.tolist().pop(0); target = [c for c in tr.columns if c not in te.columns].pop(0)
	X = extract_feats([os.path.join(img_dir, str(x)) for x in tr[id_col]])
	Xt = extract_feats([os.path.join(img_dir, str(x)) for x in te[id_col]])
	sc = StandardScaler(); Xs = sc.fit_transform(X); Xts = sc.transform(Xt)
	m1 = ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(Xs, tr[target])
	m2 = LogisticRegression(max_iter=1000, C=0.5).fit(Xs, tr[target])
	classes = m1.classes_; y_idx = np.searchsorted(classes, tr[target].values)
	net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, len(classes))).to(dev)
	opt = torch.optim.AdamW(net.parameters(), lr=2e-3); loss_fn = torch.nn.CrossEntropyLoss()
	xt_t = torch.tensor(Xs, device=dev); yt_t = torch.tensor(y_idx, dtype=torch.long, device=dev)
	for _ in range(40): opt.zero_grad(); loss_fn(net(xt_t), yt_t).backward(); opt.step()
	with torch.no_grad(): p3 = torch.softmax(net(torch.tensor(Xts, device=dev)), dim=1).cpu().numpy()
	p = 0.4 * m1.predict_proba(Xts) + 0.3 * m2.predict_proba(Xts) + 0.3 * p3
	pd.DataFrame({id_col: te[id_col], target: classes[p.argmax(axis=1)]}).to_csv(out_csv, index=False)
	print('V4_CV_HYBRID_GPU_DONE:', out_csv, round(time.time()-t0, 2))
