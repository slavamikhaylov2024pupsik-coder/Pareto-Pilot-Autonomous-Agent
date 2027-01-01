import os, time, numpy as np, pandas as pd, torch, torchvision as tv
class ImgDs(torch.utils.data.Dataset):
	def __init__(self, df, img_dir, id_col, tf, y=None):
		self.paths = [tv.io.read_image(os.path.join(img_dir, str(x))) for x in df[id_col]]
		self.tf = tf; self.y = y
	def __len__(self): return len(self.paths)
	def __getitem__(self, i):
		x = self.tf(self.paths[i].float() / 255.0)
		return (x, torch.tensor(self.y[i], dtype=torch.long)) if self.y is not None else x
def run_v2_cv(train_csv='train.csv', test_csv='test.csv', img_dir='images', out_csv='submission.csv', epochs=5):
	t0 = time.time(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
	tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
	id_col = te.columns.tolist().pop(0); target = [c for c in tr.columns if c not in te.columns].pop(0)
	uniq = np.unique(tr[target]); nc = len(uniq); y_idx = np.searchsorted(uniq, tr[target])
	norm = tv.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
	tf_tr = tv.transforms.Compose((tv.transforms.Resize((224, 224), antialias=True), tv.transforms.RandomHorizontalFlip(), norm))
	tf_te = tv.transforms.Compose((tv.transforms.Resize((224, 224), antialias=True), norm))
	loader = torch.utils.data.DataLoader(ImgDs(tr, img_dir, id_col, tf_tr, y_idx), batch_size=32, shuffle=True)
	m = tv.models.convnext_tiny(weights=None)
	m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, nc); m.to(dev)
	opt = torch.optim.AdamW(m.parameters(), lr=3e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
	loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1); scaler = torch.amp.GradScaler(dev, enabled=(dev=='cuda'))
	for ep in range(epochs):
		m.train()
		for x, y in loader:
			opt.zero_grad()
			with torch.amp.autocast(dev, enabled=(dev=='cuda')):
				loss = loss_fn(m(x.to(dev)), y.to(dev))
			scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
		sched.step()
	m.eval(); test_ld = torch.utils.data.DataLoader(ImgDs(te, img_dir, id_col, tf_te), batch_size=32, shuffle=False); preds = list()
	with torch.no_grad():
		for x in test_ld:
			x = x.to(dev); p1 = torch.softmax(m(x), dim=1); p2 = torch.softmax(m(torch.flip(x, (3,))), dim=1); p3 = torch.softmax(m(torch.flip(x, (2,))), dim=1)
			preds.append(uniq[((p1 + p2 + p3) / 3.0).argmax(dim=1).cpu().numpy()])
	pd.DataFrame({id_col: te[id_col], target: np.concatenate(preds)}).to_csv(out_csv, index=False)
	print('V2_CV_DONE:', out_csv, round(time.time() - t0, 2))
