import os, time, numpy as np, pandas as pd, torch, torchvision as tv
class ImgDs(torch.utils.data.Dataset):
 def init(self, df, img_dir, id_col, tf, y=None):
  self.paths = [tv.io.read_image(os.path.join(img_dir, str(x))) for x in df[id_col]]
  self.tf = tf; self.y = y
 def len(self): return len(self.paths)
 def getitem(self, i):
  x = self.tf(self.paths[i].float() / 255.0)
  return (x, torch.tensor(self.y[i], dtype=torch.long)) if self.y is not None else x
def run_cv(train_csv='train.csv', test_csv='test.csv', img_dir='images', out_csv='submission.csv', epochs=5):
 t0 = time.time(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
 tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
 id_col = te.columns.tolist().pop(0); target = [c for c in tr.columns if c not in te.columns].pop(0)
 uniq = np.unique(tr[target]); nc = len(uniq); y_idx = np.searchsorted(uniq, tr[target])
 norm = tv.transforms.v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
 tf_tr = tv.transforms.v2.Compose((tv.transforms.v2.Resize((224, 224)), tv.transforms.v2.RandomHorizontalFlip(), norm))
 tf_te = tv.transforms.v2.Compose((tv.transforms.v2.Resize((224, 224)), norm))
 loader = torch.utils.data.DataLoader(ImgDs(tr, img_dir, id_col, tf_tr, y_idx), batch_size=32, shuffle=True)
 m = tv.models.convnext_tiny(weights='DEFAULT')
 m.classifier[2] = torch.nn.Linear(m.classifier[2].in_features, nc); m.to(dev)
 opt = torch.optim.AdamW(m.parameters(), lr=3e-4); loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
 for ep in range(epochs):
  m.train()
  for x, y in loader:
   opt.zero_grad(); out = m(x.to(dev)); loss = loss_fn(out, y.to(dev)); loss.backward(); opt.step()
 m.eval(); test_ld = torch.utils.data.DataLoader(ImgDs(te, img_dir, id_col, tf_te), batch_size=32, shuffle=False); preds = []
 with torch.no_grad():
  for x in test_ld:
   x = x.to(dev); p1 = torch.softmax(m(x), dim=1); p2 = torch.softmax(m(torch.flip(x, [3])), dim=1)
   preds.append(uniq[(0.5 * p1 + 0.5 * p2).argmax(dim=1).cpu().numpy()])
 pd.DataFrame({id_col: te[id_col], target: np.concatenate(preds)}).to_csv(out_csv, index=False)
 print('CV_DONE:', out_csv, round(time.time() - t0, 1))
