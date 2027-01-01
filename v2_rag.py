import math, re, time, numpy as np, pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
def ru_stem(w): return re.sub(r'(ами|ями|ого|его|ому|ему|ыми|ими|иях|иям|ах|ях|ов|ев|ей|ом|ем|ам|ям|ую|юю|ая|яя|ое|ее|ые|ие|ый|ий|ой|ть|ти|ся|сь|ет|ут|ют|ит|ат|ят|ал|ала|али|а|я|о|е|у|ю|ы|и|ь)$', '', w) if len(w)>4 else w
def tok(s): return [ru_stem(w) for w in re.findall(r'[а-яёa-z0-9]+', str(s).lower())]
def bm25_scores(docs_tok, queries_tok, k1=1.5, b=0.75):
	N = len(docs_tok); avgdl = sum(len(d) for d in docs_tok) / max(1, N)
	df = Counter(w for d in docs_tok for w in set(d))
	idf = {w: math.log((N - n + 0.5) / (n + 0.5) + 1.0) for w, n in df.items()}
	tfs = [Counter(d) for d in docs_tok]; dls = [len(d) for d in docs_tok]
	res = np.zeros((len(queries_tok), N), dtype=np.float32)
	for qi, q in enumerate(queries_tok):
		for w in q:
			if w not in idf: continue
			w_idf = idf[w]
			for di in range(N):
				f = tfs[di].get(w, 0)
				if f: res[qi, di] += w_idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dls[di] / avgdl))
	return res
def rrf(mats, k_rrf=60):
	out = np.zeros_like(mats[0], dtype=np.float32)
	for m in mats:
		order = np.argsort(-m, axis=1)
		ranks = np.argsort(order, axis=1)
		out += 1.0 / (k_rrf + ranks + 1.0)
	return out
def run_v2_rag(corpus_csv='corpus.csv', queries_csv='queries.csv', out_csv='submission.csv', k=5):
	t0 = time.time(); corp, quer = pd.read_csv(corpus_csv), pd.read_csv(queries_csv)
	d_col, t_col = corp.columns.tolist()[:2]; q_col, qt_col = quer.columns.tolist()[:2]
	docs = corp[t_col].fillna('').astype(str).tolist(); qs = quer[qt_col].fillna('').astype(str).tolist()
	d_ids = corp[d_col].values
	vw = TfidfVectorizer(ngram_range=(1,2), max_features=120000, sublinear_tf=True)
	vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=120000, sublinear_tf=True)
	Dw=vw.fit_transform(docs); sw=(vw.transform(qs) @ Dw.T).toarray()
	Dc=vc.fit_transform(docs); sc=(vc.transform(qs) @ Dc.T).toarray()
	sb = bm25_scores([tok(d) for d in docs], [tok(q) for q in qs])
	fused = rrf((sw, sc, sb))
	top_idx = np.argsort(-fused, axis=1)[:, :k]
	preds = [' '.join(str(x) for x in d_ids[row]) for row in top_idx]
	pd.DataFrame({q_col: quer[q_col], 'doc_ids': preds}).to_csv(out_csv, index=False)
	print('V2_RAG_DONE:', out_csv, round(time.time()-t0, 2))
