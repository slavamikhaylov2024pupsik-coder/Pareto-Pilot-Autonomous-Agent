import re, time, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
def tok(s): return re.findall(r'[а-яёa-z0-9]+', str(s).lower())
def run_rag(corpus_csv='corpus.csv', queries_csv='queries.csv', out_csv='submission.csv', k=5):
 t0 = time.time()
 corp, quer = pd.read_csv(corpus_csv), pd.read_csv(queries_csv)
 d_col, t_col = corp.columns.tolist()[:2]
 q_col, qt_col = quer.columns.tolist()[:2]
 docs = corp[t_col].fillna('').astype(str).tolist()
 qs = quer[qt_col].fillna('').astype(str).tolist()
 d_ids = corp[d_col].values
 vw = TfidfVectorizer(ngram_range=(1,2), max_features=120000, sublinear_tf=True)
 vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=120000, sublinear_tf=True)
 Xw_d = vw.fit_transform(docs); Xw_q = vw.transform(qs)
 Xc_d = vc.fit_transform(docs); Xc_q = vc.transform(qs)
 sw = (Xw_q @ Xw_d.T).toarray(); sc = (Xc_q @ Xc_d.T).toarray()
 blend = 0.6 * sw + 0.4 * sc
 top_idx = np.argsort(-blend, axis=1)[:, :k]
 preds = [' '.join(str(x) for x in d_ids[row]) for row in top_idx]
 pd.DataFrame({q_col: quer[q_col], 'doc_ids': preds}).to_csv(out_csv, index=False)
 print('RAG_DONE:', out_csv, round(time.time()-t0, 2))
