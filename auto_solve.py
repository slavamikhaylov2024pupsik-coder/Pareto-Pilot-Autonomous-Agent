import os, json, importlib
import v4_cv, v3_rag

def solve_any(train_csv='train.csv', test_csv='test.csv', out_csv='submission.csv', img_dir=None, corpus_csv=None, queries_csv=None):
	if corpus_csv and queries_csv:
		return v3_rag.run_v3_rag(corpus_csv, queries_csv, out_csv)
	if img_dir and os.path.isdir(img_dir):
		return v4_cv.run_v4_cv(train_csv, test_csv, img_dir, out_csv)
	champ = json.load(open('AGENT_BRAIN.json', encoding='utf-8'))['champion'] if os.path.exists('AGENT_BRAIN.json') else 'v_swarm_E_multi'
	mod = importlib.import_module(champ)
	fn = getattr(mod, 'run_cand', None) or getattr(mod, 'run_' + champ.split('_')[0])
	return fn(train_csv, test_csv, out_csv)
