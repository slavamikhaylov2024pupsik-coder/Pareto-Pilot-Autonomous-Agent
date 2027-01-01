import os, sys, pandas as pd
def solve(data_dir=".", out_csv="submission.csv"):
	files = set(os.listdir(data_dir))
	if "corpus.csv" in files and "queries.csv" in files:
		import v2_rag; v2_rag.run_v2_rag(os.path.join(data_dir,"corpus.csv"), os.path.join(data_dir,"queries.csv"), out_csv)
	elif "images" in files or any(f.endswith((".jpg",".png")) for f in files):
		import v4_cv; img_d = os.path.join(data_dir,"images") if "images" in files else data_dir; v4_cv.run_v4_cv(os.path.join(data_dir,"train.csv"), os.path.join(data_dir,"test.csv"), img_d, out_csv)
	else:
		import v8_tabular; v8_tabular.run_v8(os.path.join(data_dir,"train.csv"), os.path.join(data_dir,"test.csv"), out_csv)
	df = pd.read_csv(out_csv); assert not df.isna().any().any(), "NaN detected in submission"
	print("PARETO_V3_AUTO_SOLVE_VERIFIED ->", out_csv, df.shape)
if len(sys.argv)>1: solve(sys.argv)
