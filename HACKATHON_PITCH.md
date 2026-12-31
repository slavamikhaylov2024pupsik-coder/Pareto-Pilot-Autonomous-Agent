Pareto-Pilot: Autonomous Web Execution & Multi-Output Tabular StackNet Agent
Inspiration
Modern AI agents often stop at single-prompt text generation or fragile browser scripts that stall on dynamic UIs, permission dialogs, and dirty multi-target datasets. We built Pareto-Pilot to bridge autonomous web navigation with leak-free, self-optimizing machine learning in a single resilient local runtime.
What it does
Zero-Prompt Autonomous Web & Opportunity Radar (bot_browser.py, genius.py, radar_max.py): Connects to an isolated persistent Chromium CDP session (port 9223) with zero permission interruptions, automatically scanning Devpost and Kaggle daily via Windows Task Scheduler (ParetoRadarDaily) and executing multi-step browser workflows.
Self-Optimizing Multi-Output ML Autopilot (olympiad_autopilot.py v6.0): Automatically ingests raw CSV datasets, detects task types (Binary ROC-AUC, Multiclass Macro-F1, Multi-Target Regression R²), extracts TF-IDF + TruncatedSVD NLP embeddings, computes leak-free Out-of-Fold Target Encodings, trains a 5-fold diverse ensemble (HistGradientBoosting + ExtraTrees + RandomForest), and fits a second-level StackNet (RidgeCV / LogisticRegression) meta-learner.
Process Watchdog & Audit Guardrails (pc_hands.py): Enforces a hard execution timeout with full Windows process-tree termination (taskkill /F /T), atomic .bak backups, destructive-command filtering, and audit.log tracing.
How we built it
Browser & Orchestration: Python 3.12, Playwright CDP, browser-use 1.0, FastAPI, and Uvicorn.
Machine Learning & NLP: scikit-learn, NumPy, Pandas (v3.x compatible), TfidfVectorizer, TruncatedSVD, RidgeCV, and LogisticRegression.
Research & Reproducibility: Peer-archived architecture and benchmark results published on CERN / Zenodo under DOI 10.5281/zenodo.25831038 and DOI 10.5281/zenodo.25760156 (ORCID 0009-0006-3811-1269).
Accomplishments that we're proud of
Achieved 0.9978 Binary ROC-AUC, 0.9509 Multiclass Macro-F1, and up to 86.93 R² x 100 across a 7-target real-world engagement benchmark in 33 seconds end-to-end.
Built a fully autonomous daily competition radar that discovers and indexes live AI/ML hackathons and Kaggle competitions automatically.
What's next for Pareto-Pilot
Adding native ONNX/TensorRT inference export and multi-modal vision-language DOM grounding for complex canvas-based web applications.
