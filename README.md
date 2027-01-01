# Pareto-Pilot: Autonomous Web Execution & Multi-Output ML Framework

[![CI](https://github.com/slavamikhaylov2024pupsik-coder/Pareto-Pilot-Autonomous-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/slavamikhaylov2024pupsik-coder/Pareto-Pilot-Autonomous-Agent/actions/workflows/ci.yml)



[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--3811--1269-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0006-3811-1269)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25831038.svg)](https://doi.org/10.5281/zenodo.25831038)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25760156.svg)](https://doi.org/10.5281/zenodo.25760156)




An open-source execution and machine learning framework combining persistent Chromium CDP automation, transactional filesystem guardrails, and evolutionary multi-modal solvers (Tabular, Computer Vision, and RAG).




![Pareto-Pilot ML Benchmark](pareto_ml_benchmark.png)




## Verified Benchmarks




| Domain | Module | Metric | Result |
| :--- | :--- | :--- | :--- |
| **Binary Classification** | `v_swarm_E_multi.py` | ROC-AUC / Accuracy | **0.9992** AUC / **0.9916** Acc (`RedTeam=OK`) |
| **7-Target Regression** | `olympiad_autopilot.py` | Mean R2 x 100 | **86.93** (vs 84.11 single HistGBM) |
| **Computer Vision** | `v4_cv.py` | Test Accuracy | **0.9750** (2.81s on RTX 3060) |
| **Information Retrieval** | `v2_rag.py` | Recall@1 / Recall@5 | **1.0000** / **1.0000** (0.03s) |




## Core Architecture




1. **Unified Olympiad Router (`auto_solve.py`):** Automatically detects task modality (Tabular CSV, Image folder, or Text corpus) and dispatches to the best verified solver.
2. **Evolutionary Swarm & Judge (`swarm_abc.py`, `judge.py`):** Evaluates candidate feature/model mutations against dual validation splits and adversarial NaN/Inf stress tests before promotion.
3. **Persistent Browser & Radar (`bot_browser.py`, `radar_max.py`):** Connects to an isolated Chromium CDP session with eligibility filtering for student competitions.




## Author & Preprints




- **Author:** Vyacheslav Mikhaylov (School No. 64, Orenburg, Russia)
- **ORCID:** [0009-0006-3811-1269](https://orcid.org/0009-0006-3811-1269)
- **Preprint (Zenodo / CERN):** [DOI 10.5281/zenodo.25831038](https://doi.org/10.5281/zenodo.25831038)


