# Pareto-Pilot: Autonomous Web & Multi-Output ML Agent

An autonomous execution and machine learning pipeline built for data science olympiads, AI hackathons, and research automation.

![Pareto-Pilot ML Benchmark](pareto_ml_benchmark.png)

## Core Architecture
1. **Autonomous Browser Engine (`genius.py`):** Powered by `browser-use 1.0` with a multi-provider LLM cascade (Gemini Flash Lite -> Gemma 31B -> local Ollama) and a strict `Control & Privacy Guard` that prevents unauthorized form submissions or prompt injections.
2. **Multi-Output Tabular ML Solver (`ml_solver_v2.py`):** Automated pairwise interaction and frequency feature engineering, leak-free K-Fold cross-validation, and out-of-fold blending (`HistGBM` + `ExtraTrees` + `RandomForest`) optimized for multi-target R^2 scores.
3. **Opportunity & Olympiad Radar (pradar_rf.py):** Automated aggregation of AI competitions, grants, and hackathons.

## Quick Start
```bash
pip install -r requirements.txt
python ml_solver_v2.py
```

## Author & Research Links
- **Author:** Vyacheslav Mikhaylov (Orenburg, Russia)
- **ORCID:** [0009-0006-3811-1269](https://orcid.org/0009-0006-3811-1269)
- **Previous Preprint (Zenodo / CERN):** [DOI 10.5281/zenodo.25760156](https://doi.org/10.5281/zenodo.25760156)
