# Pareto-Pilot: Autonomous Web & Multi-Output ML Agent

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25831038.svg)](https://doi.org/10.5281/zenodo.25831038)

[an autonomous execution and machine learning pipeline built for data science olympiads, AI hackathons, and research automation.]()

An autonomous execution and machine learning pipeline built for data science olympiads, AI hackathons, and research automation.

![Pareto-Pilot ML Benchmark](pareto_ml_benchmark.png)

## Core Architecture

1. **Autonomous Browser Engine (genius.py):** Powered by `browser-use 1.0` with a multi-provider LLM cascade (Gemini Flash Lite -> Gemma 31B -> local Ollama) and a strict `Control & Privacy Guard`.
2. **Multi-Output Tabular ML Solver (ml_solver_v2.py):** Automated pairwise interaction and frequency feature engineering, leak-free K-Fold cross-validation, and out-of-fold blending (HistGBM + ExtraTrees + RandomForest) optimized for multi-target R2 scores (**Mean R2 x 100 = 85.83** vs 84.11 single HistGBM).
3. **Opportunity & Olympiad Radar (radar_rf.py):** Automated aggregation of AI competitions, grants, and hackathons.

## Quick Start

```bash
pip install -r requirements.txt
python ml_solver_v2.py
```

## Author & Research Links

- **Author:** Vyacheslav Mikhaylov (Orenburg, Russia)
- **ORCID:** [0009-0006-3811-1269](https://orcid.org/0009-0006-3811-1269)
- **Preprint #2 (Zenodo / CERN):** [DOI 10.5281/zenodo.25831038](https://doi.org/10.5281/zenodo.25831038)
- **Preprint #1 (Zenodo / CERN):** [DOI 10.5281/zenodo.25760156](https://doi.org/10.5281/zenodo.25760156)
