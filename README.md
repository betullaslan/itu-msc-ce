# MSc Projects – Computer Engineering @ Istanbul Technical University

This repository contains selected coursework and term projects from the MSc in Computer Engineering program at Istanbul Technical University.

Each project is located in its own folder and includes a separate README with details, code files, and implementation explanations.

## Projects Overview

### 1. `financial-network-contagion/`

**Shock Sources and Relays in Multiscale Financial Networks: A Neuro-Inspired Graph Analysis**

A Python-based analysis of shock propagation and intermediary nodes in financial networks using wavelet-based directed graphs, contagion models, and randomized network experiments.

**Main Files:**

- `figures/` – PDF figures
- `financial_networks/` – network construction, statistical analysis, contagion models, and visualization
- `results/` – analysis results
- `tests/` – numerical validation tests
- `requirements.txt` – Python dependencies
- `run_all.py` – complete analysis pipeline

**Features:**

- Wavelet-based construction of directed financial networks
- Network metrics and market event analysis
- Identification of shock sources and intermediary nodes
- Cumulative, incremental, and SIR contagion models
- Virtual node isolation and randomized network experiments
- Statistical analysis and visualization

**Course:** Graph Theory and Algorithms

---

### 2. `campus-wifi-mclp/`

**Fairness-Constrained Maximal Covering Location Problem for Campus Wi-Fi Access Point Placement**

A Python project that optimizes campus Wi-Fi access point placement under an installation budget and minimum coverage requirements for each zone.

**Main Files and Folders**

- `campus_wifi/` - model, coverage evaluation, and solvers
- `data/` and `results/` - input datasets and saved baseline and final experiments
- `docs/` and `tests/` - methods, findings, and automated checks
- `generate_data.py` and `generate_large.py` - generate synthetic instances
- `solve_exact.py` and `solve_heuristic.py` - solve one instance
- `run_experiments.py` and `run_final_experiments.py` - run experiments
- `plot_results.py` - generate CSV tables and PNG figures
- `requirements.txt` - Python dependencies

**Features**

- Exact optimization with CBC and comparison with greedy and FA-GLS
- Zone-level feasibility checks and independent coverage verification
- Budget, coverage radius, and fairness sensitivity analysis
- Scalability experiments on instances with up to 1,000 demand points

**Course:** Discrete Optimization

---

> For more details, refer to the README files inside each project folder.
