# Fairness-Constrained Maximal Covering Location Problem for Campus Wi-Fi Access Point Placement

This project selects campus Wi-Fi access point locations to maximize the number of users covered. The model limits the number of access points and requires each campus zone to meet its own minimum coverage target.

---

## Project Info

- **Project Name:** Fairness-Constrained Maximal Covering Location Problem for Campus Wi-Fi Access Point Placement
- **Language:** Python
- **Author:** Betul Aslan

---

## Academic Info

- **Course:** Discrete Optimization
- **Institution:** Istanbul Technical University
- **Department:** Computer Engineering
- **Academic Year:** 2026–2027 Fall
- **Assignment:** Term Project

---

## Data

The project includes 23 synthetic configurations covering baseline instances, sensitivity scenarios, and larger cross-zone instances. The datasets specify weighted demand points, candidate access point locations, coverage radii, budgets, and zone-level minimum coverage ratios.

## Methodology

1. Compute which demand points each candidate access point covers using the distance and coverage radius.
2. Solve the binary optimization model with CBC to obtain an exact reference where optimality is proven.
3. Compare the greedy baseline with FA-GLS, which adds a feasibility repair step and a one-for-one swap search.
4. Verify coverage independently and compare solution quality, runtime, and the effects of budget, radius, and zone requirements.

## Results

CBC proved optimality for 22 configurations and infeasibility for one. FA-GLS matched 11 of the 22 proven optima and had a mean optimality gap of 0.99%.

[Experimental findings](docs/experimental_findings.md) | [Heuristic methodology](docs/heuristic_methodology.md) | [Comparison CSV](results/final/comparison_summary.csv) | [PNG figures](results/final/figures/)

---

## Project Structure

```text
campus-wifi-mclp/
├── campus_wifi/
│   ├── __init__.py
│   ├── coverage.py
│   ├── evaluation.py
│   ├── exact_solver.py
│   ├── heuristic_solver.py
│   └── instances.py
├── data/
├── docs/
├── results/
├── tests/
│   ├── test_coverage.py
│   ├── test_evaluation.py
│   ├── test_exact_solver.py
│   ├── test_final_integration.py
│   ├── test_final_resume.py
│   ├── test_heuristic_solver.py
│   └── test_instances.py
├── README.md
├── generate_data.py
├── generate_large.py
├── plot_results.py
├── requirements.txt
├── run_experiments.py
├── run_final_experiments.py
├── solve_exact.py
└── solve_heuristic.py
```

---

## File Descriptions

- **`campus_wifi/coverage.py`** computes which demand points are within range of each candidate access point.
- **`campus_wifi/evaluation.py`** checks the access point budget and zone minimums for a placement and counts the users it covers.
- **`campus_wifi/exact_solver.py`** solves the placement problem with CBC.
- **`campus_wifi/heuristic_solver.py`** implements the greedy baseline and FA-GLS.
- **`campus_wifi/instances.py`** loads and validates instance files.
- **`generate_data.py` and `generate_large.py`** generate the source instances and larger experimental cases.
- **`solve_exact.py` and `solve_heuristic.py`** run the solvers on a single instance.
- **`run_experiments.py` and `run_final_experiments.py`** run the baseline and solver comparison experiments.
- **`plot_results.py`** generates CSV tables and PNG figures from saved runs.
- **`data/`**, **`results/`**, **`docs/`**, and **`tests/`** contain the datasets, saved experiments, technical notes, and automated tests, respectively.
- **`requirements.txt`** lists the Python dependencies.

## Quick Start

```sh
python -m pip install -r requirements.txt
python solve_exact.py --instance data/main_30.json
```
