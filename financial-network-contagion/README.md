# Shock Sources and Relays in Multiscale Financial Networks: A Neuro-Inspired Graph Analysis

This project investigates shock propagation and intermediary nodes in financial networks using wavelet-based directed graphs, contagion models, virtual node isolation, and randomized network experiments. The analysis covers 12 financial assets from 2019 to 2025, including 668 high-volatility trading days.

---

## Project Info

- **Project Name:** Shock Sources and Relays in Multiscale Financial Networks: A Neuro-Inspired Graph Analysis
- **Language:** Python
- **Author:** Betul Aslan

---

## Academic Info

- **Course:** Graph Theory and Algorithms
- **Institution:** Istanbul Technical University
- **Department:** Computer Engineering
- **Academic Year:** 2026–2027 Fall
- **Assignment:** Term Project

---

## Data

The analysis uses daily adjusted closing prices for 12 financial assets (AAPL, MSFT, JPM, BAC, XOM, CVX, JNJ, PFE, PG, KO, GLD, and TLT) and Cboe VIX closing values from January 2, 2019 to December 31, 2025.

- **Asset prices:** [HerdingAI stock-price-returns dataset](https://github.com/HerdingAI/stock-price-returns/), containing Yahoo Finance adjusted closing prices.
- **Volatility index:** [Cboe VIX Historical Data](https://www.cboe.com/tradable_products/vix/vix_historical_data).

The input data is stored locally. The project includes the generated results and figures, and the full analysis requires the local input files.

---

## Methodology

The analysis pipeline performs the following operations:

1. Constructs directed financial networks using Daubechies-4 wavelets in rolling 64-trading-day windows.
2. Calculates network metrics and examines major market events and value-at-risk forecasts.
3. Evaluates the relationship between network measures and market movements using conditional regression and trading-session-aware Newey–West standard errors.
4. Identifies shock sources and intermediary nodes through virtual outgoing-edge isolation.
5. Compares cumulative, incremental, and susceptible-infected-recovered (SIR) contagion models.
6. Performs model sensitivity analysis and 1,000 randomized network experiments.
7. Generates numerical results and PDF figures.

---

## Project Structure

```text
financial-network-contagion/
├── figures/
├── financial_networks/
│   ├── __init__.py
│   ├── conditional_analysis.py
│   ├── isolation_analysis.py
│   ├── model_comparison.py
│   ├── network_analysis.py
│   ├── network_construction.py
│   ├── null_figures.py
│   ├── null_model.py
│   ├── paper_figures.py
│   └── sir_model.py
├── results/
├── tests/
│   ├── __init__.py
│   ├── test_conditional_analysis.py
│   ├── test_isolation.py
│   ├── test_null_model.py
│   └── test_sir_model.py
├── README.md
├── requirements.txt
└── run_all.py
```

---

## File Descriptions

- **`figures/`** – Contains the generated PDF visualizations.
- **`results/`** – Contains the generated numerical analysis results.
- **`tests/`** – Contains numerical tests for the regression, isolation, SIR, and randomization methods.
- **`conditional_analysis.py`** – Estimates conditional associations between network measures and market movements.
- **`isolation_analysis.py`** – Evaluates the impact of blocking outgoing edges and ranks intermediary nodes.
- **`model_comparison.py`** – Compares cumulative and incremental shock propagation.
- **`network_analysis.py`** – Performs rolling network analysis, event analysis, and value-at-risk evaluation.
- **`network_construction.py`** – Constructs directed weighted adjacency matrices from financial time series.
- **`null_figures.py`** – Generates visualizations of randomized network experiments.
- **`null_model.py`** – Performs randomized network experiments and calculates Monte Carlo statistics.
- **`paper_figures.py`** – Generates PDF visualizations of the analysis results.
- **`requirements.txt`** – Specifies the Python dependencies.
- **`run_all.py`** – Runs the complete analysis, validation, and visualization pipeline.
- **`sir_model.py`** – Implements SIR contagion simulations and parameter sensitivity analysis.

---
