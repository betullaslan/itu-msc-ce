import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    os.environ["MPLBACKEND"] = "Agg"
    for folder in ["results", "figures"]:
        (root / folder).mkdir(exist_ok=True)
    for command in [
        "-m financial_networks.network_analysis",
        "-m financial_networks.isolation_analysis",
        "-m financial_networks.model_comparison",
        "-m unittest -v tests.test_sir_model tests.test_null_model tests.test_conditional_analysis",
        "-m tests.test_isolation",
        "-m financial_networks.sir_model",
        "-m financial_networks.null_model",
        "-m financial_networks.paper_figures",
        "-m financial_networks.null_figures",
    ]:
        print("Running", command, flush=True)
        subprocess.run([sys.executable, *command.split()], cwd=root, check=True)
