import json
from pathlib import Path

from PIL import Image

from campus_wifi.exact_solver import solve_exact
from campus_wifi.instances import load_instance
from run_final_experiments import run, ROOT
from plot_results import generate, read_csv


def test_quick_integration(tmp_path):
    output=tmp_path/"quick"
    rows=run(output,quick=True)
    assert len(rows)==3
    assert len(read_csv(output/"all_runs.csv"))==9
    assert len(read_csv(output/"zone_coverage.csv"))==27
    assert next(r for r in rows if r["instance_id"]=="infeasible_01")["exact_objective"] is None
    before=(output/"exact"/"main_30_1.json").read_bytes()
    run(output,quick=True)
    assert before==(output/"exact"/"main_30_1.json").read_bytes()
    generate(output)
    assert (output/"tables"/"02_exact_vs_heuristic.csv").is_file()
    assert {p.suffix for p in (output / "tables").iterdir()} == {".csv"}
    with Image.open(output/"figures"/"01_main_placement.png") as im:
        im.verify()


def test_exact_gap_reporting():
    result=solve_exact(load_instance(ROOT/"data"/"main_30.json"))
    assert result["best_bound"]==result["objective"]==213
    assert result["certified_relative_gap_percent"]==0
    assert result["total_seconds"]>=result["elapsed_seconds"]
    infeasible=solve_exact(load_instance(ROOT/"data"/"infeasible_01.json"))
    assert infeasible["certified_relative_gap_percent"] is None
    assert infeasible["objective"] is None


def test_original_results_regression():
    import csv
    with (ROOT/"results"/"baseline"/"summary.csv").open(encoding="utf-8") as stream:
        original=list(csv.DictReader(stream))
    for row in original:
        final=json.loads((ROOT/"results"/"final"/"exact"/f"{row['instance_id']}_1.json").read_text())
        assert final["status"]==row["status"]
        assert (str(final["objective"]) if final["objective"] is not None else "")==row["objective"]
