import csv
import tempfile
from itertools import combinations
from math import hypot
from pathlib import Path
from types import SimpleNamespace

import pulp
import pytest

from generate_data import CROSS_ZONE_ID, generate_all, make_cross_zone_instance
from run_experiments import NO_ZONE_MINIMUMS_ID, run_experiments

from campus_wifi.coverage import build_coverage
from campus_wifi.evaluation import evaluate_solution
from campus_wifi.exact_solver import solve_exact
from campus_wifi.instances import clone_scenario, load_instance

DATA = Path(__file__).resolve().parents[1] / "data"


def brute_force(instance):
    values = []
    aps = instance["candidate_aps"]
    demands = instance["demand_points"]
    groups = {
        zone["id"]: [point for point in demands if point["zone_id"] == zone["id"]]
        for zone in instance["zones"]
    }
    for count in range(instance["p"] + 1):
        for selected in combinations(aps, count):
            totals = {
                zone_id: sum(point["users"] for point in points if any(
                    hypot(point["x"] - ap["x"], point["y"] - ap["y"]) <= instance["radius"]
                    for ap in selected
                ))
                for zone_id, points in groups.items()
            }
            if all(totals[zone["id"]] >= zone["tau"] * sum(
                point["users"] for point in groups[zone["id"]]
            ) for zone in instance["zones"]):
                values.append(sum(totals.values()))
    return max(values, default=None)


@pytest.mark.parametrize("instance_id", ["small_01", "small_02"])
def test_exact_matches_brute_force(instance_id):
    instance = load_instance(DATA / f"{instance_id}.json")
    result = solve_exact(instance)
    assert result["is_proven_optimal"], result
    assert result["status"] == "optimal"
    assert result["objective"] == result["optimal_objective"] == brute_force(instance)


def test_main_result_is_verified_and_matches_lp_export(tmp_path):
    instance = load_instance(DATA / "main_30.json")
    lp_path = tmp_path / "model.lp"
    log_path = tmp_path / "cbc.log"
    result = solve_exact(instance, export_lp=lp_path, log_path=log_path)
    assert result["is_proven_optimal"], result
    independent = evaluate_solution(instance, result["selected_ap_ids"])
    assert result["has_feasible_solution"] and independent["feasible"]
    assert result["objective"] == independent["covered_users"]
    assert result["zones"] == independent["zones"]
    assert result["elapsed_seconds"] > 0
    lp_text = lp_path.read_text(encoding="utf-8")
    assert all(label in lp_text for label in ("ap_budget:", "cover_30:", "fairness_3:"))
    assert log_path.stat().st_size > 0


def test_infeasible_and_classical_mclp():
    instance = load_instance(DATA / "infeasible_01.json")
    result = solve_exact(instance)
    assert brute_force(instance) is None
    assert result["status"] == "infeasible", result
    assert not result["has_feasible_solution"]
    assert not result["is_proven_optimal"]
    assert result["objective"] is None and result["optimal_objective"] is None
    assert result["selected_ap_ids"] == result["covered_demand_ids"] == []
    assert all(zone["covered_users"] is None for zone in result["zones"].values())
    classical = clone_scenario(instance, "classical", tau={"A": 0, "B": 0, "C": 0})
    unconstrained = solve_exact(classical)
    assert unconstrained["is_proven_optimal"], unconstrained
    assert unconstrained["objective"] == brute_force(classical) > 0


def test_more_aps_cannot_reduce_the_optimum():
    instance = load_instance(DATA / "main_30.json")
    low = solve_exact(clone_scenario(instance, "p4", p=4))
    high = solve_exact(clone_scenario(instance, "p6", p=6))
    assert low["is_proven_optimal"] and high["is_proven_optimal"]
    assert low["objective"] <= high["objective"]


def test_time_limit_status_with_and_without_incumbent(monkeypatch):
    real_solve = pulp.LpProblem.solve
    instance = load_instance(DATA / "small_02.json")

    def stopped_with_incumbent(problem, *args, **kwargs):
        stats = real_solve(problem, *args, **kwargs)
        assert stats.status == pulp.LpSolveStatus.Optimal
        stats.status = pulp.LpSolveStatus.TimeLimit
        return stats

    monkeypatch.setattr(pulp.LpProblem, "solve", stopped_with_incumbent)
    result = solve_exact(instance)
    assert result["status"] == "time_limit_feasible"
    assert result["has_feasible_solution"] and not result["is_proven_optimal"]
    assert result["objective"] is not None and result["optimal_objective"] is None

    monkeypatch.setattr(pulp.LpProblem, "solve", lambda *args, **kwargs: SimpleNamespace(
        status=pulp.LpSolveStatus.TimeLimit, status_str="Time limit", has_solution=False,
        time=0.1, best_bound=200, objective=999,
    ))
    result = solve_exact(instance)
    assert result["status"] == "time_limit_no_solution"
    assert result["objective"] is None and not result["has_feasible_solution"]
    assert result["best_bound"] == 200


def test_cbc_handles_spaces_in_temporary_directory(tmp_path, monkeypatch):
    temporary_root = tmp_path / "temp directory"
    temporary_root.mkdir()
    project_folder = tmp_path / "project folder"
    project_folder.mkdir()
    monkeypatch.chdir(project_folder)
    monkeypatch.setattr(tempfile, "tempdir", str(temporary_root))
    for variable in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(variable, str(temporary_root))

    result = solve_exact(load_instance(DATA / "main_30.json"))

    assert result["status"] == "optimal", result
    assert result["optimal_objective"] == 213
    assert not list(project_folder.iterdir())
    assert not list(temporary_root.iterdir())


def test_experiment_output_matches_submission_layout(tmp_path):
    data_dir, output_dir = tmp_path / "data", tmp_path / "results"
    generate_all(data_dir)

    rows = run_experiments(data_dir, output_dir, time_limit=60)
    assert {path.name for path in output_dir.iterdir()} == {"summary.csv", "details"}
    assert len(list((output_dir / "details").glob("*.json"))) == 14
    assert len(list((data_dir / "scenarios").glob("*.json"))) == 7
    with (output_dir / "summary.csv").open(encoding="utf-8", newline="") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == len(rows) == 14
    by_id = {row["instance_id"]: row for row in summary}
    assert by_id[CROSS_ZONE_ID]["optimal_objective"] == "964"
    assert by_id[NO_ZONE_MINIMUMS_ID]["optimal_objective"] == "1086"
    original = load_instance(data_dir / f"{CROSS_ZONE_ID}.json")
    comparison = load_instance(data_dir / "scenarios" / f"{NO_ZONE_MINIMUMS_ID}.json")
    assert comparison["demand_points"] == original["demand_points"]
    assert comparison["candidate_aps"] == original["candidate_aps"]
    assert (comparison["p"], comparison["radius"]) == (original["p"], original["radius"])
    assert all(zone["tau"] == 0 for zone in comparison["zones"])
    for row in summary:
        assert row["result_file"] == f"details/{row['instance_id']}.json"
        assert (output_dir / row["result_file"]).is_file()
        assert load_instance(output_dir / row["input_file"])["instance_id"] == row["instance_id"]

    assert (data_dir / f"{CROSS_ZONE_ID}.json").read_bytes() == (DATA / f"{CROSS_ZONE_ID}.json").read_bytes()
    run_experiments(data_dir, output_dir, time_limit=60, sensitivity=False)
    assert {path.name for path in output_dir.iterdir()} == {"summary.csv", "details"}
    assert len(list((output_dir / "details").glob("*.json"))) == 6


def test_cbc_enforces_fractional_fairness_just_above_an_integer():
    instance = {
        "instance_id": "rounding_boundary", "coordinate_unit": "m", "p": 1, "radius": 1,
        "zones": [{"id": "A", "tau": 0.500000005}],
        "demand_points": [
            {"id": "D1", "zone_id": "A", "x": 0, "y": 0, "users": 1},
            {"id": "D2", "zone_id": "A", "x": 10, "y": 0, "users": 1},
        ],
        "candidate_aps": [
            {"id": "AP1", "x": 0, "y": 0},
            {"id": "AP2", "x": 10, "y": 0},
        ],
    }
    assert solve_exact(instance)["status"] == "infeasible"
    assert solve_exact(clone_scenario(instance, "integer_boundary", tau={"A": 0.5}))["optimal_objective"] == 1


def test_cross_zone_instance_is_reproducible_and_fair():
    instance = load_instance(DATA / f"{CROSS_ZONE_ID}.json")
    assert instance == make_cross_zone_instance()
    ap_zones = {ap["id"]: set() for ap in instance["candidate_aps"]}
    coverage = build_coverage(instance)
    for point in instance["demand_points"]:
        for ap_id in coverage[point["id"]]:
            ap_zones[ap_id].add(point["zone_id"])
    assert sum(len(zones) > 1 for zones in ap_zones.values()) == 17

    result = solve_exact(instance)
    assert result["is_proven_optimal"], result
    assert result["optimal_objective"] == 964
    assert evaluate_solution(instance, result["selected_ap_ids"])["feasible"]
