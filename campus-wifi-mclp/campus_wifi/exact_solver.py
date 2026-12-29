import math
import platform
import re
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter

import pulp

from .coverage import build_coverage
from .evaluation import evaluate_solution, zone_requirements
from .instances import validate_instance


def build_problem(instance, coverage):
    problem = pulp.LpProblem("campus_wifi_mclp", pulp.LpMaximize)
    x = {
        ap["id"]: problem.add_variable(f"x_{index}", cat="Binary")
        for index, ap in enumerate(instance["candidate_aps"], 1)
    }
    y = {
        point["id"]: problem.add_variable(f"y_{index}", cat="Binary")
        for index, point in enumerate(instance["demand_points"], 1)
    }
    weighted_by_zone = {zone["id"]: [] for zone in instance["zones"]}
    for index, point in enumerate(instance["demand_points"], 1):
        point_id = point["id"]
        reaching = coverage[point_id]
        problem += y[point_id] <= pulp.lpSum(x[ap_id] for ap_id in x if ap_id in reaching), f"cover_{index}"
        weighted_by_zone[point["zone_id"]].append(point["users"] * y[point_id])
    problem += pulp.lpSum(term for group in weighted_by_zone.values() for term in group), "covered_users"
    problem += pulp.lpSum(x.values()) <= instance["p"], "ap_budget"
    for index, (zone_id, zone) in enumerate(zone_requirements(instance).items(), 1):
        threshold = zone["required_ratio"] * zone["total_users"]
        covered = pulp.lpSum(weighted_by_zone[zone_id])
        problem += covered >= threshold, f"fairness_{index}"
        minimum = zone["required_minimum_users"]
        if math.isclose(threshold, minimum - 1, rel_tol=0, abs_tol=1e-6):
            problem += covered >= minimum, f"fairness_integer_{index}"
    return problem, x, y


@cache
def cbc_version(executable):
    try:
        completed = subprocess.run(
            [executable, "-version", "-quit"], check=True, capture_output=True,
            text=True, errors="replace", timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"^Version:[ \t]*(.+)$", completed.stdout, re.MULTILINE)
    return match.group(1).strip() if match else None


def _binary_ids(variables):
    selected = []
    for item_id, variable in variables.items():
        value = variable.value()
        if value is None or not math.isfinite(value) or min(abs(value), abs(value - 1)) > 1e-6:
            raise RuntimeError(f"CBC returned a non-binary value for {item_id}: {value!r}")
        if value > 0.5:
            selected.append(item_id)
    return selected


def _status(stats):
    status = pulp.LpSolveStatus
    if stats.status == status.Optimal:
        if not stats.has_solution:
            raise RuntimeError("CBC reported optimality without a solution")
        return "optimal"
    if stats.status == status.Infeasible:
        if stats.has_solution:
            raise RuntimeError("CBC reported infeasibility and a solution")
        return "infeasible"
    if stats.status == status.TimeLimit:
        return "time_limit_feasible" if stats.has_solution else "time_limit_no_solution"
    return "other_feasible" if stats.has_solution else "error_or_unknown"


def solve_exact(instance, *, time_limit=60.0, threads=1, log_path=None, export_lp=None):
    total_start = perf_counter()
    validate_instance(instance)
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time limit must be finite and positive")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")

    coverage = build_coverage(instance)
    coverage_end = perf_counter()
    problem, x, y = build_problem(instance, coverage)
    model_end = perf_counter()
    if export_lp is not None:
        export_lp = Path(export_lp)
        export_lp.parent.mkdir(parents=True, exist_ok=True)
        problem.writeLP(str(export_lp))
    config = {"time_limit_seconds": time_limit, "threads": threads, "relative_gap": 0,
              "absolute_gap": 0, "random_seed": 1, "time_mode": "elapsed"}
    solver = pulp.COIN_CMD(
        msg=False, timeLimit=time_limit, threads=threads, gapRel=0, gapAbs=0,
        randomSeed=1, timeMode="elapsed",
    )

    requirements = zone_requirements(instance)
    for zone in requirements.values():
        zone.update(covered_users=None, achieved_ratio=None, coverage_percent=None, fairness_satisfied=None)
    result = {
        "instance_id": instance["instance_id"], "baseline_id": instance.get("baseline_id"),
        "seed": instance.get("seed"), "demand_count": len(y), "candidate_count": len(x),
        "zone_count": len(requirements), "p": instance["p"], "radius": instance["radius"],
        "total_users": sum(zone["total_users"] for zone in requirements.values()),
        "solver": "COIN-OR CBC", "solver_api": "COIN_CMD", "solver_version": None,
        "solver_config": config, "python_version": platform.python_version(), "pulp_version": pulp.__version__,
        "status": "error_or_unknown", "solver_status": None, "is_proven_optimal": False,
        "has_feasible_solution": False, "elapsed_seconds": None, "solver_seconds": None,
        "objective": None, "optimal_objective": None, "best_bound": None,
        "raw_solver_objective": None, "certified_relative_gap_percent": None,
        "coverage_preprocessing_seconds": coverage_end - total_start,
        "model_building_seconds": model_end - coverage_end, "total_seconds": None,
        "selected_ap_ids": [], "selected_aps": [], "selected_ap_count": None,
        "covered_demand_ids": [], "covered_users": None, "coverage_percent": None,
        "zones": requirements, "budget_satisfied": None, "feasible": None,
    }
    if not solver.available():
        result["error"] = "CBC unavailable. Install requirements.txt or put cbc.exe on PATH."
        result["total_seconds"] = perf_counter() - total_start
        return result
    result["solver_version"] = cbc_version(str(solver.path))

    temp_root = Path(gettempdir())
    use_relative_paths = any(character.isspace() for character in str(temp_root))
    if use_relative_paths:
        temp_root = Path.cwd()
    with TemporaryDirectory(prefix="wifi-cbc-", dir=temp_root) as temporary_dir:
        solver.tmpDir = Path(temporary_dir).name if use_relative_paths else temporary_dir
        log_path = Path(log_path) if log_path is not None else Path(temporary_dir) / "cbc.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        solver.optionsDict["logPath"] = str(log_path)
        start = perf_counter()
        try:
            stats = problem.solve(solver)
        except (pulp.PulpError, OSError) as error:
            result.update(elapsed_seconds=perf_counter() - start, error=str(error))
            result["total_seconds"] = perf_counter() - total_start
            return result
        result["elapsed_seconds"] = perf_counter() - start
    result["status"] = _status(stats)
    result["solver_status"] = stats.status_str
    result["solver_seconds"] = stats.time
    bound = stats.best_bound
    if bound is not None and math.isfinite(bound) and abs(bound) < 1e50:
        result["best_bound"] = bound
    if not stats.has_solution:
        if result["status"] == "infeasible":
            result["best_bound"] = None
        result["total_seconds"] = perf_counter() - total_start
        return result

    verification_start = perf_counter()
    selected = _binary_ids(x)
    counted = _binary_ids(y)
    evaluated = evaluate_solution(instance, selected, coverage=coverage)
    objective = evaluated["covered_users"]
    optimal = stats.status == pulp.LpSolveStatus.Optimal
    result["raw_solver_objective"] = stats.objective
    if (not evaluated["feasible"] or not set(counted) <= set(evaluated["covered_demand_ids"])
            or (optimal and (counted != evaluated["covered_demand_ids"]
                or stats.objective is None
                or not math.isclose(objective, stats.objective, rel_tol=0, abs_tol=1e-6)))):
        raise RuntimeError(f"CBC result failed independent coverage verification for {instance['instance_id']}")
    optimal = stats.status == pulp.LpSolveStatus.Optimal
    result.update(evaluated, objective=objective, is_proven_optimal=optimal,
                  has_feasible_solution=True, optimal_objective=objective if optimal else None)
    if optimal:
        result["best_bound"] = objective
    elif result["best_bound"] is not None and result["best_bound"] < objective - 1e-6:
        result["best_bound"] = None
    result["certified_relative_gap_percent"] = certified_gap(result["best_bound"], objective)
    result["verification_seconds"] = perf_counter() - verification_start
    result["total_seconds"] = perf_counter() - total_start
    return result


def certified_gap(bound, objective):
    if bound is None or objective is None or not math.isfinite(bound) or bound < objective - 1e-6:
        return None
    if abs(bound) <= 1e-6:
        return 0.0 if abs(objective) <= 1e-6 else None
    return 100 * max(0, bound - objective) / abs(bound)
