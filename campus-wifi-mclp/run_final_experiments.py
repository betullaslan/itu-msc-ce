"""Execute serial, resumable final comparisons and export measured summaries."""
import argparse
import csv
import json
import hashlib
import math
import platform
import statistics
import os
import ctypes
from pathlib import Path
from importlib.metadata import version

import pulp
from campus_wifi.exact_solver import solve_exact, certified_gap, cbc_version
from campus_wifi.heuristic_solver import solve_heuristic
from campus_wifi.instances import load_instance, write_json
from campus_wifi.evaluation import evaluate_solution, zone_requirements
from generate_large import characteristics
from solve_exact import input_digest

ROOT = Path(__file__).resolve().parent
METHODS = ("exact", "greedy", "heuristic")
COMPLETED_STATUSES = {
    "exact": {"optimal", "infeasible", "time_limit_feasible", "time_limit_no_solution", "other_feasible"},
    "greedy": {"feasible", "no_feasible_solution_found"},
    "heuristic": {"feasible", "no_feasible_solution_found"},
}


def is_sensitivity(instance_id):
    return instance_id.startswith("main_30") or instance_id in (
        "cross_zone_150", "cross_zone_150_no_zone_minimums")


def normalized_path(path):
    return str(path).replace("\\", "/")


def normalized_config(config):
    normalized = dict(config, instances=[normalized_path(p) for p in config["instances"]])
    if "input_hashes" in config:
        normalized["input_hashes"] = {normalized_path(p): value for p, value in config["input_hashes"].items()}
    return normalized


def current_environment(config):
    return dict(os=platform.platform(), python=platform.python_version(),
                cpu=os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or "unavailable",
                ram_bytes=ram_bytes(), logical_cpus=os.cpu_count(), pulp=pulp.__version__,
                cbc=cbc_version(str(pulp.COIN_CMD().path)), matplotlib=version("matplotlib"),
                orloge=version("orloge"), cbcbox=version("cbcbox"),
                machine_id=hashlib.sha256(platform.node().encode()).hexdigest(),
                settings=config)


def resume_error(reason):
    return ValueError(f"{reason}. Choose a different output directory with --output-dir.")


def saved_result(file, instance, method, repeat):
    if not file.exists():
        return None
    try:
        result = json.loads(file.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return {"status": "error_or_unknown", "error": "Incomplete or invalid JSON"}
    if not isinstance(result, dict):
        return {"status": "error_or_unknown", "error": "Invalid result record"}
    expected = {"instance_id": instance["instance_id"], "algorithm": method,
                "repetition_id": repeat, "input_sha256": input_digest(instance)}
    for key, value in expected.items():
        if key in result and result[key] != value:
            raise resume_error(f"Saved result mismatch ({key}) in {file}")
    if any(key not in result for key in (*expected, "status", "objective",
                                         "has_feasible_solution", "total_seconds", "coverage_percent",
                                         "zones", "selected_ap_ids", "is_proven_optimal")):
        return {"status": "error_or_unknown", "error": "Incomplete result record"}
    return result


def completed(result, method):
    if not result or result.get("status") not in COMPLETED_STATUSES[method]:
        return False
    feasible = result.get("has_feasible_solution")
    expected_feasible = result["status"] in {"optimal", "time_limit_feasible", "other_feasible", "feasible"}
    if feasible is not expected_feasible or (result.get("objective") is not None) != expected_feasible:
        return False
    if result.get("is_proven_optimal") is not (result["status"] == "optimal"):
        return False
    runtime = result.get("total_seconds")
    return isinstance(runtime, (int, float)) and math.isfinite(runtime) and runtime >= 0


def check_run_settings(result, method, config, file):
    if not completed(result, method):
        return
    if method == "exact":
        expected = dict(time_limit_seconds=config["time_limit"], threads=config["threads"],
                        relative_gap=config["relative_gap"], absolute_gap=config["absolute_gap"],
                        random_seed=config["exact_seed"], time_mode="elapsed")
        actual = result.get("solver_config")
    else:
        expected = dict(greedy_only=method == "greedy", starts=config["starts"],
                        max_repair_iterations=config["max_repair_iterations"],
                        max_local_search_iterations=config["max_local_search_iterations"])
        actual = result.get("algorithm_config")
    if actual != expected:
        raise resume_error(f"Saved solver or algorithm settings differ in {file}")


def prepare_resume(output, cases, config):
    """Validate all manifests and existing records before writing any output."""
    config_path = output/"experiment_config.json"
    environment_path = output/"environment.json"
    current = current_environment(config)
    existing = config_path.exists() or environment_path.exists()
    if existing:
        if not (config_path.exists() and environment_path.exists()):
            raise resume_error("Incomplete experiment metadata")
        previous = normalized_config(json.loads(config_path.read_text(encoding="utf-8")))
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        legacy = "input_hashes" not in previous or "machine_id" not in environment
        comparable = dict(config)
        if "input_hashes" not in previous:
            comparable.pop("input_hashes")
        if previous != comparable or normalized_config(environment["settings"]) != previous:
            raise resume_error("Existing output uses a different experiment configuration")
        for key in ("os", "cpu", "python", "pulp", "cbc", "ram_bytes", "logical_cpus",
                    "matplotlib", "orloge", "cbcbox", "machine_id"):
            if key == "machine_id" and legacy:
                continue
            if environment.get(key) != current.get(key):
                raise resume_error(f"Existing output uses a different environment ({key})")
    else:
        legacy = False
        if any(file for method in METHODS for file in (output/method).glob("*.json")):
            raise resume_error("Existing raw runs have no experiment metadata")

    pending = []
    for path in cases:
        instance = load_instance(path)
        repeats = config["large_repetitions"] if path.parent.name == "large" else config["repetitions"]
        for repeat in range(1, repeats+1):
            for method in METHODS:
                file = output/method/f"{instance['instance_id']}_{repeat}.json"
                saved = saved_result(file, instance, method, repeat)
                check_run_settings(saved, method, config, file)
                if not completed(saved, method):
                    pending.append((path, instance, repeat, method, file))
    if legacy and pending:
        raise resume_error("Legacy output has incomplete runs and lacks a machine identifier or full input hashes")
    if not existing:
        atomic_json(config_path, config)
        atomic_json(environment_path, current)
    return pending


def ram_bytes():
    """Report installed physical memory when the operating system exposes it."""
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                            ("extended", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total
        else:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    return "unavailable"


def csv_write(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


def summarize(output, cases, config):
    all_runs, comparison, zones, stages, datasets = [], [], [], [], []
    for path in cases:
        instance = load_instance(path)
        ident = instance["instance_id"]
        meta = characteristics(instance)
        datasets.append(meta)
        repetitions = config["large_repetitions"] if path.parent.name == "large" else config["repetitions"]
        row = {k: v for k, v in meta.items() if k != "zones"}
        results = {}
        for method in METHODS:
            runs = []
            statuses = []
            for repeat in range(1, repetitions+1):
                file = output / method / f"{ident}_{repeat}.json"
                saved = saved_result(file, instance, method, repeat)
                status = saved.get("status") if saved else "missing"
                if saved and not completed(saved, method):
                    status = "error_or_unknown"
                statuses.append(status)
                record = dict(saved or {}, instance_id=ident, algorithm=method,
                              repetition_id=repeat, status=status)
                all_runs.append({k:v for k,v in record.items() if not isinstance(v,(dict,list))})
                if completed(saved, method):
                    runs.append(saved)
            failed = statuses.count("error_or_unknown")
            missing = statuses.count("missing")
            status_counts = {status: statuses.count(status) for status in sorted(set(statuses))}
            overall = ("error_or_unknown" if failed else "incomplete" if missing else
                       statuses[0] if len(status_counts) == 1 else "mixed")
            row.update({f"{method}_status": overall,
                        f"{method}_repetitions": len(runs),
                        f"{method}_expected_repetitions": repetitions,
                        f"{method}_failed_repetitions": failed,
                        f"{method}_missing_repetitions": missing,
                        f"{method}_status_counts": json.dumps(status_counts, sort_keys=True)})
            if not runs:
                continue
            result = runs[0]
            results[method] = result
            times = [r["total_seconds"] for r in runs]
            row.update({f"{method}_feasible": result["has_feasible_solution"],
                        f"{method}_objective": result["objective"],
                        f"{method}_coverage_percent": result["coverage_percent"] if result["has_feasible_solution"] else None,
                        f"{method}_runtime_seconds": statistics.median(times),
                        f"{method}_runtime_mean": statistics.mean(times) if len(times)>1 else None,
                        f"{method}_runtime_std": statistics.stdev(times) if len(times)>1 else None})
            for z, values in result.get("zones", {}).items():
                covered = values["covered_users"]
                zones.append(dict(instance_id=ident, algorithm=method, zone_id=z,
                                  zone_name=next(q.get("name",z) for q in instance["zones"] if q["id"]==z),
                                  **values, remaining_deficit=None if covered is None else
                                  max(0,values["required_minimum_users"]-covered)))
        exact = results.get("exact", {})
        heuristic = results.get("heuristic", {})
        row.update(exact_proven_optimal=exact.get("is_proven_optimal"),
                   exact_best_bound=exact.get("best_bound"),
                   exact_certified_gap_percent=exact.get("certified_relative_gap_percent"),
                   heuristic_optimality_gap_percent=None, heuristic_bound_gap_percent=None,
                   heuristic_exceeds_exact_incumbent=False)
        h = heuristic.get("objective")
        e = exact.get("objective")
        if exact.get("is_proven_optimal") and h is not None:
            if h > e:
                raise RuntimeError(f"Heuristic exceeds proven optimum: {ident}")
            row["heuristic_optimality_gap_percent"] = certified_gap(e,h)
        elif h is not None:
            row["heuristic_bound_gap_percent"] = certified_gap(exact.get("best_bound"),h)
            row["heuristic_exceeds_exact_incumbent"] = e is not None and h > e
        if heuristic and "greedy_initial_objective" in heuristic:
            keys = ("greedy_initial_objective", "greedy_initial_feasible", "initial_fairness_deficit",
                    "objective_after_repair","feasible_after_repair","deficit_after_repair",
                    "objective_after_local_search","repair_seconds","local_search_seconds",
                    "repair_iterations","local_search_iterations")
            stage = {k:heuristic[k] for k in keys}
            improvement = (h-stage["objective_after_repair"] if h is not None and stage["feasible_after_repair"] else None)
            stage.update(instance_id=ident, local_search_improvement=improvement)
            stages.append(stage)
            row["local_search_improvement"] = improvement
        if h is not None and e is not None and row.get("heuristic_runtime_seconds") and row.get("exact_runtime_seconds") is not None:
            row["runtime_speedup"] = row["exact_runtime_seconds"]/row["heuristic_runtime_seconds"]
        comparison.append(row)
    csv_write(output/"all_runs.csv", all_runs)
    csv_write(output/"comparison_summary.csv", comparison)
    csv_write(output/"zone_coverage.csv", zones)
    csv_write(output/"algorithm_stage_summary.csv", stages)
    csv_write(output/"scalability_summary.csv", [r for r in comparison if r["demand_count"]>=150])
    csv_write(output/"sensitivity_summary.csv", [r for r in comparison if is_sensitivity(r["instance_id"])])
    atomic_json(output/"dataset_characteristics.json", datasets)
    return comparison


def summarize_saved(output):
    output = Path(output)
    config = normalized_config(json.loads((output/"experiment_config.json").read_text(encoding="utf-8")))
    cases = [ROOT/path for path in config["instances"]]
    for path in cases:
        expected = config.get("input_hashes", {}).get(path.relative_to(ROOT).as_posix())
        if expected is not None and input_digest(load_instance(path)) != expected:
            raise resume_error(f"Input changed for {path}")
    return summarize(output, cases, config)


def run(output, quick=False, time_limit=60):
    output = Path(output)
    cases = sorted((ROOT/"data").glob("*.json")) + sorted((ROOT/"data/scenarios").glob("*.json"))
    if quick:
        cases = [ROOT/"data"/f"{name}.json" for name in ("small_01","main_30","infeasible_01")]
    else:
        cases += sorted((ROOT/"data/large").glob("*.json"))
    config = dict(quick=quick, time_limit=time_limit, threads=1, exact_seed=1, relative_gap=0,
                  absolute_gap=0, repetitions=1 if quick else 5, large_repetitions=1,
                  max_repair_iterations=50, max_local_search_iterations=50, starts=1,
                  instances=[p.relative_to(ROOT).as_posix() for p in cases],
                  input_hashes={p.relative_to(ROOT).as_posix(): input_digest(load_instance(p)) for p in cases})
    pending = prepare_resume(output, cases, config)
    try:
        for path, instance, repeat, method, file in pending:
            ident = instance["instance_id"]
            try:
                if method=="exact":
                    result = solve_exact(instance,time_limit=time_limit,log_path=output/"logs"/f"{ident}_{repeat}.log")
                else:
                    result = solve_heuristic(instance,greedy_only=method=="greedy",
                                             max_repair_iterations=config["max_repair_iterations"],
                                             max_local_search_iterations=config["max_local_search_iterations"])
            except (ValueError, RuntimeError, OSError, pulp.PulpError) as error:
                requirements = zone_requirements(instance)
                for zone in requirements.values():
                    zone.update(covered_users=None, achieved_ratio=None, coverage_percent=None,
                                fairness_satisfied=None)
                result = dict(instance_id=ident, status="error_or_unknown", error=str(error),
                              objective=None, has_feasible_solution=False, coverage_percent=None,
                              total_seconds=None, selected_ap_ids=[], zones=requirements,
                              is_proven_optimal=False, best_bound=None)
                print(f"{ident} {method}: {error}", flush=True)
            if result["has_feasible_solution"]:
                verified = evaluate_solution(instance,result["selected_ap_ids"])
                if not verified["feasible"] or verified["covered_users"]!=result["objective"]:
                    raise RuntimeError(f"Failed independent validation: {ident}, {method}")
            result.update(input_file=path.relative_to(ROOT).as_posix(),input_sha256=input_digest(instance),
                          dataset_seed=instance.get("seed"), repetition_id=repeat, algorithm=method,
                          algorithm_seed=1 if method=="exact" else None)
            atomic_json(file,result)
            print(ident, repeat, method, result["status"], result["objective"], flush=True)
            if method == METHODS[-1] and repeat == (config["large_repetitions"] if path.parent.name == "large" else config["repetitions"]):
                summarize(output, cases, config)
    finally:
        rows = summarize(output, cases, config)
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick",action="store_true")
    mode.add_argument("--all",action="store_true")
    mode.add_argument("--summarize-only",action="store_true",help="Rebuild summaries from saved raw results without optimization")
    parser.add_argument("--time-limit",type=float,default=60)
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    output = args.output_dir or (ROOT / "outputs" / "quick" if args.quick else ROOT / "results" / "final")
    try:
        rows = summarize_saved(output) if args.summarize_only else run(output,args.quick,args.time_limit)
    except ValueError as error:
        parser.error(str(error))
    raise SystemExit(int(any(r.get(f"{method}_failed_repetitions", 0) or r.get(f"{method}_missing_repetitions", 0)
                             for r in rows for method in METHODS)))
