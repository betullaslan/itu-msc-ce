import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_data import BASELINES, CROSS_ZONE_ID, ROOT
from solve_exact import input_digest, print_summary
from campus_wifi.exact_solver import solve_exact
from campus_wifi.instances import clone_scenario, load_instance, write_json

NO_ZONE_MINIMUMS_ID = f"{CROSS_ZONE_ID}_no_zone_minimums"
VARIATIONS = (
    ("budget", "budget_4", {"p": 4}),
    ("budget", "budget_6", {"p": 6}),
    ("radius", "radius_40m", {"radius": 40.0}),
    ("radius", "radius_80m", {"radius": 80.0}),
    ("library_fairness", "library_min_40pct", {"tau": {"B": 0.4}}),
    ("library_fairness", "library_min_80pct", {"tau": {"B": 0.8}}),
)
RUN_COLUMNS = (
    "instance_id", "baseline_id", "experiment", "seed", "demand_count", "candidate_count",
    "zone_count", "total_users", "p", "radius", "status", "solver_status", "is_proven_optimal",
    "has_feasible_solution", "objective", "optimal_objective", "coverage_percent",
    "selected_ap_count", "selected_ap_ids", "elapsed_seconds", "solver_seconds", "best_bound",
    "solver", "solver_api", "solver_version", "python_version", "pulp_version",
)
ZONE_COLUMNS = (
    "required_ratio", "required_minimum_users", "covered_users", "total_users",
    "achieved_ratio", "fairness_satisfied",
)


def _scenario_case(data_dir, group, instance):
    path = data_dir / "scenarios" / f"{instance['instance_id']}.json"
    if not path.exists() or input_digest(load_instance(path)) != input_digest(instance):
        write_json(path, instance)
    return group, instance, path


def run_experiments(data_dir, output_dir, *, time_limit, threads=1, sensitivity=True):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    cases = []
    for instance_id in (*BASELINES, "infeasible_01"):
        path = data_dir / f"{instance_id}.json"
        instance = load_instance(path)
        if instance["instance_id"] != instance_id:
            raise ValueError(f"{path} has unexpected instance ID {instance['instance_id']}")
        cases.append(("baseline" if instance_id in BASELINES else "infeasible_fixture", instance, path))

    if sensitivity:
        baseline = next(instance for _, instance, _ in cases if instance["instance_id"] == "main_30")
        for group, suffix, overrides in VARIATIONS:
            scenario = clone_scenario(baseline, f"main_30_{suffix}", **overrides)
            cases.append(_scenario_case(data_dir, group, scenario))

        cross_zone_path = data_dir / f"{CROSS_ZONE_ID}.json"
        cross_zone = load_instance(cross_zone_path)
        if cross_zone["instance_id"] != CROSS_ZONE_ID:
            raise ValueError(f"{cross_zone_path} has unexpected instance ID {cross_zone['instance_id']}")
        cases.append(("cross_zone", cross_zone, cross_zone_path))
        without_minimums = clone_scenario(
            cross_zone, NO_ZONE_MINIMUMS_ID,
            tau={zone["id"]: 0 for zone in cross_zone["zones"]},
        )
        cases.append(_scenario_case(data_dir, "cross_zone_no_minimums", without_minimums))

    output_dir.mkdir(parents=True, exist_ok=True)
    details = output_dir / "details"
    summary = output_dir / "summary.csv"
    rows = []
    with TemporaryDirectory(prefix=".pending-", dir=output_dir) as temporary_dir:
        pending = Path(temporary_dir)
        for group, instance, path in cases:
            result = solve_exact(instance, time_limit=time_limit, threads=threads)
            result.update(experiment=group, input_sha256=input_digest(instance))
            filename = f"{result['instance_id']}.json"
            write_json(pending / filename, result)
            print_summary(result)
            row = {key: result[key] for key in RUN_COLUMNS}
            row["selected_ap_ids"] = " ".join(result["selected_ap_ids"])
            row.update(result["solver_config"])
            try:
                input_path = Path(os.path.relpath(path, output_dir))
            except ValueError:
                input_path = path
            row.update(input_sha256=result["input_sha256"], input_file=input_path.as_posix(),
                       result_file=(Path("details") / filename).as_posix())
            for zone_id, zone in result["zones"].items():
                row.update({f"{zone_id}_{key}": zone[key] for key in ZONE_COLUMNS})
            rows.append(row)

        columns = list(dict.fromkeys(key for row in rows for key in row))
        pending_summary = pending / "summary.csv"
        with pending_summary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

        details.mkdir(exist_ok=True)
        for result_path in pending.glob("*.json"):
            result_path.replace(details / result_path.name)
        if not sensitivity:
            full_only = [CROSS_ZONE_ID, NO_ZONE_MINIMUMS_ID] + [
                f"main_30_{suffix}" for _, suffix, _ in VARIATIONS
            ]
            for instance_id in full_only:
                (details / f"{instance_id}.json").unlink(missing_ok=True)
        pending_summary.replace(summary)
    print(f"Saved {len(rows)} runs to {summary}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run baseline, sensitivity, and cross-zone experiments.")
    parser.add_argument("--all", required=True, action="store_true", help="run the full experiment suite")
    parser.add_argument("--baseline-only", action="store_true", help="run the original baselines and infeasible case only")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "baseline")
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    try:
        rows = run_experiments(args.data_dir, args.output_dir, time_limit=args.time_limit,
                               threads=args.threads, sensitivity=not args.baseline_only)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    return int(any(row["status"] == "error_or_unknown" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
