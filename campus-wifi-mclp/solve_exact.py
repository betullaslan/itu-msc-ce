import argparse
import hashlib
import json
from pathlib import Path

from campus_wifi.exact_solver import solve_exact
from campus_wifi.instances import load_instance, write_json


def input_digest(instance):
    canonical = json.dumps(instance, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def print_summary(result):
    line = f"{result['instance_id']}: {result['status']}"
    if result["has_feasible_solution"]:
        zones = ", ".join(
            f"{zone_id} {zone['covered_users']}/{zone['total_users']}"
            for zone_id, zone in result["zones"].items()
        )
        line += f", {result['objective']}/{result['total_users']} users, {result['selected_ap_count']} APs, {zones}"
    if result["elapsed_seconds"] is not None:
        line += f", {result['elapsed_seconds']:.3f} s"
    if result.get("error"):
        line += f" ({result['error']})"
    print(line)


def main():
    parser = argparse.ArgumentParser(description="Solve one saved campus instance exactly using CBC.")
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, help="save the result as JSON")
    parser.add_argument("--log", type=Path, help="save the CBC log")
    parser.add_argument("--export-lp", type=Path, help="save the generated model as an LP file")
    args = parser.parse_args()
    try:
        instance = load_instance(args.instance)
        result = solve_exact(instance, time_limit=args.time_limit, threads=args.threads,
                             log_path=args.log, export_lp=args.export_lp)
        result["input_sha256"] = input_digest(instance)
        if args.output is not None:
            write_json(args.output, result)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    print_summary(result)
    return int(result["status"] == "error_or_unknown")


if __name__ == "__main__":
    raise SystemExit(main())
