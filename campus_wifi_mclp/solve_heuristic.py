import argparse
from pathlib import Path

from campus_wifi.heuristic_solver import solve_heuristic
from campus_wifi.instances import load_instance, write_json


def main():
    parser = argparse.ArgumentParser(description="Solve campus Wi-Fi placement using FA-GLS.")
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--max-repair-iterations", type=int, default=50)
    parser.add_argument("--max-local-search-iterations", type=int, default=50)
    parser.add_argument("--greedy-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = solve_heuristic(load_instance(args.instance),
                             max_repair_iterations=args.max_repair_iterations,
                             max_local_search_iterations=args.max_local_search_iterations,
                             greedy_only=args.greedy_only)
    if args.output:
        write_json(args.output, result)
    print(f"{result['instance_id']} | {result['algorithm']} | {result['status']}")
    print(f"Covered users: {result['covered_users']} ({result['coverage_percent']:.2f}%)")
    print(f"Selected APs: {', '.join(result['selected_ap_ids'])}")
    for zone, stats in result["zones"].items():
        print(f"{zone}: {stats['coverage_percent']:.2f}% (required {100*stats['required_ratio']:.2f}%)")
    print(f"Runtime: {result['total_seconds']:.6f} s")


if __name__ == "__main__":
    main()
