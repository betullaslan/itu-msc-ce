import argparse
from pathlib import Path
from random import Random

from campus_wifi.evaluation import required_users
from campus_wifi.instances import clone_scenario, validate_instance, write_json

ROOT = Path(__file__).resolve().parent
CROSS_ZONE_ID = "cross_zone_150"
BASELINES = {
    "small_01": (101, (2, 2, 2), (2, 1, 1), 3),
    "small_02": (102, (5, 5, 5), (3, 3, 2), 3),
    "main_30": (103, (12, 10, 8), (5, 5, 5), 5),
    "medium_01": (104, (24, 20, 16), (10, 8, 7), 7),
    "medium_02": (105, (40, 33, 27), (16, 13, 11), 9),
}
ZONE_SPECS = (("A", "classrooms", 0.5), ("B", "library", 0.6), ("C", "common_areas", 0.4))
CENTERS = ((40, 40), (140, 40), (42, 122), (140, 122))


def _weights(rng, count, total):
    weights = [1] * count
    for _ in range(total - count):
        weights[rng.randrange(count)] += 1
    return weights


def make_baseline(instance_id):
    seed, demand_counts, ap_counts, budget = BASELINES[instance_id]
    rng = Random(seed)
    totals = (140, 100, 60) if instance_id == "main_30" else tuple(
        count * rng.randint(8, 13) for count in demand_counts
    )
    zones, demands, aps = [], [], []
    for index, ((zone_id, name, tau), count, ap_count, total) in enumerate(
        zip(ZONE_SPECS, demand_counts, ap_counts, totals, strict=True)
    ):
        offset = 220 * index
        zones.append({"id": zone_id, "name": name, "tau": tau,
                      "bounds": [offset, 0, offset + 180, 150]})

        core_count = count // 2
        core_total = required_users(tau + 0.04, total)
        weights = _weights(rng, core_count, core_total) + _weights(
            rng, count - core_count, total - core_total
        )
        for number, users in enumerate(weights):
            cluster = 0 if number < core_count else 1 + (number - core_count) % 3
            x, y = CENTERS[cluster]
            demands.append({"id": f"D{len(demands) + 1:03d}", "zone_id": zone_id,
                            "x": offset + x + rng.randint(-17, 17),
                            "y": y + rng.randint(-17, 17), "users": users})

        locations = list(CENTERS[:ap_count])
        while len(locations) < ap_count:
            location = (rng.randint(15, 165), rng.randint(15, 135))
            if location not in locations:
                locations.append(location)
        for number, (x, y) in enumerate(locations):
            aps.append({"id": f"AP{len(aps) + 1:03d}", "x": offset + x, "y": y,
                        "is_anchor": number == 0})

    return validate_instance({
        "instance_id": instance_id, "seed": seed, "coordinate_unit": "m",
        "p": budget, "radius": 60.0, "zones": zones, "demand_points": demands,
        "candidate_aps": aps,
        "counts": {"demand_points": len(demands), "candidate_aps": len(aps), "zones": len(zones)},
    })


def make_cross_zone_instance():
    seed = 106
    rng = Random(seed)
    zones, demands, aps = [], [], []
    zone_specs = (
        ("A", "classrooms", 0.50, (9, 18)),
        ("B", "library", 0.60, (5, 12)),
        ("C", "common_areas", 0.82, (3, 8)),
    )
    for index, (zone_id, name, tau, weight_range) in enumerate(zone_specs):
        offset = 126 * index
        zones.append({"id": zone_id, "name": name, "tau": tau,
                      "bounds": [offset, 0, offset + 120, 160]})
        for column in range(5):
            for row in range(5):
                for _ in range(2):
                    demands.append({
                        "id": f"D{len(demands) + 1:03d}", "zone_id": zone_id,
                        "x": offset + 24 * column + rng.randint(1, 23),
                        "y": 32 * row + rng.randint(1, 31), "users": rng.randint(*weight_range),
                    })
        for x in (8, 34, 60, 86, 112):
            for y in (18, 58, 98, 138):
                aps.append({"id": f"AP{len(aps) + 1:03d}", "x": offset + x + rng.randint(-4, 4),
                            "y": y + rng.randint(-5, 5)})

    return validate_instance({
        "instance_id": CROSS_ZONE_ID, "seed": seed, "coordinate_unit": "m",
        "p": 9, "radius": 40.0, "zones": zones, "demand_points": demands, "candidate_aps": aps,
        "counts": {"demand_points": len(demands), "candidate_aps": len(aps), "zones": len(zones)},
    })


def generate_all(directory):
    instances = [make_baseline(instance_id) for instance_id in BASELINES]
    instances.append(clone_scenario(instances[0], "infeasible_01", p=2))
    instances.append(make_cross_zone_instance())
    for instance in instances:
        write_json(Path(directory) / f"{instance['instance_id']}.json", instance)
    return instances


def main():
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic campus instances.")
    parser.add_argument("--all", required=True, action="store_true", help="generate the seven source instances")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    instances = generate_all(args.data_dir)
    print(f"Saved {len(instances)} instances to {args.data_dir}")


if __name__ == "__main__":
    main()
