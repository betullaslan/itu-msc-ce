"""Deterministic larger cross-zone campus instances."""
from math import ceil
from random import Random
from pathlib import Path

from campus_wifi.instances import validate_instance, write_json
from campus_wifi.coverage import build_coverage
from campus_wifi.evaluation import zone_requirements

DESIGN = [(n, m, seed) for n, m, seeds in
          [(300, 120, range(201, 204)), (600, 240, range(301, 304)),
           (1000, 400, range(401, 404))] for seed in seeds]


def make_large(n, m, seed):
    rng = Random(seed)
    height = 160 * n / 150
    zones, demands, aps = [], [], []
    for index, (zone, name, tau, weights) in enumerate(
            [("A", "classrooms", .5, (9, 18)), ("B", "library", .6, (5, 12)),
             ("C", "common_areas", .82, (3, 8))]):
        offset = index * 126
        zones.append(dict(id=zone, name=name, tau=tau, bounds=[offset, 0, offset+120, height]))
        count = n // 3 + (index < n % 3)
        candidates = m // 3 + (index < m % 3)
        rows = ceil(count / 10)
        for k in range(count):
            column, row = (k // 2) % 5, k // 10
            demands.append(dict(id=f"D{len(demands)+1:04}", zone_id=zone,
                                x=offset+24*column+rng.uniform(1,23),
                                y=(row+rng.uniform(.05,.95))*height/rows,
                                users=rng.randint(*weights)))
        rows = ceil(candidates/5)
        for k in range(candidates):
            aps.append(dict(id=f"AP{len(aps)+1:04}", x=offset+8+26*(k%5)+rng.uniform(-4,4),
                            y=(k//5+.5)*height/rows+rng.uniform(-5,5)))
    return validate_instance(dict(instance_id=f"cross_zone_{n}_seed_{seed}", seed=seed,
                                  coordinate_unit="m", p=round(.15*m), radius=40,
                                  zones=zones, demand_points=demands, candidate_aps=aps,
                                  counts=dict(demand_points=n,candidate_aps=m,zones=3)))


def characteristics(instance):
    by_ap = {a["id"]: set() for a in instance["candidate_aps"]}
    coverage = build_coverage(instance)
    for point in instance["demand_points"]:
        for ap in coverage[point["id"]]:
            by_ap[ap].add(point["zone_id"])
    zones = zone_requirements(instance)
    return dict(instance_id=instance["instance_id"], dataset_seed=instance.get("seed"),
                demand_count=len(instance["demand_points"]), candidate_count=len(by_ap),
                zone_count=len(zones), total_users=sum(z["total_users"] for z in zones.values()),
                ap_budget=instance["p"], coverage_radius=instance["radius"],
                cross_zone_candidates=sum(len(z)>1 for z in by_ap.values()), zones=zones)


def generate_large(directory):
    for n, m, seed in DESIGN:
        instance = make_large(n, m, seed)
        write_json(Path(directory)/f"{instance['instance_id']}.json", instance)


if __name__ == "__main__":
    generate_large(Path(__file__).resolve().parent / "data" / "large")
