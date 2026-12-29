from collections import Counter
from fractions import Fraction
from math import ceil

from .coverage import build_coverage


def required_users(ratio, total):
    return ceil(Fraction(str(ratio)) * total)


def zone_requirements(instance):
    totals = Counter()
    for point in instance["demand_points"]:
        totals[point["zone_id"]] += point["users"]
    return {
        zone["id"]: {
            "total_users": totals[zone["id"]],
            "required_ratio": zone["tau"],
            "required_minimum_users": required_users(zone["tau"], totals[zone["id"]]),
        }
        for zone in instance["zones"]
    }


def evaluate_solution(instance, selected_ap_ids, *, coverage=None):
    candidates = {ap["id"]: ap for ap in instance["candidate_aps"]}
    selected = set()
    for ap_id in selected_ap_ids:
        if not isinstance(ap_id, str) or ap_id not in candidates:
            raise ValueError(f"unknown AP ID: {ap_id!r}")
        if ap_id in selected:
            raise ValueError(f"duplicate AP ID: {ap_id}")
        selected.add(ap_id)
    if coverage is None:
        coverage = build_coverage(instance)
    covered_ids = []
    covered_by_zone = Counter()
    for point in instance["demand_points"]:
        if not selected.isdisjoint(coverage[point["id"]]):
            covered_ids.append(point["id"])
            covered_by_zone[point["zone_id"]] += point["users"]
    zones = zone_requirements(instance)
    for zone_id, zone in zones.items():
        covered = covered_by_zone[zone_id]
        ratio = covered / zone["total_users"]
        zone.update(covered_users=covered, achieved_ratio=ratio,
                    coverage_percent=100 * ratio,
                    fairness_satisfied=covered >= zone["required_minimum_users"])
    covered_users = sum(covered_by_zone.values())
    total_users = sum(zone["total_users"] for zone in zones.values())
    budget_satisfied = len(selected) <= instance["p"]
    selected_ids = [ap_id for ap_id in candidates if ap_id in selected]
    return {
        "selected_ap_ids": selected_ids,
        "selected_aps": [candidates[ap_id] for ap_id in selected_ids],
        "selected_ap_count": len(selected),
        "covered_demand_ids": covered_ids,
        "covered_users": covered_users,
        "total_users": total_users,
        "coverage_percent": 100 * covered_users / total_users,
        "zones": zones,
        "budget_satisfied": budget_satisfied,
        "feasible": budget_satisfied and all(zone["fairness_satisfied"] for zone in zones.values()),
    }
