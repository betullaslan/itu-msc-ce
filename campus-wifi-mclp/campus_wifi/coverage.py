from math import hypot


def build_coverage(instance):
    return {
        point["id"]: frozenset(
            ap["id"] for ap in instance["candidate_aps"]
            if hypot(point["x"] - ap["x"], point["y"] - ap["y"]) <= instance["radius"]
        )
        for point in instance["demand_points"]
    }
