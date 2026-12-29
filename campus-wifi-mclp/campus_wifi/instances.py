import json
import math
from copy import deepcopy
from itertools import combinations
from pathlib import Path


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _records(instance, key):
    rows = instance[key]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{key} must be a nonempty list")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{key} requires nonempty string IDs")
        if row["id"] in ids:
            raise ValueError(f"duplicate {key} ID: {row['id']}")
        ids.add(row["id"])
    return rows


def validate_instance(instance):
    if not isinstance(instance, dict):
        raise ValueError("instance must be a JSON object")
    try:
        zones = _records(instance, "zones")
        demands = _records(instance, "demand_points")
        aps = _records(instance, "candidate_aps")
        if not isinstance(instance["instance_id"], str) or not instance["instance_id"].strip():
            raise ValueError("instance_id must be a nonempty string")
        if instance["coordinate_unit"] != "m":
            raise ValueError("coordinate_unit must be m")
        if "seed" in instance and type(instance["seed"]) is not int:
            raise ValueError("seed must be an integer")
        if type(instance["p"]) is not int or not 1 <= instance["p"] <= len(aps):
            raise ValueError("p must be an integer between 1 and the candidate count")
        if not _number(instance["radius"]) or instance["radius"] <= 0:
            raise ValueError("radius must be finite and positive")
        zone_by_id = {zone["id"]: zone for zone in zones}
        rectangles = []
        for zone in zones:
            if not _number(zone["tau"]) or not 0 <= zone["tau"] <= 1:
                raise ValueError(f"invalid tau for zone {zone['id']}")
            if "bounds" in zone:
                bounds = zone["bounds"]
                if (not isinstance(bounds, list) or len(bounds) != 4
                        or not all(map(_number, bounds))
                        or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
                    raise ValueError(f"invalid bounds for zone {zone['id']}")
                rectangles.append(bounds)
        for a, b in combinations(rectangles, 2):
            if max(a[0], b[0]) <= min(a[2], b[2]) and max(a[1], b[1]) <= min(a[3], b[3]):
                raise ValueError("closed zone rectangles overlap")
        for point in demands + aps:
            if not all(_number(point[axis]) for axis in ("x", "y")):
                raise ValueError(f"non-finite or invalid coordinates for {point['id']}")
        if len({(ap["x"], ap["y"]) for ap in aps}) != len(aps):
            raise ValueError("duplicate candidate coordinates")
        populated_zones = set()
        for point in demands:
            zone_id = point["zone_id"]
            if not isinstance(zone_id, str) or zone_id not in zone_by_id:
                raise ValueError(f"unknown zone for {point['id']}")
            if type(point["users"]) is not int or point["users"] <= 0:
                raise ValueError(f"users must be a positive integer for {point['id']}")
            if "bounds" in zone_by_id[zone_id]:
                x0, y0, x1, y1 = zone_by_id[zone_id]["bounds"]
                if not (x0 <= point["x"] <= x1 and y0 <= point["y"] <= y1):
                    raise ValueError(f"{point['id']} lies outside its zone bounds")
            populated_zones.add(zone_id)
        if populated_zones != zone_by_id.keys():
            raise ValueError("each zone must contain demand")
        if "counts" in instance:
            expected = {"demand_points": len(demands), "candidate_aps": len(aps), "zones": len(zones)}
            counts_metadata = instance["counts"]
            if (not isinstance(counts_metadata, dict) or counts_metadata != expected
                    or any(type(value) is not int for value in counts_metadata.values())):
                raise ValueError("counts metadata does not match instance")
    except KeyError as error:
        raise ValueError(f"missing required field {error.args[0]}") from error
    return instance


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def load_instance(path):
    path = Path(path)
    try:
        return validate_instance(json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_json_object,
            parse_constant=_invalid_json_constant,
        ))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def clone_scenario(instance, instance_id, *, p=None, radius=None, tau=None):
    scenario = deepcopy(instance)
    scenario["instance_id"] = instance_id
    scenario["baseline_id"] = instance["instance_id"]
    if p is not None:
        scenario["p"] = p
    if radius is not None:
        scenario["radius"] = radius
    if tau is not None:
        if tau.keys() - {zone["id"] for zone in scenario["zones"]}:
            raise ValueError("unknown zone in tau override")
        for zone in scenario["zones"]:
            zone["tau"] = tau.get(zone["id"], zone["tau"])
    return validate_instance(scenario)
