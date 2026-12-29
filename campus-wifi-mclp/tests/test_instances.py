from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from generate_data import BASELINES, generate_all, make_baseline
from campus_wifi.evaluation import evaluate_solution, zone_requirements
from campus_wifi.instances import clone_scenario, load_instance, validate_instance

DATA = Path(__file__).resolve().parents[1] / "data"


def test_main_30_matches_assignment_1():
    instance = load_instance(DATA / "main_30.json")
    assert len(instance["demand_points"]) == 30
    assert len(instance["candidate_aps"]) == 15
    assert Counter(point["zone_id"] for point in instance["demand_points"]) == {"A": 12, "B": 10, "C": 8}
    zones = zone_requirements(instance)
    assert [zone["total_users"] for zone in zones.values()] == [140, 100, 60]
    assert [zone["required_ratio"] for zone in zones.values()] == [0.5, 0.6, 0.4]
    assert [zone["required_minimum_users"] for zone in zones.values()] == [70, 60, 24]
    assert sum(zone["total_users"] for zone in zones.values()) == 300


@pytest.mark.parametrize(("path", "value", "message"), [
    (("demand_points", 0, "users"), 0, "positive integer"),
    (("demand_points", 0, "users"), True, "positive integer"),
    (("demand_points", 0, "users"), 3.5, "positive integer"),
    (("demand_points", 0, "id"), "D002", "duplicate"),
    (("candidate_aps", 1, "id"), "AP001", "duplicate"),
    (("zones", 0, "id"), "B", "duplicate"),
    (("demand_points", 0, "zone_id"), "Z", "unknown zone"),
    (("demand_points", 0, "x"), 200, "outside"),
    (("candidate_aps", 0, "x"), float("inf"), "invalid coordinates"),
    (("zones", 0, "tau"), 1.01, "invalid tau"),
    (("zones", 0, "bounds"), [0, 0, 240, 150], "overlap"),
    (("p",), 16, "p must"),
    (("radius",), 0, "radius must"),
    (("counts", "zones"), 4, "counts metadata"),
])
def test_validation_rejects_invalid_fields(path, value, message):
    instance = make_baseline("main_30")
    parent = instance
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_instance(instance)


def test_empty_zone_is_invalid():
    instance = make_baseline("main_30")
    instance["demand_points"] = [point for point in instance["demand_points"] if point["zone_id"] != "C"]
    with pytest.raises(ValueError, match="each zone must contain demand"):
        validate_instance(instance)


@pytest.mark.parametrize("invalid_json", ['{"p": 1, "p": 2}', '{"p": NaN}', '{"p":'])
def test_load_invalid_json(tmp_path, invalid_json):
    path = tmp_path / "bad.json"
    path.write_text(invalid_json, encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        load_instance(path)


def test_reproducibility_and_anchor_feasibility(tmp_path):
    generated = tmp_path / "generated"
    generate_all(generated)
    for instance_id in (*BASELINES, "infeasible_01"):
        name = f"{instance_id}.json"
        assert (generated / name).read_bytes() == (DATA / name).read_bytes()
    for instance_id in BASELINES:
        instance = load_instance(generated / f"{instance_id}.json")
        anchors = [ap["id"] for ap in instance["candidate_aps"] if ap["is_anchor"]]
        result = evaluate_solution(instance, anchors)
        assert len(anchors) == 3
        assert result["feasible"]
        assert result["covered_users"] < result["total_users"]


def test_clone_changes_only_requested_setting():
    original = make_baseline("main_30")
    copy = deepcopy(original)
    scenario = clone_scenario(original, "library_test", tau={"B": 0.8})
    assert original == copy
    assert scenario.pop("baseline_id") == original["instance_id"]
    scenario["instance_id"] = original["instance_id"]
    scenario["zones"][1]["tau"] = 0.6
    assert scenario == original
