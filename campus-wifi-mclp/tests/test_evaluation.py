import pytest

from generate_data import make_baseline
from campus_wifi.evaluation import evaluate_solution, required_users
from campus_wifi.instances import clone_scenario


def test_overlapping_coverage_counts_each_demand_only_once():
    instance = make_baseline("small_01")
    first, second = instance["candidate_aps"][:2]
    second.update(x=first["x"] + 1, y=first["y"])
    first_only = evaluate_solution(instance, [first["id"]])
    both = evaluate_solution(instance, [first["id"], second["id"]])
    assert both["covered_demand_ids"] == first_only["covered_demand_ids"]
    assert both["covered_users"] == first_only["covered_users"] > 0


def test_empty_ap_selection_and_classical_mclp():
    instance = make_baseline("small_01")
    empty = evaluate_solution(instance, [])
    assert empty["covered_users"] == 0
    assert empty["budget_satisfied"]
    assert not empty["feasible"]
    assert not any(zone["fairness_satisfied"] for zone in empty["zones"].values())
    classical = clone_scenario(instance, "classical", tau={"A": 0, "B": 0, "C": 0})
    assert evaluate_solution(classical, [])["feasible"]


def test_budget_and_fairness_are_separate_requirements():
    instance = make_baseline("small_01")
    all_aps = evaluate_solution(instance, [ap["id"] for ap in instance["candidate_aps"]])
    assert all(zone["fairness_satisfied"] for zone in all_aps["zones"].values())
    assert not all_aps["budget_satisfied"]
    assert not all_aps["feasible"]
    choice = evaluate_solution(instance, ["AP001", "AP002", "AP003"])
    assert choice["budget_satisfied"]
    assert not choice["zones"]["C"]["fairness_satisfied"]
    assert not choice["feasible"]


@pytest.mark.parametrize("ids", [["missing"], ["AP001", "AP001"]])
def test_invalid_ap_ids(ids):
    with pytest.raises(ValueError, match="AP ID"):
        evaluate_solution(make_baseline("small_01"), ids)


def test_required_minimum_rounds_up_with_float_noise_handling():
    assert required_users(0.6, 11) == 7
    assert required_users(0.14, 50) == 7
    assert required_users(0.5000000000000001, 2) == 2
    assert required_users(1e-20, 100) == 1
