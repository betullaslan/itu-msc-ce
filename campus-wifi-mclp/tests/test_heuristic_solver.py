from pathlib import Path
from itertools import combinations

import pytest

from campus_wifi.coverage import build_coverage
from campus_wifi.evaluation import evaluate_solution
from campus_wifi.heuristic_solver import PlacementSearch, solve_heuristic
from campus_wifi.exact_solver import certified_gap
from campus_wifi.instances import load_instance
from generate_large import make_large, DESIGN
from test_exact_solver import brute_force

DATA=Path(__file__).resolve().parents[1]/"data"


@pytest.mark.parametrize("path", sorted(DATA.glob("*.json"))+sorted((DATA/"scenarios").glob("*.json")))
def test_verified_results(path):
    instance=load_instance(path)
    result=solve_heuristic(instance)
    independent=evaluate_solution(instance,result["selected_ap_ids"])
    assert len(set(result["selected_ap_ids"]))==result["selected_ap_count"]<=instance["p"]
    assert result["covered_users"]==independent["covered_users"]
    assert result["zones"]==independent["zones"]
    assert result["feasible"]==independent["feasible"]
    assert result["objective"]==(independent["covered_users"] if independent["feasible"] else None)
    if result["feasible_after_repair"]:
        assert result["objective"]>=result["objective_after_repair"]
    assert result["deficit_after_repair"]<=result["initial_fairness_deficit"]+1e-12


@pytest.mark.parametrize("ident,upper",[("small_01",36),("small_02",94),("main_30",213)])
def test_known_bounds(ident,upper):
    instance=load_instance(DATA/f"{ident}.json")
    result=solve_heuristic(instance)
    assert result["feasible"]
    assert result["objective"]<=upper
    if ident.startswith("small"):
        assert result["objective"]<=brute_force(instance)


def test_infeasible_status():
    result=solve_heuristic(load_instance(DATA/"infeasible_01.json"))
    assert result["status"]=="no_feasible_solution_found"
    assert result["objective"] is None
    assert not result["is_proven_optimal"]


def test_deterministic_and_limits():
    instance=load_instance(DATA/"cross_zone_150.json")
    a=solve_heuristic(instance)
    b=solve_heuristic(instance)
    assert a["selected_ap_ids"]==b["selected_ap_ids"]
    assert a["objective"]==b["objective"]
    limited=solve_heuristic(instance,max_repair_iterations=0,max_local_search_iterations=0)
    assert limited["repair_iterations"]==limited["local_search_iterations"]==0
    assert limited["covered_users"]==limited["greedy_initial_objective"]


def fixture():
    return dict(instance_id="fixture",coordinate_unit="m",p=2,radius=1.1,
                zones=[dict(id="A",tau=.5),dict(id="B",tau=1)],
                demand_points=[dict(id="d1",zone_id="A",x=0,y=0,users=10),
                               dict(id="d2",zone_id="A",x=2,y=0,users=9),
                               dict(id="d3",zone_id="B",x=5,y=0,users=2)],
                candidate_aps=[dict(id="a",x=0,y=0),dict(id="b",x=2,y=0),
                               dict(id="c",x=5,y=0),dict(id="d",x=1,y=0),
                               dict(id="e",x=10,y=0)])


def test_fairness_overlap_and_zero_gain():
    instance=fixture()
    search=PlacementSearch(instance,build_coverage(instance))
    assert search.greedy()=={"c","d"}
    assert search.score(search.covered({"a","d"}))[1]==19
    assert solve_heuristic(instance)["objective"]==21
    instance["p"]=5
    assert solve_heuristic(instance)["selected_ap_count"]==2


def test_repair_and_local_search():
    instance=fixture()
    search=PlacementSearch(instance,build_coverage(instance))
    repaired,count,_=search.improve({"a","b"},10,True)
    assert count==1
    assert search.score(search.covered(repaired))[0]==0
    improved,count,_=search.improve({"a","c"},10,False)
    assert improved=={"c","d"} and count==1
    assert search.improve(improved,10,False)[1]==0
    assert search.improve({"a","b"},0,True)[0]=={"a","b"}


@pytest.mark.parametrize("n,m,seed",DESIGN)
def test_large_reproducibility(n,m,seed):
    assert make_large(n,m,seed)==load_instance(DATA/"large"/f"cross_zone_{n}_seed_{seed}.json")


@pytest.mark.parametrize("bound,objective,expected",[(100,90,10),(100,100,0),(None,5,None),(5,6,None),(0,0,0),(10,None,None)])
def test_certified_gap(bound,objective,expected):
    assert certified_gap(bound,objective)==expected
def test_greedy_failure_repaired_by_swap():
    from random import Random
    rng=Random(12)
    instance=dict(instance_id="repair_fixture",coordinate_unit="m",p=3,radius=2.5,
                  zones=[dict(id=z,tau=.65) for z in "ABC"],
                  demand_points=[dict(id=f"d{k}",zone_id="ABC"[k%3],x=rng.randrange(10),
                                      y=rng.randrange(10),users=rng.randint(1,10)) for k in range(12)],
                  candidate_aps=[dict(id=f"a{k}",x=x,y=y) for k,(x,y) in enumerate(
                      rng.sample([(x,y) for x in range(10) for y in range(10)],10))])
    greedy=solve_heuristic(instance,greedy_only=True)
    repaired=solve_heuristic(instance)
    assert not greedy["feasible"]
    assert repaired["feasible"] and repaired["repair_iterations"]==1
    assert repaired["initial_fairness_deficit"]>0
    assert repaired["deficit_after_repair"]==0
    assert repaired["selected_ap_count"]<=instance["p"]
