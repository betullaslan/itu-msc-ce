from time import perf_counter

from .coverage import build_coverage
from .evaluation import evaluate_solution, zone_requirements
from .instances import validate_instance

EPS = 1e-12


class PlacementSearch:
    """Evaluate additions and swaps using precomputed coverage sets."""

    def __init__(self, instance, coverage):
        self.instance = instance
        self.ids = sorted(ap["id"] for ap in instance["candidate_aps"])
        self.reaches = {ap: set() for ap in self.ids}
        for demand, aps in coverage.items():
            for ap in aps:
                self.reaches[ap].add(demand)
        self.points = {p["id"]: p for p in instance["demand_points"]}
        self.minimum = {z: v["required_minimum_users"]
                        for z, v in zone_requirements(instance).items()}

    def totals(self, covered):
        totals = dict.fromkeys(self.minimum, 0)
        for demand in covered:
            point = self.points[demand]
            totals[point["zone_id"]] += point["users"]
        return totals

    def score(self, covered):
        return self.score_totals(self.totals(covered))

    def score_totals(self, totals):
        deficit = sum(max(0, minimum - totals[z]) / max(1, minimum)
                      for z, minimum in self.minimum.items())
        return deficit, sum(totals.values())

    def covered(self, selected):
        return set().union(*(self.reaches[ap] for ap in selected))

    def greedy(self):
        selected = set()
        covered = set()
        for _ in range(self.instance["p"]):
            deficit, objective = self.score(covered)
            best = None
            for ap in self.ids:
                if ap in selected:
                    continue
                new = covered | self.reaches[ap]
                d, value = self.score(new)
                gain = deficit - d
                if value <= objective and gain <= EPS:
                    continue
                key = (round(gain, 12) if deficit > EPS else 0, value)
                if best is None or key > best[0]:
                    best = key, ap, new
            if best is None:
                break
            _, ap, covered = best
            selected.add(ap)
        return selected

    def improve(self, selected, limit, repair):
        selected = set(selected)
        iterations = 0
        for _ in range(limit):
            deficit, objective = self.score(self.covered(selected))
            if repair and deficit <= EPS:
                break
            best = None
            for removed in sorted(selected):
                remaining = self.covered(selected - {removed})
                totals = self.totals(remaining)
                for added in self.ids:
                    if added in selected:
                        continue
                    gain = self.totals(self.reaches[added] - remaining)
                    d, value = self.score_totals({z: totals[z] + gain[z] for z in totals})
                    if repair:
                        if d >= deficit - EPS:
                            continue
                        key = (-round(d, 12), value)
                    else:
                        if d > EPS or value <= objective:
                            continue
                        key = (value,)
                    if best is None or key > best[0]:
                        best = key, removed, added
            if best is None:
                return selected, iterations, "no_improving_swap"
            _, removed, added = best
            selected.remove(removed)
            selected.add(added)
            iterations += 1
        return selected, iterations, "iteration_limit" if iterations == limit else "feasible"


def solve_heuristic(instance, *, max_repair_iterations=50,
                    max_local_search_iterations=50, greedy_only=False):
    start = perf_counter()
    validate_instance(instance)
    for limit in (max_repair_iterations, max_local_search_iterations):
        if type(limit) is not int or limit < 0:
            raise ValueError("iteration limits must be nonnegative integers")
    coverage = build_coverage(instance)
    search = PlacementSearch(instance, coverage)
    preprocessed = perf_counter()
    selected = search.greedy()
    initial_deficit, initial_objective = search.score(search.covered(selected))
    greedy_end = perf_counter()
    repair_iterations = local_iterations = 0
    reason = "greedy_complete"
    if not greedy_only and initial_deficit > EPS:
        selected, repair_iterations, reason = search.improve(selected, max_repair_iterations, True)
    repaired_deficit, repaired_objective = search.score(search.covered(selected))
    repair_end = perf_counter()
    if not greedy_only and repaired_deficit <= EPS:
        selected, local_iterations, reason = search.improve(selected, max_local_search_iterations, False)
    local_end = perf_counter()
    deficit, objective = search.score(search.covered(selected))
    result = evaluate_solution(instance, sorted(selected))
    if result["covered_users"] != objective or result["feasible"] != (deficit <= EPS):
        raise RuntimeError("Independent verification failed")
    feasible = result["feasible"]
    result.update(
        instance_id=instance["instance_id"], algorithm="greedy" if greedy_only else "FA-GLS",
        algorithm_config={"greedy_only": greedy_only, "max_repair_iterations": max_repair_iterations,
                          "max_local_search_iterations": max_local_search_iterations, "starts": 1},
        algorithm_seed=None, status="feasible" if feasible else "no_feasible_solution_found",
        has_feasible_solution=feasible, objective=objective if feasible else None,
        remaining_fairness_deficit=deficit, greedy_initial_objective=initial_objective,
        greedy_initial_feasible=initial_deficit <= EPS, initial_fairness_deficit=initial_deficit,
        objective_after_repair=repaired_objective, feasible_after_repair=repaired_deficit <= EPS,
        deficit_after_repair=repaired_deficit, objective_after_local_search=objective,
        repair_iterations=repair_iterations, local_search_iterations=local_iterations,
        accepted_improvements=repair_iterations + local_iterations, starts=1, termination_reason=reason,
        coverage_preprocessing_seconds=preprocessed - start, greedy_seconds=greedy_end - preprocessed,
        repair_seconds=repair_end - greedy_end, local_search_seconds=local_end - repair_end,
        verification_seconds=perf_counter() - local_end, total_seconds=perf_counter() - start,
        is_proven_optimal=False, best_bound=None,
    )
    return result
