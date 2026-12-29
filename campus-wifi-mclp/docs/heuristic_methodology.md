# Fairness-Aware Greedy with Local Search (FA-GLS)

## Motivation and model

The method adapts greedy maximum coverage and one-for-one local search to the fairness-constrained MCLP. Inputs are weighted demand points, candidate AP coordinates, coverage radius, zone ratios and installation budget. The output is a set of distinct AP IDs and independently evaluated coverage and feasibility statistics. Coverage is the union of demand sets within the radius of selected APs.

The original objective is the number of uniquely covered users, with a hard budget and hard regional minimums. For each zone g, let L_g = ceil(tau_g W_g), C_g(S) be covered users, and D_g(S) = max(0, L_g - C_g(S)). The normalized total deficit D(S) is the sum of D_g(S)/max(1,L_g). Zero minimums contribute zero. The deficit guides search while the objective remains total covered users.

## Construction

Precompute coverage sets A_j for each candidate. Starting with the empty set, rank additions by normalized deficit reduction while any requirement is unmet. Break ties by marginal newly covered users and then lexicographically by AP ID. Once feasible, rank by marginal coverage alone. Stop at the budget or when all additions have zero gain.

```text
S = empty
while |S| < p:
    evaluate each j outside S using coverage union
    maximize (D(S)-D(S+j), Z(S+j)-Z(S)) if D(S)>0
    otherwise maximize Z(S+j)-Z(S)
    break ties by smallest AP ID
    if no positive gain: break
    S = S+j
```

## Feasibility repair

```text
while D(S)>0 and repair iterations < limit:
    inspect each (a in S, b outside S)
    consider T = S-a+b only if D(T)<D(S)
    minimize D(T), then maximize Z(T), then smallest (a,b)
    if no improving swap: break
    S = T
```

The acceptance tolerance for deficit is 1e-12. Ranking rounds normalized deficit to 12 decimal places for reproducible ties. Repair preserves the cardinality bound but intermediate placements may violate regional requirements. If the final deficit is positive, the algorithm returns no_feasible_solution_found.

## Local search

```text
while S is feasible and local iterations < limit:
    inspect every one-for-one swap T
    retain only feasible T with Z(T)>Z(S)
    select the largest objective, ties by smallest (a,b)
    if no improving swap: break
    S = T
return independent evaluation of S
```

Strict improvement prevents cycles. Greedy-only excludes both repair and local search. The evaluated FA-GLS configuration uses one deterministic start and at most 50 accepted swaps per stage. No random restart is used. Verification recomputes geometric coverage from the AP IDs and checks all constraints. A failed search is reported as an algorithm outcome and does not prove infeasibility.

## Complexity

Let n be demand count, m candidate count, p budget, G zone count, k maximum coverage-set size and T accepted swap iterations plus final neighborhood scans. Coverage preprocessing evaluates nm distances and stores at most nm incidences. Greedy performs at most p scans of m candidates, scoring unions of at most n demand points, with O(pm(n+G)) time. Each neighborhood scan forms a remaining coverage union for each of at most p removals and examines at most p(m-p) swaps. The remaining union costs O(pk), its zone totals O(n+G), and each candidate gain costs O(k+G). Thus a conservative bound is O(T[p(pk+n+G)+p(m-p)(k+G)]). Independent verification costs O(nm) distance checks. Memory is O(nm+n+m+G) in the worst case.

The search may stop at a local optimum or a positive-deficit local minimum. The single-start method provides no global optimality or universal feasibility guarantee. More extensive neighborhoods or controlled independent restarts could improve difficult cases.
