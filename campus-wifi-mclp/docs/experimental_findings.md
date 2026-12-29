# Experimental findings

## Design and environment

The final study uses the seven source instances and seven sensitivity configurations from Assignment 2, plus nine larger cross-zone datasets. Demand and candidate counts range from 6 and 4 to 1000 and 400. The new datasets use seeds 201 through 203 (300 points, 120 candidates), 301 through 303 (600, 240), and 401 through 403 (1000, 400). Their respective budgets are 18, 36 and 60, with a 40 m radius and minimum zone coverage ratios of 50%, 60% and 82%. Campus height increases with instance size, preserving approximately constant spatial density while retaining cross-zone coverage. Each large instance has 32 to 109 cross-zone candidates. All generated large instances have verified feasible placements.

The experiments used Windows 11, Python 3.14.10, PuLP 4.2.0, orloge 1.0.0, cbcbox 2.929 and Matplotlib 3.10.9. The installed CBC version reports Devel (unstable). The recorded processor identifier is Intel64 Family 6 Model 165 Stepping 2, with 12 logical CPUs. CBC used one thread, seed 1, a 60-second limit and zero absolute and relative gap targets. FA-GLS used one deterministic start and 50-swap limits for each of its repair and local-search stages. Greedy-only performed construction without repair or local search.

The 14 existing configurations each received five repetitions per method; the nine new large cases each received one. There were 79 runs of each method, totaling 237. The experiment was serial. End-to-end computation includes coverage preprocessing, model construction or heuristic search, and solution verification. File loading, result writing and plotting are excluded. The comparison uses median time for repeated runs and the measured time for single runs.

## Solution quality

CBC proved the optimum for 22 configurations and proved infeasibility for the remaining fixture. There were 74 proven-optimal and five proven-infeasible exact runs. No primary run reached the time limit. Both greedy and FA-GLS found feasible solutions for 22/23 configurations (95.65%), or all 22 configurations known to be feasible. In per-run terms, both had 74/79 feasible outcomes. The infeasible fixture was correctly reported as no_feasible_solution_found by both heuristics. Only CBC's proof establishes infeasibility.

Across the 22 eligible configurations, FA-GLS achieved an average deviation from the proven optimum of 0.986% and a maximum of 3.232% on cross_zone_600_seed_301. It matched 11 proven optima. Each instance configuration receives equal weight in these averages, including the sensitivity variants and all nine dataset seeds. Repeated runtime measurements do not receive extra weight. All 13 previously reported optima and the infeasible fixture were reproduced.

Per-instance objectives and gaps are in the [comparison summary](../results/final/comparison_summary.csv).

## Runtime and scalability

CBC completed even the largest cases within the time limit. For the five original feasible baselines, median CBC runtimes range from 0.030 to 0.044 s, whereas FA-GLS takes approximately 0.00026 to 0.00686 s. The cross-zone 150-point configuration takes 1.479 s with CBC and 0.0152 s with FA-GLS (97.2 times faster on this test). At size 300, FA-GLS takes 0.077 to 0.184 s and CBC takes 0.205 to 7.523 s. At size 600, FA-GLS takes 0.570 to 0.663 s and CBC takes 3.064 to 6.898 s. At size 1000, FA-GLS takes 2.271 to 2.953 s and CBC takes 1.626 to 8.901 s. Thus the observed speedup is instance-dependent. On seed 401, CBC takes 1.626 s while FA-GLS takes 2.953 s. Exact runtime is not monotonic with input size because branch-and-cut effort also depends on the combinatorial structure. Large-case times are single measurements.

## Algorithm stages

Local search increased objective on 11 feasible configurations, including all nine large instances. The largest absolute increase was 261 covered users for cross_zone_1000_seed_402 (7180 to 7441). The cross-zone 150-point instance improved from 923 to 936 without sacrificing feasibility. Every primary feasible configuration was feasible directly after construction, so repair did not produce an observed recovery in the main suite. Repair could not make the two-AP infeasible fixture feasible. A separate handcrafted regression test demonstrates successful repair of a greedy failure with one accepted swap. Feasible local-search outcomes never decreased coverage.

## Sensitivity and fairness

For main_30, both CBC and FA-GLS cover 193, 213 and 231 users under budgets 4, 5 and 6. The 40 m and 60 m radii attain 213 users; at 80 m coverage increases to 235. Reducing the library minimum from 60% to 40% leaves total coverage at 213, whereas increasing it to 80% reduces coverage to 193. These examples illustrate the effect of resource and fairness restrictions under otherwise identical inputs.

For cross_zone_150, the exact objective falls from 1086 without zone requirements to 964 with them, a decrease of 122 users (11.23% of the unconstrained optimum). FA-GLS achieves 1081 and 936 respectively. Under fairness requirements, CBC covers 449/665 classroom users, 286/433 library users and 229/278 common-area users. FA-GLS covers 393/665, 309/433 and 234/278, meeting every regional threshold. The comparison uses identical demands, candidates, radius and budget, but the minimum coverage requirements differ by design.

## Limitations and further work

The data are synthetic and the radius model abstracts from indoor propagation, obstacles and interference. Larger examples retain regular stratification and remain tractable for CBC. Primary experiments contain no time-limited results, so comparisons with time-limited incumbents are supported by separate diagnostics and automated status tests. A 0.3 s diagnostic run on cross_zone_1000_seed_402 returned a feasible incumbent of 7488, upper bound 7607.9939 and certified relative gap 1.5772%; a 0.001 s run returned no incumbent and no bound. These diagnostics are excluded from the primary statistics. A one-for-one neighborhood can miss improvements requiring several simultaneous moves. Further studies could investigate less regular spatial distributions, more demanding thresholds, larger budgets, broader swap neighborhoods or controlled restarts. The results support the usefulness of FA-GLS for the evaluated examples while the exact method supplies certificates and sometimes achieves lower runtimes.

See the [saved runs and summaries](../results/final/) and [independent verification notes](result_verification.txt).
The time-limit runs are available [with an incumbent](../results/time_limit_with_incumbent.json)
and [without an incumbent](../results/time_limit_without_incumbent.json).
