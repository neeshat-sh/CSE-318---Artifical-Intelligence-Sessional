# TSP Experiment Suite — Detailed Design and Review Notes

## 1. Main purpose of the experiment suite

The assignment is not only asking us to implement Greedy Nearest Neighbor and Simulated Annealing (SA). It also asks us to study SA experimentally and justify the configuration used in the final comparison.

Our implementation contains several choices that can change SA behavior:

- initialization strategy,
- neighborhood-generation strategy,
- initial temperature `T0`,
- cooling rate `alpha`,
- minimum temperature,
- iterations per temperature,
- maximum iterations.

The goal of the experiment suite is therefore to choose a **complete, internally consistent SA configuration** and then evaluate that exact configuration on the benchmark set.

The final execution order is:

```text
Experiment 4
Preliminary Random vs Greedy initialization comparison
using baseline numerical parameters and required/default 2-opt
        ↓
Experiment 5
Compare all implemented neighborhood generators
using the preliminary selected initializer
        ↓
Experiment 2
Tune initial temperature T0
using the selected initializer + selected neighborhood
        ↓
Experiment 3
Tune cooling rate alpha
using the same structural choices + selected T0
        ↓
Experiment 6
FINAL initializer validation
random vs greedy again, now using the selected neighborhood, T0 and alpha
        ↓
If the initializer changes, retune T0 and alpha once
for the newly validated initializer
        ↓
Save final SA configuration
        ↓
Experiment 1
Greedy vs final tuned SA on all five benchmarks
```

The assignment's experiment numbers are treated as section labels. They do not have to be executed numerically.

Experiment 6 is an additional **validation experiment**, not a new required assignment section. We added it because the initializer chosen in Experiment 4 was originally tested only with 2-opt. Once Experiment 5 can select another neighborhood such as `mixed`, it is sensible to check that the initializer choice still holds under the final search behavior.

The central principle is:

> **Choose and validate the structural strategies, tune numerical parameters for those strategies, then perform the final benchmark comparison.**

---

# 2. Why we added a neighborhood experiment

Our `sa_strategies.py` does not contain only the required 2-opt neighborhood. We also implemented:

```text
two_opt_neighbor
swap_neighbor
insertion_neighbor
random_neighbor
```

If we wrote these alternative strategies but never evaluated them, they would have little purpose in the experimental part of the assignment.

Therefore the updated experiment suite now explicitly compares them.

We call this additional study:

```text
Experiment 5 — Neighborhood Strategy Comparison
```

It is an extra experiment beyond the four specifically requested sections. It strengthens the report because we can now justify which neighborhood operator is used by the final SA algorithm instead of simply assuming that 2-opt is best.

---

# 3. The four neighborhood methods being compared

## 3.1 Two-opt

`two_opt_neighbor` selects two non-start positions and reverses the segment between them.

Conceptually:

```text
Before:
0 - A - B - C - D - E

Select B ... D

After:
0 - A - D - C - B - E
```

Advantages:

- standard TSP local-search operator,
- can remove poor crossing-like structures in symmetric geometric TSPs,
- changes many positions with one move,
- required by the assignment.

Important ATSP observation:

For an asymmetric problem, reversing a segment also reverses the direction of every internal edge.

For example:

```text
B -> C
```

becomes:

```text
C -> B
```

and those two directed costs may be very different.

Our implementation is still **correct** for ATSP because it recalculates the full cost of the generated tour. However, 2-opt may be a more disruptive neighborhood for an asymmetric instance than for a symmetric one.

---

## 3.2 Swap

`swap_neighbor` selects two non-start cities and exchanges their positions.

Example:

```text
Before:
0 - A - B - C - D - E

Swap B and D

After:
0 - A - D - C - B - E
```

A swap changes the local connections around two positions but does not reverse an entire segment.

That makes it meaningfully different from 2-opt even when a particular small example happens to produce a similar ordering.

---

## 3.3 Insertion

`insertion_neighbor` removes one city and inserts it at another position.

Example:

```text
Before:
0 - A - B - C - D - E

Remove B and insert after D

After:
0 - A - C - D - B - E
```

Insertion changes the placement of one city while preserving the relative order of most of the tour.

This can be attractive for asymmetric problems because it does not reverse every directed edge inside a long segment. It mainly changes the edges near the removed and inserted city positions.

This does **not** mean insertion is guaranteed to be best for ATSP. The experiment is what determines performance on our reference instance.

---

## 3.4 Mixed/random neighborhood

`random_neighbor` randomly chooses one of:

```text
two-opt
swap
insertion
```

for each generated neighbor.

In the experiment output we label this strategy:

```text
mixed
```

instead of `random`, because we already use the word "random" for random initialization.

The mixed operator tests whether combining multiple move types provides useful search diversity.

---

# 4. Why the starting city remains fixed in every neighborhood

The assignment fixes the starting city at city `0`.

All three concrete neighborhood functions sample positions from:

```text
1 ... N-1
```

rather than including index `0`.

Therefore neighborhood generation changes the ordering of the remaining cities but never moves the starting city away from the front of the tour.

This keeps every generated tour compatible with our tour validator and assignment convention.

---

# 5. Benchmark set

We use five TSPLIB benchmark instances:

| Instance | Cities | Type | Known optimum |
|---|---:|---|---:|
| `gr17` | 17 | symmetric TSP | 2085 |
| `gr21` | 21 | symmetric TSP | 2707 |
| `ft53` | 53 | asymmetric TSP | 6905 |
| `kroA100` | 100 | symmetric TSP | 21282 |
| `rbg323` | 323 | asymmetric TSP | 1326 |

This gives us a useful size progression and includes both symmetric and asymmetric problems.

The final benchmark experiment uses all five.

The tuning experiments use `ft53` as the reference instance.

---

# 6. Why `ft53` is the reference instance

`ft53` has 53 cities, so it is close to the assignment's suggested medium size of roughly 50 cities.

It was chosen because:

- it is large enough for SA behavior to be meaningful,
- it is small enough for many repeated runs to finish quickly,
- it is asymmetric, so the tuning stage does not only examine the easier symmetric case,
- using one fixed benchmark makes controlled comparisons easier.

A limitation is that strategies selected on `ft53` are not guaranteed to be best for every other benchmark.

Therefore we later test the final configuration on all five instances.

---

# 7. TSPLIB conversion reminder

The original TSPLIB files are converted into the assignment's required full cost-matrix format.

Some ATSP files use a very large diagonal value such as:

```text
9999999
```

for self-travel.

Our assignment assumes:

```text
Cost(i, i) = 0
```

so the converter normalizes only the diagonal:

```python
for i in range(n):
    matrix[i][i] = 0
```

This does not change any valid TSP tour cost because a valid Hamiltonian tour never contains a self-edge.

---

# 8. Repeated runs and seeds

SA is randomized, so one run is not enough to judge a strategy fairly.

We use:

```text
11, 22, 33, 44, 55
```

as the five repeat seeds.

The same seeds are reused for competing settings.

This means, for example, every neighborhood operator receives the same five seed values.

We summarize randomized results using:

- best cost,
- average cost,
- worst cost,
- average runtime,
- average iterations,
- average accepted moves,
- average worse moves accepted.

The **average final cost** is the main selection criterion because one unusually lucky run should not determine the final strategy.

---

# 9. Experiment 4 — Initialization comparison

Experiment 4 compares:

```text
random initialization
greedy initialization
```

To isolate initialization, we hold the following fixed:

```text
T0           = 1000
alpha        = 0.995
neighborhood = two_opt
```

Why 2-opt here?

Because 2-opt is the required/default neighborhood in the assignment and gives us a fixed baseline while comparing initializers.

Each initialization method is run five times.

The selection rule is primarily:

```text
lowest average final cost
```

The selected initializer is passed into Experiment 5.

---

# 10. Previous initialization result and what it taught us

Before adding the neighborhood experiment, our `ft53` initialization comparison produced:

```text
Random initialization:
best    = 9756
average = 10264.40
worst   = 10660

Greedy initialization:
best    = 9514
average = 9514.00
worst   = 9514
```

So Greedy initialization was selected.

This also taught us an important methodological lesson: SA parameters can interact with structural choices.

Originally we tuned `T0` under random initialization and later changed to Greedy initialization. Retuning showed that the preferred temperature changed from `1000` to `100`.

Therefore in the new suite we are careful to select structural choices before performing the final numerical tuning.

---

# 11. Experiment 5 — Neighborhood strategy comparison

After Experiment 4 chooses an initializer, Experiment 5 holds that initializer fixed and compares:

```text
two_opt
swap
insertion
mixed
```

The numerical parameters are held at the recommended/default baseline:

```text
T0    = 1000
alpha = 0.995
```

Each neighborhood gets five runs using the same seeds.

Therefore:

```text
4 neighborhoods × 5 seeds = 20 SA runs
```

This experiment asks:

> Given the chosen initialization method, which implemented neighborhood operator gives the strongest average SA solution on the reference benchmark under the same baseline numerical conditions?

---

# 12. What Experiment 5 records

For each individual run we record:

- instance,
- city count,
- problem type,
- known optimum,
- Greedy cost,
- initialization method,
- neighborhood method,
- seed,
- initial cost,
- best cost,
- gap from optimum,
- improvement over Greedy,
- accepted moves,
- worse moves accepted,
- total iterations,
- execution time,
- best tour.

The summary contains, for each neighborhood:

- best cost,
- average cost,
- worst cost,
- average optimality gap,
- best improvement over Greedy,
- average improvement over Greedy,
- average runtime,
- average iterations,
- average accepted moves,
- average worse moves accepted.

---

# 13. How the neighborhood is selected

The selection rule is:

1. lowest average final cost,
2. if tied, fewer average iterations,
3. if still tied, prefer the required/default `two_opt`,
4. then lower measured average runtime.

The first criterion is by far the most important.

Runtime is not allowed to defeat a clearly better tour cost because TSP's primary objective is minimizing tour cost.

The selected neighborhood is then fixed for Experiments 2 and 3.

---

# 14. Why neighborhood comparison happens before temperature tuning

This is important.

Different neighborhood operators can create moves with very different cost changes.

For example:

- 2-opt may make a large structural change,
- swap changes two positions,
- insertion relocates one city,
- mixed alternates between different move scales.

That means the best temperature schedule for one neighborhood may not be the best schedule for another.

Therefore we first select the neighborhood and **then tune `T0` and `alpha` for that selected operator**.

This avoids repeating the earlier mistake of tuning numerical parameters for one structural configuration and then silently changing the structure afterward.

---

# 15. Experiment 2 — Initial temperature tuning

Once the initializer and neighborhood are selected, both remain fixed.

We test:

```text
T0 = 100
T0 = 1000
T0 = 5000
```

while holding:

```text
alpha = 0.995
```

fixed.

Each value is run five times.

So:

```text
3 temperatures × 5 seeds = 15 runs
```

The selected temperature is the one with the lowest average final cost.

---

# 16. Temperature intuition

For a worse move:

```text
delta = new_cost - current_cost
```

SA accepts it with probability:

```text
exp(-delta / T)
```

A higher temperature therefore increases exploration.

A lower temperature makes the algorithm more conservative.

Our previous Greedy-initialized `ft53` experiment showed this clearly:

```text
T0 = 100
average cost = 8774.60
roughly 137–247 worse moves accepted per run

T0 = 1000
average cost = 9514.00
roughly 7800–8200 worse moves accepted

T0 = 5000
average cost = 9514.00
roughly 21700–21900 worse moves accepted
```

That earlier run selected:

```text
T0 = 100
```

But after adding the neighborhood experiment, we must not assume `100` will remain best. If Experiment 5 selects a different neighborhood, Experiment 2 will retune temperature for that neighborhood.

This is exactly why the new order is useful.

---

# 17. Experiment 3 — Cooling-rate tuning

After selecting `T0`, we hold fixed:

- initializer,
- neighborhood,
- selected `T0`.

Then test:

```text
alpha = 0.90
alpha = 0.95
alpha = 0.995
```

Each gets five runs.

So:

```text
3 cooling rates × 5 seeds = 15 runs
```

The geometric cooling rule is:

```text
T_new = alpha * T_current
```

A smaller alpha cools quickly.

A larger alpha cools slowly.

---

# 18. Previous cooling-rate result

With Greedy initialization, two-opt, and `T0 = 100`, our earlier run produced:

```text
alpha = 0.900
average cost = 8968.00
iterations   = 11000
average time ≈ 0.113 s

alpha = 0.950
average cost = 8841.20
iterations   = 22500
average time ≈ 0.215 s

alpha = 0.995
average cost = 8774.60
iterations   = 100000
average time ≈ 0.945 s
```

So `0.995` gave the best average solution quality, but at much greater computational cost.

Again, these old values are now **diagnostic/baseline results**, not guaranteed final values. If Experiment 5 selects another neighborhood, Experiment 3 will tune cooling for that selected neighborhood.

---

# 19. Final configuration

After Experiments 4, 5, 2, and 3, the final configuration contains:

```text
initialization
neighborhood
initial temperature
cooling rate
minimum temperature
iterations per temperature
maximum iterations
```

It is saved to:

```text
experiment_outputs/
└── final_configuration/
    └── selected_parameters.csv
```

The final CSV now explicitly includes the selected neighborhood.

---

# 20. Experiment 1 — Final Greedy vs SA comparison

Only after the complete configuration is selected do we run the main benchmark comparison.

All five benchmarks are used.

Greedy is deterministic, so it is run once per instance.

SA is randomized, so it is run five times per instance.

For each benchmark we report:

- known optimum,
- Greedy cost,
- SA best cost,
- SA average cost,
- improvement over Greedy,
- Greedy optimality gap,
- SA best optimality gap,
- SA average optimality gap,
- Greedy execution time,
- average SA execution time.

---

# 21. Improvement and optimality gap are different metrics

## Improvement over Greedy

The assignment comparison is:

```text
Improvement % =
(Greedy Cost - SA Best Cost)
---------------------------- × 100
        Greedy Cost
```

Positive means SA improved the Greedy solution.

## Gap from known optimum

For the standard benchmarks we can also calculate:

```text
Gap % =
(Result Cost - Known Optimum)
----------------------------- × 100
        Known Optimum
```

This tells us how far a result remains above the published optimum.

These two percentages should never be confused.

---

# 22. Previous final benchmark result before adding Experiment 5

Using:

```text
initializer   = greedy
neighborhood  = two_opt
T0            = 100
alpha         = 0.995
```

we previously obtained:

| Instance | Optimum | Greedy | SA Best | SA Avg | Improvement | SA best gap |
|---|---:|---:|---:|---:|---:|---:|
| `gr17` | 2085 | 2187 | 2085 | 2085.00 | 4.66% | 0.00% |
| `gr21` | 2707 | 3333 | 2707 | 2707.00 | 18.78% | 0.00% |
| `ft53` | 6905 | 9514 | 8629 | 8774.60 | 9.30% | 24.97% |
| `kroA100` | 21282 | 27807 | 21457 | 22427.60 | 22.84% | 0.82% |
| `rbg323` | 1326 | 1734 | 1734 | 1734.00 | 0.00% | 30.77% |

These results showed that two-opt SA was already strong on several instances, but it did not improve `rbg323`.

This was one reason it became especially worthwhile to test the alternative neighborhood methods instead of leaving them unused.

After Experiment 5 is added, the next full run supersedes this table as the final report dataset.

---

# 23. Why the neighborhood experiment is especially relevant to `rbg323`

`rbg323` is:

- the largest benchmark in our set,
- asymmetric,
- an instance where our previous two-opt SA did not improve Greedy.

This does **not** prove that two-opt is bad for all ATSP problems.

However, it gives us a legitimate reason to investigate whether:

```text
swap
insertion
mixed
```

provide a more useful search neighborhood.

If Experiment 5 selects one of those methods on `ft53`, we then tune the numerical parameters for it and see how that complete configuration generalizes to `rbg323` in Experiment 1.

---

# 24. Important caveat when Greedy initialization is selected

If the final initializer is Greedy, SA begins with the Greedy tour as its best-so-far solution.

Therefore:

```text
SA best cost <= Greedy cost
```

by construction.

This means the final comparison should be interpreted as:

> Can SA improve the Greedy starting solution?

not simply:

> Can SA ever be worse than Greedy?

If SA reports exactly the Greedy cost, it means it never found an improvement over its starting tour.

---

# 25. Output structure

The updated suite writes:

```text
experiment_outputs/
│
├── experiment_4_initialization/
│   ├── runs.csv
│   ├── summary.csv
│   └── graph_data.csv
│
├── experiment_5_neighborhood/
│   ├── runs.csv
│   ├── summary.csv
│   └── graph_data.csv
│
├── experiment_2_initial_temperature/
│   ├── runs.csv
│   ├── summary.csv
│   └── graph_data.csv
│
├── experiment_3_cooling_rate/
│   ├── runs.csv
│   ├── summary.csv
│   └── graph_data.csv
│
├── final_configuration/
│   └── selected_parameters.csv
│
└── experiment_1_greedy_vs_sa/
    ├── runs.csv
    ├── summary.csv
    └── graph_data.csv
```

`runs.csv` stores individual randomized runs.

`summary.csv` stores aggregated experiment results.

`graph_data.csv` contains the smaller set of columns most useful for report figures.

---

# 26. Useful report graphs

## Initialization graph

From:

```text
experiment_4_initialization/graph_data.csv
```

A bar chart can compare:

```text
random vs greedy
```

using average and/or best final cost.

---

## Neighborhood graph

From:

```text
experiment_5_neighborhood/graph_data.csv
```

A bar chart can compare:

```text
two_opt
swap
insertion
mixed
```

against:

- average cost,
- best cost,
- known optimum,
- or average optimality gap.

A second graph can compare average runtime if useful.

---

## Temperature graph

From:

```text
experiment_2_initial_temperature/graph_data.csv
```

Plot:

```text
T0 vs average final cost
```

and optionally:

```text
T0 vs average worse moves accepted
```

The second plot helps explain exploration behavior.

---

## Cooling-rate graph

From:

```text
experiment_3_cooling_rate/graph_data.csv
```

Useful comparisons include:

```text
alpha vs average cost
alpha vs average runtime
alpha vs average iterations
```

This shows the solution-quality/computation trade-off.

---

## Final benchmark graph

From:

```text
experiment_1_greedy_vs_sa/graph_data.csv
```

A grouped bar chart can compare:

```text
Known optimum
Greedy
SA Best
SA Average
```

for each benchmark.

An optimality-gap chart is often even easier to read because benchmark cost scales differ greatly.

---

# 27. Experiment 6 — Final initializer validation

## Why this extra validation is necessary

Experiment 4 originally compares:

```text
random initialization
vs
greedy initialization
```

while holding the neighborhood fixed at the required/default `two_opt`.

That is a useful preliminary structural comparison, but Experiment 5 can later change the neighborhood. For example, our neighborhood experiment showed that `mixed` can behave very differently from `two_opt` on the asymmetric `ft53` instance.

Therefore a result such as:

```text
Greedy initialization is better under two_opt
```

does **not automatically prove**:

```text
Greedy initialization is better under mixed
```

Initialization and neighborhood generation can interact.

To close this gap, Experiment 6 compares random and Greedy initialization **again**, but now under the configuration that is much closer to the final algorithm:

```text
selected neighborhood
selected T0
selected alpha
same five seeds
```

So Experiment 6 asks:

> Does the initializer selected in the preliminary Experiment 4 still perform best after we have changed and tuned the rest of SA?

## What Experiment 6 records

For both initializers it records the same repeated-run evidence used elsewhere:

- initial cost,
- best final cost,
- best/average/worst cost summary,
- known-optimum gap,
- accepted and worse-accepted moves,
- iteration count,
- execution time.

The output is stored in:

```text
experiment_6_final_initializer_validation/
├── runs.csv
├── summary.csv
└── graph_data.csv
```

## How the final initializer is selected

The same general strategy-selection rule is used:

```text
1. lowest average final cost
2. fewer average iterations if tied
3. preferred/default strategy if still tied
4. lower measured runtime as the final tie-breaker
```

Average final cost remains the main criterion because SA is randomized and one lucky run should not determine the final strategy.

## What happens if Experiment 6 changes the initializer?

Suppose the preliminary sequence produced:

```text
initializer = greedy
neighborhood = mixed
T0 = 1000
alpha = 0.995
```

but Experiment 6 then discovers that random initialization performs better under that final search setup.

It would be inconsistent to simply switch the initializer and keep numerical parameters that were tuned for Greedy initialization. Therefore the updated `experiments.py` automatically does one refinement step:

```text
validated initializer changes
        ↓
rebuild strategies using the validated initializer
        ↓
rerun Experiment 2
        ↓
rerun Experiment 3
        ↓
use those retuned values in the final configuration
```

The Experiment 2 and Experiment 3 CSV files are replaced by the final retuned results so that the files used for the report correspond to the configuration actually evaluated in Experiment 1.

In the expected/common case, Experiment 6 confirms the same initializer and no retuning is necessary.

## Why we do not create an endless tuning loop

A fully rigorous optimization could repeatedly cycle through:

```text
initializer
↔ neighborhood
↔ temperature
↔ cooling rate
```

until every choice stabilizes, or test every possible combination in a factorial search. That is far beyond what this assignment requires.

Experiment 6 is therefore a **final sanity/interaction check**, not an attempt to prove global hyperparameter optimality. The experiment suite remains simple, reproducible, and easy to explain.

---

# 28. Approximate number of SA runs

With the neighborhood comparison and final initializer validation:

```text
Experiment 4:
2 initializers × 5 seeds = 10 runs

Experiment 5:
4 neighborhoods × 5 seeds = 20 runs

Experiment 2:
3 temperatures × 5 seeds = 15 runs

Experiment 3:
3 cooling rates × 5 seeds = 15 runs

Experiment 6:
2 initializers × 5 seeds = 10 runs

Experiment 1:
5 benchmarks × 5 seeds = 25 runs
```

Normal total:

```text
95 SA runs
```

If Experiment 6 changes the initializer, Experiments 2 and 3 are automatically repeated once for the validated initializer. In that exceptional case, another 30 SA runs are performed:

```text
95 + 30 = 125 SA runs
```

This is still reasonable for the assignment and gives us a much cleaner final methodology than silently using an initializer that was only tested under a different neighborhood.

---

# 29. Why we do not test every possible combination

A full factorial experiment could test every combination of:

```text
2 initializers
× 4 neighborhoods
× 3 temperatures
× 3 cooling rates
× 5 seeds
```

which would already be:

```text
360 SA runs
```

before the final five-instance comparison.

That is not necessary for this assignment.

We use a sequential one-factor-at-a-time design:

```text
initializer
↓
neighborhood
↓
T0
↓
alpha
```

This keeps the experiment easy to understand and directly explain in the report.

---

# 30. Limitation of sequential strategy selection

The sequential approach still has an important limitation:

```text
initializer, neighborhood, temperature and cooling rate can interact
```

For example, the best neighborhood under Greedy initialization might not be the best neighborhood under random initialization.

The new Experiment 6 specifically reduces one important weakness of the earlier design: it re-checks the initializer after the neighborhood and numerical parameters have been selected. If that check changes the initializer, the numerical parameters are retuned once.

However, we still do **not** claim to test every interaction. In particular, we do not perform a full `2 × 4 × 3 × 3` factorial search.

We accept this remaining limitation because:

- the assignment does not require a full factorial hyperparameter search,
- our main goal is a clear and reproducible experimental methodology,
- we explicitly hold other choices fixed while changing one factor,
- Experiment 6 now provides an extra sanity check for the most obvious initializer-neighborhood interaction,
- the final benchmark study evaluates the resulting configuration on five different problems.

If a much more rigorous study were required, the natural extension would be a full initializer-neighborhood factorial comparison followed by joint numerical-parameter tuning.

---

# 31. What conclusions to look for in Experiment 5

Do not assume any operator will win before running it.

Possible outcomes include:

### Two-opt wins

Then the required/default neighborhood is empirically justified.

### Insertion wins

This may suggest that moving a city without reversing a long directed segment is more useful on the asymmetric reference instance.

### Swap wins

This may indicate that smaller positional modifications give a more useful local search under the tested schedule.

### Mixed wins

This suggests that neighborhood diversity is helpful because the search can make several types of structural changes.

These are interpretations to consider **after** seeing the actual data, not conclusions to write in advance.

---

# 32. What not to claim

Do not claim that:

- the selected neighborhood is universally best for TSP,
- insertion is always better for ATSP,
- two-opt is always better for symmetric TSP,
- five runs prove statistical superiority,
- parameters tuned on `ft53` are globally optimal,
- SA always beats Greedy.

A correct claim is more limited:

> Among the strategies and parameter values tested under the stated experimental conditions, the selected configuration produced the strongest average result on the reference benchmark and was then evaluated on the full benchmark set.

---

# 33. Final methodology paragraph for later report use

A concise report methodology can later be based on this wording:

> Five standard TSPLIB instances were used, covering different problem sizes and both symmetric and asymmetric cost matrices. A medium-sized asymmetric instance, `ft53`, was used as the reference problem for strategy and parameter studies. Because Simulated Annealing is randomized, each tested setting was evaluated over five fixed random seeds. Random and Greedy initialization were first compared using the recommended numerical parameters and the required 2-opt neighborhood. After selecting a preliminary initializer, four implemented neighborhood strategies—2-opt, swap, insertion, and a mixed random operator—were compared under the same baseline numerical settings. Initial temperature was then tuned over 100, 1000, and 5000 while keeping the selected structural strategies fixed, followed by cooling-rate tuning over 0.90, 0.95, and 0.995. Because the preliminary initialization comparison had been performed only under 2-opt, a final validation experiment compared random and Greedy initialization again using the selected neighborhood and tuned numerical parameters. If this validation changed the preferred initializer, the numerical parameters were retuned once for the validated initializer. The resulting complete SA configuration was finally evaluated against Greedy Nearest Neighbor on all five benchmark instances. Published optimum costs were included to report optimality gaps in addition to the assignment-required Greedy-to-SA improvement percentage.

Do not paste this into the final report until the final validation run is complete and the actual selected configuration is confirmed.

---

# 34. Checklist after the next run

After running the updated `experiments.py`, check:

- [ ] Experiment 4 contains 10 runs.
- [ ] Experiment 5 contains 20 runs.
- [ ] Experiment 5 contains `two_opt`, `swap`, `insertion`, and `mixed`.
- [ ] A neighborhood is selected using average final cost.
- [ ] Experiment 2 prints the selected initialization and neighborhood.
- [ ] Experiment 2 contains 15 runs.
- [ ] Experiment 3 uses the selected `T0`.
- [ ] Experiment 3 contains 15 runs.
- [ ] Experiment 6 contains 10 runs comparing random and Greedy initialization under the selected neighborhood, `T0`, and `alpha`.
- [ ] Experiment 6 either confirms the preliminary initializer or clearly reports that it changed.
- [ ] If Experiment 6 changes the initializer, Experiments 2 and 3 are automatically rerun for the validated initializer.
- [ ] `selected_parameters.csv` includes the final validated initializer and neighborhood name.
- [ ] Experiment 1 prints the same final initializer, neighborhood, `T0`, and `alpha`.
- [ ] Experiment 1 contains 25 SA runs.
- [ ] The final benchmark CSV contains known optimum values.
- [ ] The previous two-opt-only final table is treated as an earlier baseline, not the final report data.

---

# 35. Short mental model

Remember the whole process like this:

```text
PRELIMINARY: WHICH START?
random vs greedy under baseline 2-opt
        ↓
WHICH MOVE?
2-opt vs swap vs insertion vs mixed
        ↓
HOW HOT?
T0 = 100 / 1000 / 5000
        ↓
HOW FAST TO COOL?
alpha = .90 / .95 / .995
        ↓
FINAL START CHECK
random vs greedy again under selected neighborhood + tuned parameters
        ↓
if initializer changes: retune T0 and alpha once
        ↓
FREEZE COMPLETE CONFIGURATION
        ↓
TEST ON ALL 5 BENCHMARKS
Greedy once
SA five times
compare optimum, Greedy, SA best, SA average
```

The most important principle is:

> **Do not implement alternative strategies and then silently ignore them. Compare them under controlled conditions, validate the important interactions, and make sure the final benchmark run uses the exact configuration supported by the experiments.**
