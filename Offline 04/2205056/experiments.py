import csv
from pathlib import Path
from statistics import mean

from greedy import greedy_tsp
from models import SAConfig, TSPInstance
from reporting import format_tour
from sa_strategies import (
    SAStrategies,
    DEFAULT_SA_STRATEGIES,
    random_initializer,
    greedy_initializer,
    two_opt_neighbor,
    swap_neighbor,
    insertion_neighbor,
    random_neighbor,
)
from simulated_annealing import simulated_annealing
from utils import read_input


ROOT = Path(__file__).with_name("experiment_outputs")
BENCHMARK_DIR = Path(__file__).with_name("benchmark_instances")

BENCHMARKS = {
    "gr17":    {"filename": "gr17.txt",    "type": "TSP",  "optimum": 2085},
    "gr21":    {"filename": "gr21.txt",    "type": "TSP",  "optimum": 2707},
    "ft53":    {"filename": "ft53.txt",    "type": "ATSP", "optimum": 6905},
    "kroA100": {"filename": "kroA100.txt", "type": "TSP",  "optimum": 21282},
    "rbg323":  {"filename": "rbg323.txt",  "type": "ATSP", "optimum": 1326},
}

REFERENCE_INSTANCE = "ft53"
REPEAT_SEEDS = (11, 22, 33, 44, 55)
TEMPERATURES = (100.0, 1000.0, 5000.0)
COOLING_RATES = (0.90, 0.95, 0.995)

# Structural strategy comparisons use the assignment's recommended/default
# numerical SA settings. After choosing the structural strategies, T0 and
# alpha are tuned for that exact combination.
BASELINE_T0 = SAConfig.DEFAULT_INITIAL_TEMPERATURE
BASELINE_ALPHA = SAConfig.DEFAULT_COOLING_RATE

INITIALIZERS = {
    "random": random_initializer,
    "greedy": greedy_initializer,
}

# "mixed" uses random_neighbor, which randomly chooses one of the three
# concrete operators for every generated neighbor.
NEIGHBORHOODS = {
    "two_opt": two_opt_neighbor,
    "swap": swap_neighbor,
    "insertion": insertion_neighbor,
    "mixed": random_neighbor,
}

DEFAULT_NEIGHBORHOOD = "two_opt"


# ============================================================
# HELPERS
# ============================================================


def prepare_instances() -> dict[str, TSPInstance]:
    instances = {}

    for name, info in BENCHMARKS.items():
        path = BENCHMARK_DIR / info["filename"]

        if not path.exists():
            raise FileNotFoundError(f"Benchmark file not found: {path}")

        instances[name] = read_input(str(path))

    return instances


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def gap(cost: float, optimum: float) -> float:
    return (cost - optimum) / optimum * 100


def make_strategies(
    initialization_name: str,
    neighborhood_name: str,
) -> SAStrategies:
    if initialization_name not in INITIALIZERS:
        raise ValueError(f"Unknown initializer: {initialization_name}")

    if neighborhood_name not in NEIGHBORHOODS:
        raise ValueError(f"Unknown neighborhood: {neighborhood_name}")

    return SAStrategies(
        initializer=INITIALIZERS[initialization_name],
        neighbor_generator=NEIGHBORHOODS[neighborhood_name],
        acceptance_rule=DEFAULT_SA_STRATEGIES.acceptance_rule,
        cooling_schedule=DEFAULT_SA_STRATEGIES.cooling_schedule,
    )


def run_sa(
    instance: TSPInstance,
    seed: int,
    t0: float,
    alpha: float,
    strategies: SAStrategies,
):
    config = SAConfig(
        initial_temperature=t0,
        cooling_rate=alpha,
        random_seed=seed,
    )

    return simulated_annealing(instance, config, strategies)


def summarize(results: list) -> dict:
    return {
        "best_cost": min(result.cost for result in results),
        "average_cost": mean(result.cost for result in results),
        "worst_cost": max(result.cost for result in results),
        "average_time_s": mean(result.execution_time for result in results),
        "average_iterations": mean(result.total_iterations for result in results),
        "average_accepted_moves": mean(result.accepted_moves for result in results),
        "average_worse_moves_accepted": mean(
            result.worse_moves_accepted for result in results
        ),
    }


def choose_parameter(
    rows: list[dict],
    parameter: str,
    default_value: float,
):
    """
    Selection rule:
      1. lowest average final cost,
      2. fewer average iterations,
      3. value closest to the recommended/default value,
      4. lower average measured runtime.
    """
    best = min(
        rows,
        key=lambda row: (
            row["average_cost"],
            row["average_iterations"],
            abs(row[parameter] - default_value),
            row["average_time_s"],
        ),
    )

    return best[parameter]


def choose_named_strategy(
    rows: list[dict],
    name_field: str,
    preferred_name: str,
) -> str:
    """
    Select a categorical strategy primarily by average final cost.
    If tied, prefer fewer iterations, then the baseline/default strategy,
    then lower measured runtime.
    """
    best = min(
        rows,
        key=lambda row: (
            row["average_cost"],
            row["average_iterations"],
            0 if row[name_field] == preferred_name else 1,
            row["average_time_s"],
        ),
    )

    return best[name_field]


# ============================================================
# EXPERIMENT 4 — RANDOM VS GREEDY INITIALIZATION
# ============================================================


def experiment_4(
    name: str,
    instance: TSPInstance,
) -> str:
    """
    Compare the two initialization methods while holding the numerical
    parameters and the required/default 2-opt neighborhood fixed.
    """
    folder = ROOT / "experiment_4_initialization"
    info = BENCHMARKS[name]
    optimum = info["optimum"]

    runs = []
    summary_rows = []
    graph_rows = []

    print("\n" + "=" * 60)
    print("EXPERIMENT 4 - RANDOM VS GREEDY INITIALIZATION")
    print("=" * 60)
    print(
        f"Instance: {name} ({instance.number_of_cities} cities) | "
        f"Known optimum: {optimum}"
    )
    print(
        f"Baseline: T0={BASELINE_T0:.0f}, alpha={BASELINE_ALPHA:.3f}, "
        f"neighborhood={DEFAULT_NEIGHBORHOOD}"
    )

    for initialization_name in INITIALIZERS:
        strategies = make_strategies(
            initialization_name,
            DEFAULT_NEIGHBORHOOD,
        )
        results = []

        print(f"\n{initialization_name.upper()} INITIALIZATION")
        print(
            f"{'Trial':>7}{'Seed':>8}{'Initial':>12}{'Best':>12}"
            f"{'Worse':>12}{'Time(s)':>12}"
        )
        print("-" * 63)

        for trial, seed in enumerate(REPEAT_SEEDS, 1):
            result = run_sa(
                instance,
                seed,
                BASELINE_T0,
                BASELINE_ALPHA,
                strategies,
            )
            results.append(result)

            runs.append({
                "instance": name,
                "cities": instance.number_of_cities,
                "problem_type": info["type"],
                "known_optimum": optimum,
                "initialization": initialization_name,
                "neighborhood": DEFAULT_NEIGHBORHOOD,
                "trial": trial,
                "seed": seed,
                "initial_temperature": BASELINE_T0,
                "cooling_rate": BASELINE_ALPHA,
                "initial_cost": result.initial_cost,
                "best_cost": result.cost,
                "gap_from_optimum_pct": gap(result.cost, optimum),
                "accepted_moves": result.accepted_moves,
                "worse_moves_accepted": result.worse_moves_accepted,
                "total_iterations": result.total_iterations,
                "execution_time_s": result.execution_time,
                "best_tour": format_tour(result.tour),
            })

            print(
                f"{trial:>7}{seed:>8}{result.initial_cost:>12.0f}"
                f"{result.cost:>12.0f}{result.worse_moves_accepted:>12}"
                f"{result.execution_time:>12.4f}"
            )

        stats = summarize(results)
        row = {
            "instance": name,
            "cities": instance.number_of_cities,
            "problem_type": info["type"],
            "known_optimum": optimum,
            "initialization": initialization_name,
            "neighborhood": DEFAULT_NEIGHBORHOOD,
            "average_initial_cost": mean(result.initial_cost for result in results),
            **stats,
            "best_gap_pct": gap(stats["best_cost"], optimum),
            "average_gap_pct": gap(stats["average_cost"], optimum),
        }
        summary_rows.append(row)

        graph_rows.append({
            "initialization": initialization_name,
            "known_optimum": optimum,
            "average_initial_cost": row["average_initial_cost"],
            "best_cost": row["best_cost"],
            "average_cost": row["average_cost"],
            "average_gap_pct": row["average_gap_pct"],
            "average_time_s": row["average_time_s"],
        })

        print(
            f"Summary: best={row['best_cost']:.0f}, "
            f"avg={row['average_cost']:.2f}, "
            f"worst={row['worst_cost']:.0f}, "
            f"avg gap={row['average_gap_pct']:.2f}%, "
            f"avg time={row['average_time_s']:.4f}s"
        )

    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "summary.csv", summary_rows)
    write_csv(folder / "graph_data.csv", graph_rows)

    selected = choose_named_strategy(
        summary_rows,
        "initialization",
        "random",
    )

    print(f"\nSelected Initialization: {selected}")
    return selected


# ============================================================
# EXPERIMENT 5 — NEIGHBORHOOD GENERATION METHOD
# ============================================================


def experiment_5(
    name: str,
    instance: TSPInstance,
    initialization_name: str,
) -> str:
    """
    Compare every neighborhood method implemented in sa_strategies.py:
      - two_opt: reverse one segment,
      - swap: exchange two cities,
      - insertion: remove one city and insert it elsewhere,
      - mixed: randomly choose one of the three operators on every move.

    The initializer selected by Experiment 4 is held fixed, as are the
    recommended/default numerical parameters. This isolates the effect of
    the neighborhood generator as much as possible in a simple experiment.
    """
    folder = ROOT / "experiment_5_neighborhood"
    info = BENCHMARKS[name]
    optimum = info["optimum"]
    greedy_cost = greedy_tsp(instance).cost

    runs = []
    summary_rows = []
    graph_rows = []

    print("\n" + "=" * 60)
    print("EXPERIMENT 5 - NEIGHBORHOOD STRATEGY COMPARISON")
    print("=" * 60)
    print(
        f"Instance: {name} ({instance.number_of_cities} cities) | "
        f"Known optimum: {optimum}"
    )
    print(f"Initialization held fixed: {initialization_name}")
    print(f"Baseline parameters: T0={BASELINE_T0:.0f}, alpha={BASELINE_ALPHA:.3f}")

    for neighborhood_name in NEIGHBORHOODS:
        strategies = make_strategies(
            initialization_name,
            neighborhood_name,
        )
        results = []

        print(f"\nNEIGHBORHOOD = {neighborhood_name.upper()}")
        print(
            f"{'Trial':>7}{'Seed':>8}{'Initial':>12}{'Best':>12}"
            f"{'Worse':>12}{'Iterations':>12}{'Time(s)':>12}"
        )
        print("-" * 75)

        for trial, seed in enumerate(REPEAT_SEEDS, 1):
            result = run_sa(
                instance,
                seed,
                BASELINE_T0,
                BASELINE_ALPHA,
                strategies,
            )
            results.append(result)

            runs.append({
                "instance": name,
                "cities": instance.number_of_cities,
                "problem_type": info["type"],
                "known_optimum": optimum,
                "greedy_cost": greedy_cost,
                "initialization": initialization_name,
                "neighborhood": neighborhood_name,
                "trial": trial,
                "seed": seed,
                "initial_temperature": BASELINE_T0,
                "cooling_rate": BASELINE_ALPHA,
                "initial_cost": result.initial_cost,
                "best_cost": result.cost,
                "gap_from_optimum_pct": gap(result.cost, optimum),
                "improvement_over_greedy_pct": (
                    (greedy_cost - result.cost) / greedy_cost * 100
                ),
                "accepted_moves": result.accepted_moves,
                "worse_moves_accepted": result.worse_moves_accepted,
                "total_iterations": result.total_iterations,
                "execution_time_s": result.execution_time,
                "best_tour": format_tour(result.tour),
            })

            print(
                f"{trial:>7}{seed:>8}{result.initial_cost:>12.0f}"
                f"{result.cost:>12.0f}{result.worse_moves_accepted:>12}"
                f"{result.total_iterations:>12}{result.execution_time:>12.4f}"
            )

        stats = summarize(results)
        average_improvement = (greedy_cost - stats["average_cost"]) / greedy_cost * 100
        best_improvement = (greedy_cost - stats["best_cost"]) / greedy_cost * 100

        row = {
            "instance": name,
            "cities": instance.number_of_cities,
            "problem_type": info["type"],
            "known_optimum": optimum,
            "greedy_cost": greedy_cost,
            "initialization": initialization_name,
            "neighborhood": neighborhood_name,
            "initial_temperature": BASELINE_T0,
            "cooling_rate": BASELINE_ALPHA,
            **stats,
            "best_gap_pct": gap(stats["best_cost"], optimum),
            "average_gap_pct": gap(stats["average_cost"], optimum),
            "best_improvement_over_greedy_pct": best_improvement,
            "average_improvement_over_greedy_pct": average_improvement,
        }
        summary_rows.append(row)

        graph_rows.append({
            "neighborhood": neighborhood_name,
            "known_optimum": optimum,
            "greedy_cost": greedy_cost,
            "best_cost": row["best_cost"],
            "average_cost": row["average_cost"],
            "average_gap_pct": row["average_gap_pct"],
            "average_improvement_over_greedy_pct": average_improvement,
            "average_worse_moves_accepted": row["average_worse_moves_accepted"],
            "average_iterations": row["average_iterations"],
            "average_time_s": row["average_time_s"],
        })

        print(
            f"Summary: best={row['best_cost']:.0f}, "
            f"avg={row['average_cost']:.2f}, "
            f"worst={row['worst_cost']:.0f}, "
            f"avg gap={row['average_gap_pct']:.2f}%, "
            f"avg improvement={average_improvement:.2f}%, "
            f"avg time={row['average_time_s']:.4f}s"
        )

    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "summary.csv", summary_rows)
    write_csv(folder / "graph_data.csv", graph_rows)

    selected = choose_named_strategy(
        summary_rows,
        "neighborhood",
        DEFAULT_NEIGHBORHOOD,
    )

    print(f"\nSelected Neighborhood: {selected}")
    return selected


# ============================================================
# GENERIC PARAMETER EXPERIMENT USED BY EXPERIMENTS 2 AND 3
# ============================================================


def parameter_experiment(
    *,
    experiment_name: str,
    folder_name: str,
    name: str,
    instance: TSPInstance,
    initialization_name: str,
    neighborhood_name: str,
    strategies: SAStrategies,
    parameter_name: str,
    values: tuple[float, ...],
    fixed_t0: float,
    fixed_alpha: float,
) -> float:
    folder = ROOT / folder_name
    info = BENCHMARKS[name]
    optimum = info["optimum"]

    runs = []
    summary_rows = []
    graph_rows = []

    print("\n" + "=" * 60)
    print(experiment_name)
    print("=" * 60)
    print(
        f"Instance: {name} ({instance.number_of_cities} cities) | "
        f"Known optimum: {optimum}"
    )
    print(f"Initialization held fixed: {initialization_name}")
    print(f"Neighborhood held fixed: {neighborhood_name}")

    for value in values:
        t0 = value if parameter_name == "initial_temperature" else fixed_t0
        alpha = value if parameter_name == "cooling_rate" else fixed_alpha
        results = []

        label = "T0" if parameter_name == "initial_temperature" else "Alpha"

        if label == "Alpha":
            print(f"\n{label} = {value:.3f}")
        else:
            print(f"\n{label} = {value:.0f}")

        print(
            f"{'Trial':>7}{'Seed':>8}{'Initial':>12}{'Best':>12}"
            f"{'Worse':>12}{'Iterations':>12}{'Time(s)':>12}"
        )
        print("-" * 75)

        for trial, seed in enumerate(REPEAT_SEEDS, 1):
            result = run_sa(
                instance,
                seed,
                t0,
                alpha,
                strategies,
            )
            results.append(result)

            runs.append({
                "instance": name,
                "cities": instance.number_of_cities,
                "problem_type": info["type"],
                "known_optimum": optimum,
                "initialization": initialization_name,
                "neighborhood": neighborhood_name,
                "initial_temperature": t0,
                "cooling_rate": alpha,
                "trial": trial,
                "seed": seed,
                "initial_cost": result.initial_cost,
                "best_cost": result.cost,
                "gap_from_optimum_pct": gap(result.cost, optimum),
                "accepted_moves": result.accepted_moves,
                "worse_moves_accepted": result.worse_moves_accepted,
                "total_iterations": result.total_iterations,
                "execution_time_s": result.execution_time,
                "best_tour": format_tour(result.tour),
            })

            print(
                f"{trial:>7}{seed:>8}{result.initial_cost:>12.0f}"
                f"{result.cost:>12.0f}{result.worse_moves_accepted:>12}"
                f"{result.total_iterations:>12}{result.execution_time:>12.4f}"
            )

        stats = summarize(results)
        row = {
            "instance": name,
            "cities": instance.number_of_cities,
            "problem_type": info["type"],
            "known_optimum": optimum,
            "initialization": initialization_name,
            "neighborhood": neighborhood_name,
            "initial_temperature": t0,
            "cooling_rate": alpha,
            **stats,
            "best_gap_pct": gap(stats["best_cost"], optimum),
            "average_gap_pct": gap(stats["average_cost"], optimum),
        }
        summary_rows.append(row)

        graph_rows.append({
            parameter_name: value,
            "known_optimum": optimum,
            "best_cost": row["best_cost"],
            "average_cost": row["average_cost"],
            "worst_cost": row["worst_cost"],
            "average_gap_pct": row["average_gap_pct"],
            "average_worse_moves_accepted": row["average_worse_moves_accepted"],
            "average_iterations": row["average_iterations"],
            "average_time_s": row["average_time_s"],
        })

        print(
            f"Summary: best={row['best_cost']:.0f}, "
            f"avg={row['average_cost']:.2f}, "
            f"worst={row['worst_cost']:.0f}, "
            f"avg gap={row['average_gap_pct']:.2f}%, "
            f"avg time={row['average_time_s']:.4f}s"
        )

    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "summary.csv", summary_rows)
    write_csv(folder / "graph_data.csv", graph_rows)

    default = (
        SAConfig.DEFAULT_INITIAL_TEMPERATURE
        if parameter_name == "initial_temperature"
        else SAConfig.DEFAULT_COOLING_RATE
    )

    selected = choose_parameter(
        summary_rows,
        parameter_name,
        default,
    )

    label = (
        "Initial Temperature"
        if parameter_name == "initial_temperature"
        else "Cooling Rate"
    )

    if parameter_name == "cooling_rate":
        print(f"\nSelected {label}: {selected:.3f}")
    else:
        print(f"\nSelected {label}: {selected:.0f}")

    return selected


# ============================================================
# EXPERIMENT 2 — INITIAL TEMPERATURE
# ============================================================


def experiment_2(
    name: str,
    instance: TSPInstance,
    initialization_name: str,
    neighborhood_name: str,
    strategies: SAStrategies,
) -> float:
    return parameter_experiment(
        experiment_name="EXPERIMENT 2 - INITIAL TEMPERATURE TUNING",
        folder_name="experiment_2_initial_temperature",
        name=name,
        instance=instance,
        initialization_name=initialization_name,
        neighborhood_name=neighborhood_name,
        strategies=strategies,
        parameter_name="initial_temperature",
        values=TEMPERATURES,
        fixed_t0=BASELINE_T0,
        fixed_alpha=BASELINE_ALPHA,
    )


# ============================================================
# EXPERIMENT 3 — COOLING RATE
# ============================================================


def experiment_3(
    name: str,
    instance: TSPInstance,
    initialization_name: str,
    neighborhood_name: str,
    strategies: SAStrategies,
    selected_temperature: float,
) -> float:
    return parameter_experiment(
        experiment_name="EXPERIMENT 3 - COOLING RATE TUNING",
        folder_name="experiment_3_cooling_rate",
        name=name,
        instance=instance,
        initialization_name=initialization_name,
        neighborhood_name=neighborhood_name,
        strategies=strategies,
        parameter_name="cooling_rate",
        values=COOLING_RATES,
        fixed_t0=selected_temperature,
        fixed_alpha=BASELINE_ALPHA,
    )


# ============================================================
# EXPERIMENT 1 — GREEDY VS FINAL TUNED SA
# ============================================================


def experiment_1(
    instances: dict[str, TSPInstance],
    t0: float,
    alpha: float,
    initialization_name: str,
    neighborhood_name: str,
    strategies: SAStrategies,
) -> None:
    folder = ROOT / "experiment_1_greedy_vs_sa"
    runs = []
    summary_rows = []
    graph_rows = []

    print("\n" + "=" * 60)
    print("EXPERIMENT 1 - GREEDY VS SIMULATED ANNEALING")
    print("=" * 60)
    print(
        f"Final SA configuration: T0={t0:.0f}, alpha={alpha:.3f}, "
        f"initializer={initialization_name}, neighborhood={neighborhood_name}\n"
    )
    print(
        f"{'Instance':<10}{'Cities':>8}{'Optimum':>12}{'Greedy':>12}"
        f"{'SA Best':>12}{'SA Avg':>12}{'Improve.':>12}{'SA Gap':>10}"
    )
    print("-" * 88)

    for name, instance in instances.items():
        info = BENCHMARKS[name]
        optimum = info["optimum"]
        greedy = greedy_tsp(instance)
        sa_results = []

        for trial, seed in enumerate(REPEAT_SEEDS, 1):
            result = run_sa(
                instance,
                seed,
                t0,
                alpha,
                strategies,
            )
            sa_results.append(result)

            runs.append({
                "instance": name,
                "cities": instance.number_of_cities,
                "problem_type": info["type"],
                "known_optimum": optimum,
                "initialization": initialization_name,
                "neighborhood": neighborhood_name,
                "trial": trial,
                "seed": seed,
                "initial_temperature": t0,
                "cooling_rate": alpha,
                "initial_cost": result.initial_cost,
                "best_cost": result.cost,
                "gap_from_optimum_pct": gap(result.cost, optimum),
                "accepted_moves": result.accepted_moves,
                "worse_moves_accepted": result.worse_moves_accepted,
                "total_iterations": result.total_iterations,
                "execution_time_s": result.execution_time,
                "best_tour": format_tour(result.tour),
            })

        best_sa = min(result.cost for result in sa_results)
        average_sa = mean(result.cost for result in sa_results)
        average_sa_time = mean(result.execution_time for result in sa_results)

        improvement = (greedy.cost - best_sa) / greedy.cost * 100
        greedy_gap = gap(greedy.cost, optimum)
        best_gap = gap(best_sa, optimum)
        average_gap = gap(average_sa, optimum)

        summary_rows.append({
            "instance": name,
            "cities": instance.number_of_cities,
            "problem_type": info["type"],
            "known_optimum": optimum,
            "greedy_cost": greedy.cost,
            "sa_best_cost": best_sa,
            "sa_average_cost": average_sa,
            "improvement_pct": improvement,
            "greedy_gap_from_optimum_pct": greedy_gap,
            "sa_best_gap_from_optimum_pct": best_gap,
            "sa_average_gap_from_optimum_pct": average_gap,
            "greedy_execution_time_s": greedy.execution_time,
            "sa_average_execution_time_s": average_sa_time,
            "initial_temperature": t0,
            "cooling_rate": alpha,
            "initialization": initialization_name,
            "neighborhood": neighborhood_name,
            "greedy_tour": format_tour(greedy.tour),
        })

        graph_rows.append({
            "instance": name,
            "cities": instance.number_of_cities,
            "problem_type": info["type"],
            "known_optimum": optimum,
            "greedy_cost": greedy.cost,
            "sa_best_cost": best_sa,
            "sa_average_cost": average_sa,
            "greedy_gap_pct": greedy_gap,
            "sa_best_gap_pct": best_gap,
            "sa_average_gap_pct": average_gap,
            "improvement_pct": improvement,
            "greedy_time_s": greedy.execution_time,
            "sa_average_time_s": average_sa_time,
        })

        print(
            f"{name:<10}{instance.number_of_cities:>8}{optimum:>12.0f}"
            f"{greedy.cost:>12.0f}{best_sa:>12.0f}{average_sa:>12.2f}"
            f"{improvement:>11.2f}%{best_gap:>9.2f}%"
        )

    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "summary.csv", summary_rows)
    write_csv(folder / "graph_data.csv", graph_rows)


# ============================================================
# EXPERIMENT 6 — FINAL INITIALIZER VALIDATION
# ============================================================


def experiment_6(
    name: str,
    instance: TSPInstance,
    neighborhood_name: str,
    t0: float,
    alpha: float,
) -> str:
    """
    Re-check random vs greedy initialization after the neighborhood and
    numerical SA parameters have been selected.

    This closes the interaction gap left by Experiment 4, which compares
    initializers only under the baseline 2-opt configuration.
    """
    folder = ROOT / "experiment_6_final_initializer_validation"
    info = BENCHMARKS[name]
    optimum = info["optimum"]

    runs = []
    summary_rows = []
    graph_rows = []

    print("\n" + "=" * 60)
    print("EXPERIMENT 6 - FINAL INITIALIZER VALIDATION")
    print("=" * 60)
    print(
        f"Instance: {name} ({instance.number_of_cities} cities) | "
        f"Known optimum: {optimum}"
    )
    print(
        f"Final neighborhood held fixed: {neighborhood_name}, "
        f"T0={t0:.0f}, alpha={alpha:.3f}"
    )

    for initialization_name in INITIALIZERS:
        strategies = make_strategies(
            initialization_name,
            neighborhood_name,
        )
        results = []

        print(f"\n{initialization_name.upper()} INITIALIZATION")
        print(
            f"{'Trial':>7}{'Seed':>8}{'Initial':>12}{'Best':>12}"
            f"{'Worse':>12}{'Iterations':>12}{'Time(s)':>12}"
        )
        print("-" * 75)

        for trial, seed in enumerate(REPEAT_SEEDS, 1):
            result = run_sa(
                instance,
                seed,
                t0,
                alpha,
                strategies,
            )
            results.append(result)

            runs.append({
                "instance": name,
                "cities": instance.number_of_cities,
                "problem_type": info["type"],
                "known_optimum": optimum,
                "initialization": initialization_name,
                "neighborhood": neighborhood_name,
                "trial": trial,
                "seed": seed,
                "initial_temperature": t0,
                "cooling_rate": alpha,
                "initial_cost": result.initial_cost,
                "best_cost": result.cost,
                "gap_from_optimum_pct": gap(result.cost, optimum),
                "accepted_moves": result.accepted_moves,
                "worse_moves_accepted": result.worse_moves_accepted,
                "total_iterations": result.total_iterations,
                "execution_time_s": result.execution_time,
                "best_tour": format_tour(result.tour),
            })

            print(
                f"{trial:>7}{seed:>8}{result.initial_cost:>12.0f}"
                f"{result.cost:>12.0f}{result.worse_moves_accepted:>12}"
                f"{result.total_iterations:>12}{result.execution_time:>12.4f}"
            )

        stats = summarize(results)
        row = {
            "instance": name,
            "cities": instance.number_of_cities,
            "problem_type": info["type"],
            "known_optimum": optimum,
            "initialization": initialization_name,
            "neighborhood": neighborhood_name,
            "initial_temperature": t0,
            "cooling_rate": alpha,
            "average_initial_cost": mean(result.initial_cost for result in results),
            **stats,
            "best_gap_pct": gap(stats["best_cost"], optimum),
            "average_gap_pct": gap(stats["average_cost"], optimum),
        }
        summary_rows.append(row)

        graph_rows.append({
            "initialization": initialization_name,
            "known_optimum": optimum,
            "average_initial_cost": row["average_initial_cost"],
            "best_cost": row["best_cost"],
            "average_cost": row["average_cost"],
            "average_gap_pct": row["average_gap_pct"],
            "average_worse_moves_accepted": row["average_worse_moves_accepted"],
            "average_iterations": row["average_iterations"],
            "average_time_s": row["average_time_s"],
        })

        print(
            f"Summary: best={row['best_cost']:.0f}, "
            f"avg={row['average_cost']:.2f}, "
            f"worst={row['worst_cost']:.0f}, "
            f"avg gap={row['average_gap_pct']:.2f}%, "
            f"avg time={row['average_time_s']:.4f}s"
        )

    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "summary.csv", summary_rows)
    write_csv(folder / "graph_data.csv", graph_rows)

    selected = choose_named_strategy(
        summary_rows,
        "initialization",
        "random",
    )

    print(f"\nValidated Initialization: {selected}")
    return selected


# ============================================================
# FINAL CONFIGURATION
# ============================================================


def save_final_configuration(
    t0: float,
    alpha: float,
    initialization_name: str,
    neighborhood_name: str,
) -> None:
    write_csv(
        ROOT / "final_configuration" / "selected_parameters.csv",
        [{
            "initial_temperature": t0,
            "cooling_rate": alpha,
            "initialization": initialization_name,
            "neighborhood": neighborhood_name,
            "minimum_temperature": SAConfig.DEFAULT_MINIMUM_TEMPERATURE,
            "iterations_per_temperature": SAConfig.DEFAULT_ITERATIONS_PER_TEMPERATURE,
            "max_iterations": SAConfig.DEFAULT_MAX_ITERATIONS,
        }],
    )


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    instances = prepare_instances()
    reference = instances[REFERENCE_INSTANCE]

    # 1. Compare initialization methods using the required/default 2-opt
    # neighborhood and recommended/default numerical settings.
    initialization_name = experiment_4(
        REFERENCE_INSTANCE,
        reference,
    )

    # 2. With the selected initializer fixed, compare every neighborhood
    # generator that we implemented.
    neighborhood_name = experiment_5(
        REFERENCE_INSTANCE,
        reference,
        initialization_name,
    )

    # 3. Build the exact structural configuration that will be tuned.
    strategies = make_strategies(
        initialization_name,
        neighborhood_name,
    )

    # 4. Tune T0 while holding initializer + neighborhood fixed.
    selected_t0 = experiment_2(
        REFERENCE_INSTANCE,
        reference,
        initialization_name,
        neighborhood_name,
        strategies,
    )

    # 5. Tune alpha using the same initializer + neighborhood + T0.
    selected_alpha = experiment_3(
        REFERENCE_INSTANCE,
        reference,
        initialization_name,
        neighborhood_name,
        strategies,
        selected_t0,
    )

    # 6. Re-check initialization under the selected neighborhood and tuned
    # numerical parameters. Experiment 4 only compared initializers under
    # baseline 2-opt, so this is a final interaction check.
    validated_initialization = experiment_6(
        REFERENCE_INSTANCE,
        reference,
        neighborhood_name,
        selected_t0,
        selected_alpha,
    )

    # If the preferred initializer changes under the final neighborhood and
    # tuned numerical parameters, retune T0 and alpha once for that initializer.
    # This keeps the final numerical configuration consistent with the final
    # structural configuration.
    if validated_initialization != initialization_name:
        print(
            "\nFinal initializer validation changed the selected initializer "
            f"from {initialization_name} to {validated_initialization}."
        )
        print(
            "Retuning T0 and alpha once using the validated initializer. "
            "Experiment 2 and 3 CSV files will be replaced by the final "
            "retuned results."
        )

        initialization_name = validated_initialization
        strategies = make_strategies(
            initialization_name,
            neighborhood_name,
        )

        selected_t0 = experiment_2(
            REFERENCE_INSTANCE,
            reference,
            initialization_name,
            neighborhood_name,
            strategies,
        )

        selected_alpha = experiment_3(
            REFERENCE_INSTANCE,
            reference,
            initialization_name,
            neighborhood_name,
            strategies,
            selected_t0,
        )
    else:
        initialization_name = validated_initialization

    # 7. Save one complete final SA configuration.
    save_final_configuration(
        selected_t0,
        selected_alpha,
        initialization_name,
        neighborhood_name,
    )

    print("\n" + "=" * 60)
    print("FINAL SELECTED SA CONFIGURATION")
    print("=" * 60)
    print(f"Initial Temperature : {selected_t0:.0f}")
    print(f"Cooling Rate        : {selected_alpha:.3f}")
    print(f"Initialization      : {initialization_name}")
    print(f"Neighborhood        : {neighborhood_name}")
    print(f"Minimum Temperature : {SAConfig.DEFAULT_MINIMUM_TEMPERATURE}")
    print(f"Iterations / Temp   : {SAConfig.DEFAULT_ITERATIONS_PER_TEMPERATURE}")
    print(f"Maximum Iterations  : {SAConfig.DEFAULT_MAX_ITERATIONS}")

    # 8. Evaluate that exact final configuration on all five benchmarks.
    experiment_1(
        instances,
        selected_t0,
        selected_alpha,
        initialization_name,
        neighborhood_name,
        strategies,
    )

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"Results saved under:\n{ROOT}")


if __name__ == "__main__":
    main()
