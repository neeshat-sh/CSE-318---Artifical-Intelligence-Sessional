# ============================================================
# IMPORTS
# ============================================================

import csv
import math
import random

from pathlib import Path
from statistics import mean
from time import perf_counter
from dataclasses import dataclass
from typing import Callable, Literal


# Models
from models import (
    TSPInstance,
    SAConfig,
    AlgorithmResult,
    SAResult,
)


# Utilities
from utils import (
    read_input,
    calculate_tour_cost,
    validate_tour,
)


# Reporting
from reporting import (
    format_tour,
    print_result,
    calculate_improvement,
    print_comparison,
)


# Greedy
from greedy import (
    CitySelector,
    choose_nearest_unvisited_city,
    greedy_tsp,
)


# Simulated Annealing strategies
from sa_strategies import (
    TourInitializer,
    NeighborGenerator,
    AcceptanceRule,
    CoolingSchedule,

    greedy_initializer,
    generate_random_tour,
    random_initializer,

    two_opt_neighbor,
    swap_neighbor,
    insertion_neighbor,
    NEIGHBOR_OPERATORS,
    random_neighbor,

    metropolis_acceptance,
    geometric_cooling,

    SAStrategies,
    DEFAULT_SA_STRATEGIES,
)


# Simulated Annealing
from simulated_annealing import (
    simulated_annealing,
)


# ============================================================
# SETTINGS 
# ============================================================

BENCHMARK_DIR = Path(__file__).with_name("benchmark_instances")

INSTANCE_FILES = [
    "gr17.txt",
    "gr21.txt",
]

SEEDS = [11, 22, 33, 44, 55]

T0 = 1000.0
ALPHA = 0.995
TMIN = 0.001
ITERATIONS_PER_TEMPERATURE = 100
MAX_ITERATIONS = 100000

PRINT_EACH_RUN = True
PRINT_BEST_TOUR = True

# Turn this on for comparison.
COMPARE_WITH_BASELINE = False

# True  -> run the baseline for every seed.
# False -> run deterministic / fixed baseline only once.
BASELINE_REPEATED = False


# ============================================================
# COMMON BUILDERS
# ============================================================

def make_config(seed):
    return SAConfig(
        initial_temperature=T0,
        cooling_rate=ALPHA,
        minimum_temperature=TMIN,
        iterations_per_temperature=ITERATIONS_PER_TEMPERATURE,
        max_iterations=MAX_ITERATIONS,
        random_seed=seed,
    )


def make_strategies():
    return SAStrategies(
        initializer=random_initializer,
        neighbor_generator=two_opt_neighbor,
        acceptance_rule=metropolis_acceptance,
        cooling_schedule=geometric_cooling,
    )


# ============================================================
# LAB EDIT AREA
# ============================================================
#
# Return either:
#
#     result
#
# or, if there are extra reporting values:
#
#     result, {
#         "reheats": reheat_count,
#         "some_other_counter": value,
#     }
#
# ============================================================

def run_candidate(instance, seed):
    random.seed(seed)

    config = make_config(seed)
    strategies = make_strategies()

    result = simulated_annealing(
        instance,
        config,
        strategies,
    )

    return result


def run_baseline(instance, seed):
    """
    Used only when COMPARE_WITH_BASELINE = True.
    """
    return greedy_tsp(instance)


# ============================================================
# GENERIC RUNNER
# ============================================================

def normalize_output(output):
    """
    Converts either:
        result
    or:
        (result, {"extra_metric": value})
    into one common form.
    """
    if (
        isinstance(output, tuple)
        and len(output) == 2
        and isinstance(output[1], dict)
    ):
        result, extras = output
        return result, extras

    return output, {}


def run_repeated(instance, runner, seeds):
    records = []

    for trial, seed in enumerate(seeds, 1):
        output = runner(instance, seed)
        result, extras = normalize_output(output)

        records.append({
            "trial": trial,
            "seed": seed,
            "result": result,
            "extras": extras,
        })

    return records


# ============================================================
# GENERIC REPORTING
# ============================================================

def print_summary(name, records):
    results = [record["result"] for record in records]
    costs = [result.cost for result in results]

    print(f"\n{name}")
    print("-" * len(name))

    if PRINT_EACH_RUN:
        for record in records:
            result = record["result"]
            extras = record["extras"]

            line = (
                f"Run {record['trial']}: "
                f"seed={record['seed']}, "
                f"cost={result.cost}"
            )

            if hasattr(result, "accepted_moves"):
                line += f", accepted={result.accepted_moves}"

            if hasattr(result, "worse_moves_accepted"):
                line += f", worse_accepted={result.worse_moves_accepted}"

            for key, value in extras.items():
                line += f", {key}={value}"

            print(line)

    print("Costs:", costs)
    print("Best:", min(costs))
    print("Average:", mean(costs))
    print("Worst:", max(costs))

    # Automatically report common SA counters when available.
    for attribute, label in [
        ("accepted_moves", "Accepted moves"),
        ("worse_moves_accepted", "Worse-accepted moves"),
    ]:
        if all(hasattr(result, attribute) for result in results):
            values = [getattr(result, attribute) for result in results]
            print(f"{label} per run:", values)
            print(f"Total {label.lower()}:", sum(values))

    # Automatically report any custom counters returned in extras.
    extra_keys = set()
    for record in records:
        extra_keys.update(record["extras"].keys())

    for key in sorted(extra_keys):
        values = [
            record["extras"].get(key)
            for record in records
        ]
        print(f"{key} per run:", values)

    best_result = min(results, key=lambda result: result.cost)

    if PRINT_BEST_TOUR and hasattr(best_result, "tour"):
        print("Best Tour:", format_tour(best_result.tour))

    return best_result


def print_comparison(candidate_best, baseline_best):
    print("\nCOMPARISON")
    print("----------")
    print("Baseline best cost:", baseline_best.cost)
    print("Candidate best cost:", candidate_best.cost)

    improvement = (
        (baseline_best.cost - candidate_best.cost)
        / baseline_best.cost
        * 100
    )

    print(f"Improvement: {improvement:.2f}%")


# ============================================================
# MAIN
# ============================================================

def main():
    for filename in INSTANCE_FILES:
        path = BENCHMARK_DIR / filename
        instance = read_input(str(path))

        print("\n========================================")
        print("INSTANCE:", filename)
        print("Cities:", instance.number_of_cities)
        print("========================================")

        candidate_records = run_repeated(
            instance,
            run_candidate,
            SEEDS,
        )

        candidate_best = print_summary(
            "CANDIDATE / MODIFIED ALGORITHM",
            candidate_records,
        )

        if COMPARE_WITH_BASELINE:
            baseline_seeds = (
                SEEDS
                if BASELINE_REPEATED
                else SEEDS[:1]
            )

            baseline_records = run_repeated(
                instance,
                run_baseline,
                baseline_seeds,
            )

            baseline_best = print_summary(
                "BASELINE / ORIGINAL ALGORITHM",
                baseline_records,
            )

            print_comparison(
                candidate_best,
                baseline_best,
            )


if __name__ == "__main__":
    main()
