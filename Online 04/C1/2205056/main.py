from pathlib import Path
from statistics import mean

from models import SAConfig
from utils import read_input

from simulated_annealing import (
    simulated_annealing,
)

from sa_strategies import (
    SAStrategies,
    random_initializer,
    two_opt_neighbor,
    metropolis_acceptance,
    geometric_cooling
)


# ============================================================
# SETTINGS
# ============================================================

BENCHMARK_DIR = Path(__file__).with_name("benchmark_instances")

INSTANCE_FILES = [
    # "gr17.txt",
    "gr21.txt"
]

SEEDS = [11, 22, 33, 44, 55]


# ============================================================
# RUN ALGORITHM 5 TIMES
# ============================================================

def run_five_times(instance, algorithm, strategies):

    costs = []
    reheat_counts = []
    total_iterations = 0

    for seed in SEEDS:

        config = SAConfig(
            initial_temperature=1000.0,
            cooling_rate=0.995,
            minimum_temperature=0.001,
            iterations_per_temperature=100,
            max_iterations=100000,
            random_seed=seed
        )

        result = algorithm(
            instance,
            config,
            strategies
        )

        costs.append(result.cost)
        reheat_counts.append(result.reheat_count)
        total_iterations = result.total_iterations

    return costs, reheat_counts, total_iterations


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(name, costs, reheat_counts, total_iterations):

    print(name)
    print("Iterations:", total_iterations)
    print("Costs:", costs)
    print("Best:", min(costs))
    print("Average:", mean(costs))
    print("Worst:", max(costs))
    print("Reheat Counts: ", reheat_counts)
    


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


        strategies = SAStrategies(
            initializer=random_initializer,
            neighbor_generator=two_opt_neighbor,
            acceptance_rule=metropolis_acceptance,
            cooling_schedule=geometric_cooling,
            S=5,
            R=3
        )

        costs, reheat_counts, total_iterations = run_five_times(
            instance,
            simulated_annealing,
            strategies
        )

        print()
        print_summary(
            "MODIFIED SA",
            costs,
            reheat_counts,
            total_iterations
        )


if __name__ == "__main__":
    main()