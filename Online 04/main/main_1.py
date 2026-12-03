from pathlib import Path
from statistics import mean

from models import SAConfig
from utils import read_input

from simulated_annealing import (
    simulated_annealing,
    simulated_annealing_modified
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
    "gr17.txt",
    "gr21.txt"
]

SEEDS = [11, 22, 33, 44, 55]

WINDOW_SIZES = [5, 10]


# ============================================================
# RUN ALGORITHM 5 TIMES
# ============================================================

def run_five_times(instance, algorithm, strategies):

    costs = []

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

    return costs


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(name, costs):

    print(name)
    print("Costs:", costs)
    print("Best:", min(costs))
    print("Average:", mean(costs))
    print("Worst:", max(costs))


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

        # ----------------------------------------------------
        # Original SA
        # W does not affect the original algorithm
        # ----------------------------------------------------

        original_strategies = SAStrategies(
            initializer=random_initializer,
            neighbor_generator=two_opt_neighbor,
            acceptance_rule=metropolis_acceptance,
            cooling_schedule=geometric_cooling,
            W=5
        )

        original_costs = run_five_times(
            instance,
            simulated_annealing,
            original_strategies
        )

        print()
        print_summary(
            "ORIGINAL SA (fixed alpha = 0.995)",
            original_costs
        )

        # ----------------------------------------------------
        # SA for W = 5 and W = 10
        # ----------------------------------------------------

        for W in WINDOW_SIZES:

            strategies = SAStrategies(
                initializer=random_initializer,
                neighbor_generator=two_opt_neighbor,
                acceptance_rule=metropolis_acceptance,
                cooling_schedule=geometric_cooling,
                W=W
            )

            modified_costs = run_five_times(
                instance,
                simulated_annealing_modified,
                strategies
            )

            print()

            print_summary(
                f"MODIFIED SA (W = {W})",
                modified_costs
            )


if __name__ == "__main__":
    main()