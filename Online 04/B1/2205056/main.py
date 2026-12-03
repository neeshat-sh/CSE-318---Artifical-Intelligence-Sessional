from pathlib import Path
from statistics import mean

from models import SAConfig
from utils import read_input

from simulated_annealing import (
    simulated_annealing
)

from sa_strategies import (
    DEFAULT_SA_STRATEGIES,
    MODIFIED_SA_STRATEGIES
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


# ============================================================
# RUN ALGORITHM 5 TIMES
# ============================================================

def run_five_times(instance, algorithm, strategies):

    costs = []
    accepted_moves = []
    worse_moves_accepted = []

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
        accepted_moves.append(result.accepted_moves)
        worse_moves_accepted.append(result.worse_moves_accepted)

    return costs, accepted_moves, worse_moves_accepted


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(name, costs, accepted_moves, worse_moves_accepted):

    print(name)
    print("Costs:", costs)
    print("Best:", min(costs))
    print("Average:", mean(costs))
    print("Worst:", max(costs))
    print("Accepted moves: ", accepted_moves)
    print("Worse moves accepted: ", worse_moves_accepted)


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

        
        original_costs, original_accepted, original_worse = run_five_times(
                instance,
                simulated_annealing,
                DEFAULT_SA_STRATEGIES
            )


        print()
        print_summary(
            "ORIGINAL SA",
            original_costs,
            original_accepted,
            original_worse
        )

        modified_costs, modified_accepted, modified_worse = run_five_times(
            instance,
            simulated_annealing,
            MODIFIED_SA_STRATEGIES
        )

        print()

        print_summary(
            "MODIFIED SA",
            modified_costs,
            modified_accepted,
            modified_worse
        )


if __name__ == "__main__":
    main()