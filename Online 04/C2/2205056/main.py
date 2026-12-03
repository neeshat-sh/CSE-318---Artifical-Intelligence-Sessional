from pathlib import Path
from statistics import mean

from models import SAConfig
from utils import read_input
from reporting import format_tour

from greedy import (
    greedy_tsp,
    multi_start_semi_greedy
)

# ============================================================
# SETTINGS
# ============================================================

BENCHMARK_DIR = Path(__file__).with_name("benchmark_instances")

INSTANCE_FILES = [
    "gr17.txt",
    "gr21.txt"
]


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

    
        ms_semi_greedy_result, costs = multi_start_semi_greedy(instance)
        print_summary(
                "MULTI START SEMI GREEDY with random rcl selection",
                costs
            )
        
        print(f"Best Tour: {format_tour(ms_semi_greedy_result.tour)}")
        
        greedy_result = greedy_tsp(instance)
        print()
        print(
            "ORIGINAL GREEDY with nearest neighbor cost: ",
            greedy_result.cost
        )
        print(
            "MULTI START SEMI GREEDY with random rcl selection cost: ",
            ms_semi_greedy_result.cost
        )


if __name__ == "__main__":
    main()