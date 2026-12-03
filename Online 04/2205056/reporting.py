from models import AlgorithmResult, SAResult


def format_tour(tour: list[int]) -> str:
    complete_tour = tour + [tour[0]]
    return " -> ".join(map(str, complete_tour))


def print_result(result: AlgorithmResult) -> None:
    print(f"---------- {result.algorithm_name.upper()} ----------")

    if isinstance(result, SAResult):
        print(f"Initial Tour: {format_tour(result.initial_tour)}")
        print(f"Initial Cost: {result.initial_cost}")

        print(f"Best Tour Found: {format_tour(result.tour)}")
        print(f"Best Cost: {result.cost}")

        print(f"Initial Temperature: {result.initial_temperature}")
        print(f"Final Temperature: {result.final_temperature}")
        print(f"Cooling Rate: {result.cooling_rate}")
        print(f"Total Iterations: {result.total_iterations}")
        print(f"Accepted Moves: {result.accepted_moves}")
        print(f"Worse Moves Accepted: {result.worse_moves_accepted}")
    else:
        print(f"Tour: {format_tour(result.tour)}")
        print(f"Total Cost: {result.cost}")

    print(f"Execution Time: {result.execution_time:.6f} seconds")
    
    
def calculate_improvement(
    greedy_cost: float,
    sa_cost: float
) -> float:
    return (
        (greedy_cost - sa_cost)
        / greedy_cost
        * 100
    )    
        
def print_comparison(
    greedy_result: AlgorithmResult,
    sa_result: SAResult
) -> None:
    print("---------- COMPARISON ----------")

    print(f"Greedy Cost: {greedy_result.cost}")
    print(f"Simulated Annealing Cost: {sa_result.cost}")

    improvement = calculate_improvement(
        greedy_result.cost,
        sa_result.cost
    )

    print(f"Improvement: {improvement:.2f}%")

    if sa_result.cost < greedy_result.cost:
        print("Best Method: Simulated Annealing")

    elif greedy_result.cost < sa_result.cost:
        print("Best Method: Greedy")

    else:
        print("Both methods produced the same cost.")