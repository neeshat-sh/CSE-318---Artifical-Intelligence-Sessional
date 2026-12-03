from typing import Callable
from time import perf_counter

from models import TSPInstance, AlgorithmResult
from utils import calculate_tour_cost, validate_tour


CitySelector = Callable[
    [TSPInstance, int, set[int]],
    int
]


def choose_nearest_unvisited_city(
    instance: TSPInstance,
    current_city: int,
    visited: set[int]
) -> int:
    min_cost: float = float('inf')
    nearest_city: int | None = None
    for candidate_city in range(instance.number_of_cities):
        if candidate_city in visited:
            continue
        
        cost = instance.cost_matrix[current_city][candidate_city]
        
        if cost < min_cost:
            min_cost = cost
            nearest_city = candidate_city
    
    assert nearest_city is not None
    return nearest_city
        

def greedy_tsp(
    instance: TSPInstance,
    city_selector: CitySelector = choose_nearest_unvisited_city
) -> AlgorithmResult:
    start_time = perf_counter()
    
    start_city = instance.starting_city

    tour = [start_city]
    visited = {start_city}
    current_city = start_city

    while len(visited) < instance.number_of_cities:
        next_city = city_selector(
            instance,
            current_city,
            visited
        )

        tour.append(next_city)
        visited.add(next_city)
        current_city = next_city

    assert validate_tour(instance, tour)

    cost = calculate_tour_cost(instance, tour)

    execution_time = perf_counter() - start_time
    
    return AlgorithmResult(
        algorithm_name="Greedy",
        tour=tour,
        cost=cost,
        execution_time=execution_time
    )
            
            
            
            
            