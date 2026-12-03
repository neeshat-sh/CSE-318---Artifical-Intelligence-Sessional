from typing import Callable
from time import perf_counter

import random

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


def choose_random_city_from_rcl(
    instance: TSPInstance,
    current_city: int,
    visited: set[int],
    k: int = 7
):
    unvisited_cities = []

    for city in range(instance.number_of_cities):
        if city in visited:
            continue

        cost = instance.cost_matrix[current_city][city]

        unvisited_cities.append(
            (city, cost)
        )

    sorted_cities = sorted(
        unvisited_cities,
        key=lambda x: x[1]
    )

    rcl = sorted_cities[:k]

    city, _ = random.choice(rcl)

    return city

   
def semi_greedy_tsp(
    instance: TSPInstance,
    city_selector: CitySelector = choose_random_city_from_rcl
):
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
        algorithm_name="Semi Greedy",
        tour=tour,
        cost=cost,
        execution_time=execution_time
    )
        
def multi_start_semi_greedy(
    instance: TSPInstance,
    k: int = 7,
    R: int = 13
):
    start_time = perf_counter()

    best_tour = None 
    best_cost = None
    
    costs = []
    
    for seed in range(R):
        random.seed(seed)
        
        result = semi_greedy_tsp(instance)
        
        costs.append(result.cost)
        
        if best_cost is None or result.cost < best_cost:
            best_tour = result.tour
            best_cost = result.cost
    
    execution_time = perf_counter() - start_time
     
    return AlgorithmResult(
            algorithm_name="Multi-Start Semi Greedy",
            tour=best_tour,
            cost=best_cost,
            execution_time=execution_time
        ), costs
        
        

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

        
       
        
            
            
            