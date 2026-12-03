import random
from time import perf_counter

from models import TSPInstance, SAConfig, SAResult
from utils import calculate_tour_cost
from sa_strategies import (
    SAStrategies,
    DEFAULT_SA_STRATEGIES
)

def simulated_annealing(
    instance: TSPInstance,
    config: SAConfig,
    strategies: SAStrategies = DEFAULT_SA_STRATEGIES
) -> SAResult:
    start_time = perf_counter()
    
    if config.random_seed is not None:
        random.seed(config.random_seed)
        
    initial_tour, initial_cost = strategies.initializer(instance)
        
    current_tour = initial_tour.copy()
    current_cost = initial_cost
    
    best_tour = initial_tour.copy()
    best_cost = initial_cost
    
    temperature = config.initial_temperature
    
    total_iterations = 0
    accepted_moves = 0
    worse_moves_accepted = 0
    
    stagnation = 0
    reheatCount = 0
    
    while (
        # temperature > config.minimum_temperature
        # and 
        total_iterations < config.max_iterations
    ):
        # for _ in range(config.iterations_per_temperature):
        #     if total_iterations >= config.max_iterations:
        #         break
        
        improved = False
        
        neighbor_tour = strategies.neighbor_generator(
                            instance,
                            current_tour
                        )
        neighbor_cost = calculate_tour_cost(instance, neighbor_tour)
        
        is_worse_move = neighbor_cost > current_cost
        
        if strategies.acceptance_rule(
            current_cost,
            neighbor_cost,
            temperature
        ):
            accepted_moves += 1
            if is_worse_move:
                worse_moves_accepted += 1
                
            current_tour = neighbor_tour
            current_cost = neighbor_cost
            
            if current_cost < best_cost:
                best_tour = current_tour.copy()
                best_cost = current_cost
                improved = True
                
        if improved:
            stagnation = 0
        else:
            stagnation += 1
            
        total_iterations += 1
        
        if stagnation >= strategies.S and reheatCount < strategies.R:
            temperature = config.initial_temperature / 2
            reheatCount += 1
                
            stagnation = 0
        else:    
            temperature = strategies.cooling_schedule(
                            temperature,
                            config
                        )
        
    execution_time = perf_counter() - start_time
    
    return SAResult(
        algorithm_name="Simulated Annealing",

        tour=best_tour,
        cost=best_cost,
        execution_time=execution_time,

        initial_tour=initial_tour,
        initial_cost=initial_cost,

        total_iterations=total_iterations,
        accepted_moves=accepted_moves,
        worse_moves_accepted=worse_moves_accepted,

        initial_temperature=config.initial_temperature,
        final_temperature=temperature,
        cooling_rate=config.cooling_rate,
        
        reheat_count=reheatCount
    )
    
    
    
    