from typing import Literal
from dataclasses import dataclass


class TSPInstance:
    DEFAULT_STARTING_CITY: int = 0
    
    def __init__(
        self, number_of_cities: int, 
        cost_matrix: list[list[int]], 
        starting_city: int | None = None
    ):
        self.number_of_cities = number_of_cities
        self.starting_city = starting_city if starting_city is not None else self.DEFAULT_STARTING_CITY
        self.cost_matrix = cost_matrix
        
        
class SAConfig:
    DEFAULT_INITIAL_TEMPERATURE: float = 1000.0
    DEFAULT_COOLING_RATE: float = 0.995
    DEFAULT_MINIMUM_TEMPERATURE: float = 0.001
    DEFAULT_ITERATIONS_PER_TEMPERATURE: int = 100
    DEFAULT_MAX_ITERATIONS: int = 100000
    DEFAULT_RANDOM_SEED: int | None = None
    
    def __init__(
        self,
        initial_temperature: float | None = None,
        cooling_rate: float | None = None,
        minimum_temperature: float | None = None,
        iterations_per_temperature: int | None = None,
        max_iterations: int | None = None,
        random_seed: int | None = None,
    ):
        self.initial_temperature = (
            initial_temperature
            if initial_temperature is not None
            else self.DEFAULT_INITIAL_TEMPERATURE
        )

        self.cooling_rate = (
            cooling_rate
            if cooling_rate is not None
            else self.DEFAULT_COOLING_RATE
        )

        self.minimum_temperature = (
            minimum_temperature
            if minimum_temperature is not None
            else self.DEFAULT_MINIMUM_TEMPERATURE
        )

        self.iterations_per_temperature = (
            iterations_per_temperature
            if iterations_per_temperature is not None
            else self.DEFAULT_ITERATIONS_PER_TEMPERATURE
        )

        self.max_iterations = (
            max_iterations
            if max_iterations is not None
            else self.DEFAULT_MAX_ITERATIONS
        )

        self.random_seed = (
            random_seed
            if random_seed is not None
            else self.DEFAULT_RANDOM_SEED
        )
        
        assert self.initial_temperature > 0
        assert self.minimum_temperature > 0
        assert self.minimum_temperature < self.initial_temperature
        assert 0 < self.cooling_rate < 1
        assert self.iterations_per_temperature > 0
        assert self.max_iterations > 0
        
        
@dataclass(frozen=True)
class AlgorithmResult:
    algorithm_name: str
    tour: list[int]
    cost: float 
    execution_time: float
    
@dataclass(frozen=True)
class SAResult(AlgorithmResult):
    initial_tour: list[int]
    initial_cost: float 
    
    total_iterations: int 
    accepted_moves: int 
    worse_moves_accepted: int 
    
    initial_temperature: float 
    final_temperature: float
    cooling_rate: float 
    
    reheat_count: int
    