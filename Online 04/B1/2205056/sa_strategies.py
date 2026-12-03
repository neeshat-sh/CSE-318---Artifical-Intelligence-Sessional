import random
import math
from typing import Callable
from dataclasses import dataclass

from models import TSPInstance, SAConfig
from greedy import greedy_tsp
from utils import calculate_tour_cost, validate_tour

TourInitializer = Callable[
    [TSPInstance],
    tuple[list[int], float]
]

NeighborGenerator = Callable[
    [TSPInstance, list[int]],
    list[int]
]

AcceptanceRule = Callable[
    [float, float, float],
    bool
]

CoolingSchedule = Callable[
    [float, SAConfig],
    float
]


################################################## initialization strategies ##################################################
def greedy_initializer(
    instance: TSPInstance
) -> tuple[list[int], float]:

    result = greedy_tsp(instance)

    return result.tour.copy(), result.cost


def generate_random_tour(
    instance: TSPInstance
) -> list[int]:
    
    tour = [city for city in range(instance.number_of_cities)]
    tour.remove(instance.starting_city)
    random.shuffle(tour)
    tour.insert(0, instance.starting_city)

    assert validate_tour(instance, tour)
    return tour

def random_initializer(
    instance: TSPInstance
) -> tuple[list[int], float]:
    tour = generate_random_tour(instance)
    cost = calculate_tour_cost(instance, tour)

    return tour, cost


################################################## neighborhood strategies ##################################################
def two_opt_neighbor(
    instance: TSPInstance, 
    tour: list[int]
) -> list[int]:
    
    neighbor = tour.copy()
    
    if instance.number_of_cities < 3:
        return neighbor
    
    i, j = random.sample(
            range(1, instance.number_of_cities), 
            2
        )
    
    if i > j:
        i, j = j, i
        
    neighbor[i:j + 1] = neighbor[i:j + 1][::-1]
    assert validate_tour(instance, neighbor)
    return neighbor

def swap_neighbor(
    instance: TSPInstance, 
    tour: list[int]
) -> list[int]:
    neighbor = tour.copy()
        
    if instance.number_of_cities < 3:
        return neighbor
        
    i, j = random.sample(
        range(1, instance.number_of_cities), 
        2
    )
        
    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
    assert validate_tour(instance, neighbor)
    return neighbor

def insertion_neighbor(
    instance: TSPInstance, 
    tour: list[int]
) -> list[int]:
    neighbor = tour.copy()
    
    if instance.number_of_cities < 3:
        return neighbor
    
    from_index, to_index = random.sample(
            range(1, instance.number_of_cities), 
            2
        )
    
    city = neighbor.pop(from_index)
    neighbor.insert(to_index, city)
    assert validate_tour(instance, neighbor)
    return neighbor


def three_opt_neighbor(
    instance: TSPInstance, 
    tour: list[int]
) -> list[int]:
    
    neighbor = tour.copy()
    
    if instance.number_of_cities < 4:
        return neighbor
    
    i, j, k = sorted(
            random.sample(
                range(1, instance.number_of_cities), 
                3
            )
        )
        
    neighbor[i:j] = neighbor[i:j][::-1]
    neighbor[j:k] = neighbor[j:k][::-1]
    
    assert validate_tour(instance, neighbor)
    return neighbor



NEIGHBOR_OPERATORS: tuple[NeighborGenerator, ...] = (
    two_opt_neighbor,
    swap_neighbor,
    insertion_neighbor
)

def random_neighbor(
    instance: TSPInstance, 
    tour: list[int]
) -> list[int]:
    operator = random.choice(NEIGHBOR_OPERATORS)
    
    return operator(instance, tour)


################################################## acceptance strategies ##################################################
def metropolis_acceptance(
    current_cost: float,
    new_cost: float,
    temperature: float
) -> bool:
    delta = new_cost - current_cost
    
    if delta <= 0:
        return True 
    
    acceptance_probability = math.exp(-delta / temperature)
    
    return random.random() < acceptance_probability


################################################## cooling strategies ##################################################
def geometric_cooling(
    temperature: float,
    config: SAConfig
) -> float:
    return temperature * config.cooling_rate


#################################################### strategy bundle ####################################################
@dataclass(frozen=True)
class SAStrategies:
    initializer: TourInitializer
    neighbor_generator: NeighborGenerator
    acceptance_rule: AcceptanceRule
    cooling_schedule: CoolingSchedule

########################################## default configuration of strategies ##########################################
DEFAULT_SA_STRATEGIES = SAStrategies(
    initializer=random_initializer,
    neighbor_generator=two_opt_neighbor,
    acceptance_rule=metropolis_acceptance,
    cooling_schedule=geometric_cooling
)

MODIFIED_SA_STRATEGIES = SAStrategies(
    initializer=random_initializer,
    neighbor_generator=three_opt_neighbor,
    acceptance_rule=metropolis_acceptance,
    cooling_schedule=geometric_cooling
)