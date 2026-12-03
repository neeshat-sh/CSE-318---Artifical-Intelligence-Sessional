from models import TSPInstance

def calculate_tour_cost(
    instance: TSPInstance, 
    tour: list[int]
) -> float:
    cost: float = 0
    
    for current_city, next_city in zip(tour, tour[1:]):
        cost += instance.cost_matrix[current_city][next_city]
        
    cost += instance.cost_matrix[tour[-1]][tour[0]]
    return cost


def validate_tour(
    instance: TSPInstance, 
    tour: list[int]
) -> bool:
    if len(tour) != instance.number_of_cities:
        return False

    if tour[0] != instance.starting_city:
        return False

    expected_cities = set(range(instance.number_of_cities))
    
    if set(tour) != expected_cities:
        return False

    return True 


def read_input(
    file_path: str,
    starting_city: int | None = None
) -> TSPInstance:

    with open(file_path, "r") as file:
        number_of_cities = int(file.readline().strip())

        cost_matrix = []

        for _ in range(number_of_cities):
            row = list(map(int, file.readline().split()))
            cost_matrix.append(row)

    assert all(
        len(row) == number_of_cities
        for row in cost_matrix
    )

    return TSPInstance(
        number_of_cities=number_of_cities,
        cost_matrix=cost_matrix,
        starting_city=starting_city
    )