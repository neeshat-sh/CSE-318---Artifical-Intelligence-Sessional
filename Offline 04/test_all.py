import io
import os
import tempfile
import unittest

from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

from models import (
    TSPInstance,
    SAConfig,
    AlgorithmResult,
    SAResult,
)

from utils import (
    calculate_tour_cost,
    validate_tour,
    read_input,
)

from greedy import (
    choose_nearest_unvisited_city,
    greedy_tsp,
)

from sa_strategies import (
    generate_random_tour,
    random_initializer,
    greedy_initializer,

    two_opt_neighbor,
    swap_neighbor,
    insertion_neighbor,
    random_neighbor,

    metropolis_acceptance,
    geometric_cooling,

    SAStrategies,
    DEFAULT_SA_STRATEGIES,
)

from simulated_annealing import simulated_annealing

from reporting import (
    format_tour,
    print_result,
    print_comparison,
)


# ============================================================
# TEST INSTANCES
# ============================================================

SAMPLE_1_MATRIX = [
    [0, 10, 15, 20, 25],
    [10, 0, 35, 25, 17],
    [15, 35, 0, 30, 28],
    [20, 25, 30, 0, 22],
    [25, 17, 28, 22, 0],
]


SAMPLE_2_MATRIX = [
    [0, 12, 10, 19, 8, 14],
    [12, 0, 3, 7, 2, 11],
    [10, 3, 0, 6, 20, 9],
    [19, 7, 6, 0, 4, 5],
    [8, 2, 20, 4, 0, 13],
    [14, 11, 9, 5, 13, 0],
]


ASYMMETRIC_MATRIX = [
    [0, 1, 9],
    [4, 0, 2],
    [3, 8, 0],
]


def make_sample_1(
    starting_city: int | None = None
) -> TSPInstance:

    return TSPInstance(
        number_of_cities=5,
        cost_matrix=SAMPLE_1_MATRIX,
        starting_city=starting_city,
    )


def make_sample_2() -> TSPInstance:

    return TSPInstance(
        number_of_cities=6,
        cost_matrix=SAMPLE_2_MATRIX,
    )


# ============================================================
# TSPInstance TESTS
# ============================================================

class TestTSPInstance(unittest.TestCase):

    def test_default_starting_city(self):
        instance = make_sample_1()

        self.assertEqual(instance.starting_city, 0)


    def test_custom_starting_city(self):
        instance = make_sample_1(starting_city=3)

        self.assertEqual(instance.starting_city, 3)


    def test_number_of_cities_stored_correctly(self):
        instance = make_sample_1()

        self.assertEqual(instance.number_of_cities, 5)


    def test_cost_matrix_stored_correctly(self):
        instance = make_sample_1()

        self.assertEqual(
            instance.cost_matrix[1][4],
            17,
        )


# ============================================================
# SAConfig TESTS
# ============================================================

class TestSAConfig(unittest.TestCase):

    def test_default_values(self):
        config = SAConfig()

        self.assertEqual(
            config.initial_temperature,
            SAConfig.DEFAULT_INITIAL_TEMPERATURE,
        )

        self.assertEqual(
            config.cooling_rate,
            SAConfig.DEFAULT_COOLING_RATE,
        )

        self.assertEqual(
            config.minimum_temperature,
            SAConfig.DEFAULT_MINIMUM_TEMPERATURE,
        )

        self.assertEqual(
            config.iterations_per_temperature,
            SAConfig.DEFAULT_ITERATIONS_PER_TEMPERATURE,
        )

        self.assertEqual(
            config.max_iterations,
            SAConfig.DEFAULT_MAX_ITERATIONS,
        )

        self.assertEqual(
            config.random_seed,
            SAConfig.DEFAULT_RANDOM_SEED,
        )


    def test_single_override(self):
        config = SAConfig(
            cooling_rate=0.9
        )

        self.assertEqual(
            config.cooling_rate,
            0.9,
        )

        self.assertEqual(
            config.initial_temperature,
            SAConfig.DEFAULT_INITIAL_TEMPERATURE,
        )


    def test_multiple_overrides(self):
        config = SAConfig(
            initial_temperature=5000,
            cooling_rate=0.95,
            max_iterations=1234,
            random_seed=42,
        )

        self.assertEqual(
            config.initial_temperature,
            5000,
        )

        self.assertEqual(
            config.cooling_rate,
            0.95,
        )

        self.assertEqual(
            config.max_iterations,
            1234,
        )

        self.assertEqual(
            config.random_seed,
            42,
        )


# ============================================================
# RESULT MODEL TESTS
# ============================================================

class TestResultModels(unittest.TestCase):

    def test_algorithm_result(self):
        result = AlgorithmResult(
            algorithm_name="Test",
            tour=[0, 1, 2],
            cost=10,
            execution_time=0.1,
        )

        self.assertEqual(result.cost, 10)
        self.assertEqual(result.tour, [0, 1, 2])


    def test_sa_result_is_algorithm_result(self):
        result = SAResult(
            algorithm_name="SA",
            tour=[0, 1, 2],
            cost=10,
            execution_time=0.1,

            initial_tour=[0, 2, 1],
            initial_cost=20,

            total_iterations=100,
            accepted_moves=50,
            worse_moves_accepted=10,

            initial_temperature=1000,
            final_temperature=1,
            cooling_rate=0.995,
        )

        self.assertIsInstance(
            result,
            AlgorithmResult,
        )


    def test_result_is_frozen(self):
        result = AlgorithmResult(
            algorithm_name="Test",
            tour=[0, 1],
            cost=5,
            execution_time=0,
        )

        with self.assertRaises(FrozenInstanceError):
            result.cost = 100


# ============================================================
# calculate_tour_cost TESTS
# ============================================================

class TestCalculateTourCost(unittest.TestCase):

    def test_sample_1_known_cost(self):
        instance = make_sample_1()

        tour = [0, 1, 4, 3, 2]

        self.assertEqual(
            calculate_tour_cost(instance, tour),
            94,
        )


    def test_return_to_start_is_included(self):
        instance = TSPInstance(
            3,
            [
                [0, 10, 100],
                [10, 0, 20],
                [30, 20, 0],
            ],
        )

        # 0 -> 1 -> 2 -> 0
        # 10 + 20 + 30 = 60

        self.assertEqual(
            calculate_tour_cost(
                instance,
                [0, 1, 2],
            ),
            60,
        )


    def test_asymmetric_matrix_direction_matters(self):
        instance = TSPInstance(
            3,
            ASYMMETRIC_MATRIX,
        )

        # 0 -> 1 -> 2 -> 0
        # 1 + 2 + 3 = 6

        self.assertEqual(
            calculate_tour_cost(
                instance,
                [0, 1, 2],
            ),
            6,
        )

        # 0 -> 2 -> 1 -> 0
        # 9 + 8 + 4 = 21

        self.assertEqual(
            calculate_tour_cost(
                instance,
                [0, 2, 1],
            ),
            21,
        )


    def test_nonzero_starting_city(self):
        instance = make_sample_1(
            starting_city=2
        )

        tour = [2, 0, 1, 4, 3]

        self.assertEqual(
            calculate_tour_cost(
                instance,
                tour,
            ),
            94,
        )


# ============================================================
# validate_tour TESTS
# ============================================================

class TestValidateTour(unittest.TestCase):

    def setUp(self):
        self.instance = make_sample_1()


    def test_valid_tour(self):
        self.assertTrue(
            validate_tour(
                self.instance,
                [0, 4, 3, 2, 1],
            )
        )


    def test_duplicate_city(self):
        self.assertFalse(
            validate_tour(
                self.instance,
                [0, 1, 2, 3, 3],
            )
        )


    def test_missing_city(self):
        self.assertFalse(
            validate_tour(
                self.instance,
                [0, 1, 2, 3],
            )
        )


    def test_wrong_starting_city(self):
        self.assertFalse(
            validate_tour(
                self.instance,
                [1, 0, 2, 3, 4],
            )
        )


    def test_out_of_range_city(self):
        self.assertFalse(
            validate_tour(
                self.instance,
                [0, 1, 2, 3, 99],
            )
        )


    def test_negative_city(self):
        self.assertFalse(
            validate_tour(
                self.instance,
                [0, 1, 2, 3, -1],
            )
        )


    def test_custom_starting_city(self):
        instance = make_sample_1(
            starting_city=3
        )

        self.assertTrue(
            validate_tour(
                instance,
                [3, 0, 1, 2, 4],
            )
        )


# ============================================================
# read_input TESTS
# ============================================================

class TestReadInput(unittest.TestCase):

    def create_temp_input(
        self,
        contents: str,
    ) -> str:

        file = tempfile.NamedTemporaryFile(
            mode="w",
            delete=False,
        )

        file.write(contents)
        file.close()

        self.addCleanup(
            lambda: os.path.exists(file.name)
            and os.remove(file.name)
        )

        return file.name


    def test_read_sample_1(self):
        path = self.create_temp_input(
            """5
0 10 15 20 25
10 0 35 25 17
15 35 0 30 28
20 25 30 0 22
25 17 28 22 0
"""
        )

        instance = read_input(path)

        self.assertEqual(
            instance.number_of_cities,
            5,
        )

        self.assertEqual(
            instance.starting_city,
            0,
        )

        self.assertEqual(
            instance.cost_matrix,
            SAMPLE_1_MATRIX,
        )


    def test_read_with_custom_start(self):
        path = self.create_temp_input(
            """3
0 1 2
1 0 3
2 3 0
"""
        )

        instance = read_input(
            path,
            starting_city=2,
        )

        self.assertEqual(
            instance.starting_city,
            2,
        )


    def test_invalid_row_length_is_detected(self):
        path = self.create_temp_input(
            """3
0 1 2
1 0
2 3 0
"""
        )

        with self.assertRaises(AssertionError):
            read_input(path)


# ============================================================
# GREEDY CITY SELECTOR TESTS
# ============================================================

class TestCitySelector(unittest.TestCase):

    def test_nearest_unvisited_city(self):
        instance = make_sample_1()

        visited = {0}

        result = choose_nearest_unvisited_city(
            instance,
            current_city=0,
            visited=visited,
        )

        self.assertEqual(result, 1)


    def test_visited_city_is_ignored(self):
        instance = make_sample_1()

        visited = {0, 1}

        result = choose_nearest_unvisited_city(
            instance,
            current_city=0,
            visited=visited,
        )

        self.assertEqual(result, 2)


    def test_tie_chooses_first_city_encountered(self):
        instance = TSPInstance(
            4,
            [
                [0, 5, 5, 10],
                [5, 0, 1, 1],
                [5, 1, 0, 1],
                [10, 1, 1, 0],
            ],
        )

        result = choose_nearest_unvisited_city(
            instance,
            0,
            {0},
        )

        self.assertEqual(result, 1)


# ============================================================
# GREEDY ALGORITHM TESTS
# ============================================================

class TestGreedyTSP(unittest.TestCase):

    def test_sample_1(self):
        instance = make_sample_1()

        result = greedy_tsp(instance)

        self.assertIsInstance(
            result,
            AlgorithmResult,
        )

        self.assertEqual(
            result.tour,
            [0, 1, 4, 3, 2],
        )

        self.assertEqual(
            result.cost,
            94,
        )

        self.assertTrue(
            validate_tour(
                instance,
                result.tour,
            )
        )


    def test_sample_2(self):
        instance = make_sample_2()

        result = greedy_tsp(instance)

        self.assertEqual(
            result.tour,
            [0, 4, 1, 2, 3, 5],
        )

        self.assertEqual(
            result.cost,
            38,
        )


    def test_custom_starting_city(self):
        instance = make_sample_1(
            starting_city=2
        )

        result = greedy_tsp(instance)

        self.assertEqual(
            result.tour[0],
            2,
        )

        self.assertTrue(
            validate_tour(
                instance,
                result.tour,
            )
        )


    def test_execution_time_is_recorded(self):
        result = greedy_tsp(
            make_sample_1()
        )

        self.assertGreaterEqual(
            result.execution_time,
            0,
        )


    def test_custom_city_selector_is_used(self):
        instance = make_sample_1()

        def choose_highest_index(
            instance,
            current_city,
            visited,
        ):
            unvisited = [
                city
                for city
                in range(instance.number_of_cities)
                if city not in visited
            ]

            return max(unvisited)

        result = greedy_tsp(
            instance,
            city_selector=choose_highest_index,
        )

        self.assertEqual(
            result.tour,
            [0, 4, 3, 2, 1],
        )


# ============================================================
# RANDOM INITIALIZATION TESTS
# ============================================================

class TestInitializationStrategies(unittest.TestCase):

    def test_random_tour_is_valid(self):
        instance = make_sample_1()

        for _ in range(50):
            tour = generate_random_tour(
                instance
            )

            self.assertTrue(
                validate_tour(
                    instance,
                    tour,
                )
            )


    def test_random_tour_keeps_start_fixed(self):
        instance = make_sample_1(
            starting_city=3
        )

        for _ in range(20):
            tour = generate_random_tour(
                instance
            )

            self.assertEqual(
                tour[0],
                3,
            )


    def test_random_tour_contains_every_city(self):
        instance = make_sample_1()

        tour = generate_random_tour(
            instance
        )

        self.assertEqual(
            set(tour),
            set(range(5)),
        )


    def test_random_initializer_cost_is_correct(self):
        instance = make_sample_1()

        tour, cost = random_initializer(
            instance
        )

        self.assertEqual(
            cost,
            calculate_tour_cost(
                instance,
                tour,
            ),
        )


    def test_greedy_initializer_matches_greedy(self):
        instance = make_sample_1()

        greedy_result = greedy_tsp(
            instance
        )

        tour, cost = greedy_initializer(
            instance
        )

        self.assertEqual(
            tour,
            greedy_result.tour,
        )

        self.assertEqual(
            cost,
            greedy_result.cost,
        )


    def test_greedy_initializer_returns_copy(self):
        instance = make_sample_1()

        greedy_result = greedy_tsp(
            instance
        )

        tour, _ = greedy_initializer(
            instance
        )

        self.assertIsNot(
            tour,
            greedy_result.tour,
        )


# ============================================================
# 2-OPT TESTS
# ============================================================

class TestTwoOptNeighbor(unittest.TestCase):

    def test_known_reversal(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        with patch(
            "sa_strategies.random.sample",
            return_value=[1, 3],
        ):
            neighbor = two_opt_neighbor(
                instance,
                tour,
            )

        self.assertEqual(
            neighbor,
            [0, 3, 2, 1, 4],
        )


    def test_original_tour_not_modified(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]
        original = tour.copy()

        two_opt_neighbor(
            instance,
            tour,
        )

        self.assertEqual(
            tour,
            original,
        )


    def test_starting_position_never_moves(self):
        instance = make_sample_1(
            starting_city=3
        )

        tour = [3, 0, 1, 2, 4]

        for _ in range(50):
            neighbor = two_opt_neighbor(
                instance,
                tour,
            )

            self.assertEqual(
                neighbor[0],
                3,
            )


    def test_generated_neighbors_are_valid(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        for _ in range(50):
            neighbor = two_opt_neighbor(
                instance,
                tour,
            )

            self.assertTrue(
                validate_tour(
                    instance,
                    neighbor,
                )
            )


    def test_n_equals_two(self):
        instance = TSPInstance(
            2,
            [
                [0, 5],
                [5, 0],
            ],
        )

        tour = [0, 1]

        neighbor = two_opt_neighbor(
            instance,
            tour,
        )

        self.assertEqual(
            neighbor,
            tour,
        )

        self.assertIsNot(
            neighbor,
            tour,
        )


# ============================================================
# SWAP NEIGHBOR TESTS
# ============================================================

class TestSwapNeighbor(unittest.TestCase):

    def test_known_swap(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        with patch(
            "sa_strategies.random.sample",
            return_value=[1, 3],
        ):
            neighbor = swap_neighbor(
                instance,
                tour,
            )

        self.assertEqual(
            neighbor,
            [0, 3, 2, 1, 4],
        )


    def test_original_not_modified(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]
        original = tour.copy()

        swap_neighbor(
            instance,
            tour,
        )

        self.assertEqual(
            tour,
            original,
        )


    def test_swap_neighbors_remain_valid(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        for _ in range(50):
            neighbor = swap_neighbor(
                instance,
                tour,
            )

            self.assertTrue(
                validate_tour(
                    instance,
                    neighbor,
                )
            )


# ============================================================
# INSERTION NEIGHBOR TESTS
# ============================================================

class TestInsertionNeighbor(unittest.TestCase):

    def test_known_insertion(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        with patch(
            "sa_strategies.random.sample",
            return_value=[1, 3],
        ):
            neighbor = insertion_neighbor(
                instance,
                tour,
            )

        self.assertEqual(
            neighbor,
            [0, 2, 3, 1, 4],
        )


    def test_original_not_modified(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]
        original = tour.copy()

        insertion_neighbor(
            instance,
            tour,
        )

        self.assertEqual(
            tour,
            original,
        )


    def test_insertion_neighbors_remain_valid(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        for _ in range(50):
            neighbor = insertion_neighbor(
                instance,
                tour,
            )

            self.assertTrue(
                validate_tour(
                    instance,
                    neighbor,
                )
            )


# ============================================================
# RANDOM NEIGHBOR STRATEGY TESTS
# ============================================================

class TestRandomNeighbor(unittest.TestCase):

    def test_random_neighbor_returns_valid_tour(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        for _ in range(100):
            neighbor = random_neighbor(
                instance,
                tour,
            )

            self.assertTrue(
                validate_tour(
                    instance,
                    neighbor,
                )
            )


    def test_random_neighbor_uses_selected_operator(self):
        instance = make_sample_1()

        tour = [0, 1, 2, 3, 4]

        def fake_operator(
            instance,
            tour,
        ):
            return [
                tour[0],
                *reversed(tour[1:]),
            ]

        with patch(
            "sa_strategies.random.choice",
            return_value=fake_operator,
        ):
            neighbor = random_neighbor(
                instance,
                tour,
            )

        self.assertEqual(
            neighbor,
            [0, 4, 3, 2, 1],
        )


# ============================================================
# METROPOLIS ACCEPTANCE TESTS
# ============================================================

class TestMetropolisAcceptance(unittest.TestCase):

    def test_better_move_always_accepted(self):
        self.assertTrue(
            metropolis_acceptance(
                current_cost=100,
                new_cost=90,
                temperature=1,
            )
        )


    def test_equal_move_always_accepted(self):
        self.assertTrue(
            metropolis_acceptance(
                current_cost=100,
                new_cost=100,
                temperature=1,
            )
        )


    def test_worse_move_can_be_accepted(self):
        # delta = 10, T = 10
        # probability = exp(-1) ≈ 0.3679
        # r = 0.2 < probability

        with patch(
            "sa_strategies.random.random",
            return_value=0.2,
        ):
            result = metropolis_acceptance(
                current_cost=100,
                new_cost=110,
                temperature=10,
            )

        self.assertTrue(result)


    def test_worse_move_can_be_rejected(self):
        # Same probability ≈ 0.3679
        # r = 0.5 > probability

        with patch(
            "sa_strategies.random.random",
            return_value=0.5,
        ):
            result = metropolis_acceptance(
                current_cost=100,
                new_cost=110,
                temperature=10,
            )

        self.assertFalse(result)


    def test_high_temperature_accepts_more_easily(self):
        # delta = 10
        # At T=100:
        # P ≈ 0.9048
        #
        # r = 0.5, so accepted.

        with patch(
            "sa_strategies.random.random",
            return_value=0.5,
        ):
            result = metropolis_acceptance(
                100,
                110,
                100,
            )

        self.assertTrue(result)


    def test_low_temperature_rejects_same_move(self):
        # delta = 10
        # At T=1:
        # P ≈ 0.000045
        #
        # r = 0.5, so rejected.

        with patch(
            "sa_strategies.random.random",
            return_value=0.5,
        ):
            result = metropolis_acceptance(
                100,
                110,
                1,
            )

        self.assertFalse(result)


# ============================================================
# COOLING TESTS
# ============================================================

class TestCooling(unittest.TestCase):

    def test_geometric_cooling(self):
        config = SAConfig(
            cooling_rate=0.9
        )

        result = geometric_cooling(
            1000,
            config,
        )

        self.assertAlmostEqual(
            result,
            900,
        )


    def test_repeated_geometric_cooling(self):
        config = SAConfig(
            cooling_rate=0.5
        )

        temperature = 100

        temperature = geometric_cooling(
            temperature,
            config,
        )

        temperature = geometric_cooling(
            temperature,
            config,
        )

        self.assertEqual(
            temperature,
            25,
        )


# ============================================================
# STRATEGY BUNDLE TESTS
# ============================================================

class TestSAStrategies(unittest.TestCase):

    def test_default_initializer(self):
        self.assertIs(
            DEFAULT_SA_STRATEGIES.initializer,
            random_initializer,
        )


    def test_default_neighbor(self):
        self.assertIs(
            DEFAULT_SA_STRATEGIES.neighbor_generator,
            two_opt_neighbor,
        )


    def test_default_acceptance(self):
        self.assertIs(
            DEFAULT_SA_STRATEGIES.acceptance_rule,
            metropolis_acceptance,
        )


    def test_default_cooling(self):
        self.assertIs(
            DEFAULT_SA_STRATEGIES.cooling_schedule,
            geometric_cooling,
        )


    def test_strategy_bundle_is_frozen(self):
        with self.assertRaises(
            FrozenInstanceError
        ):
            DEFAULT_SA_STRATEGIES.neighbor_generator = swap_neighbor


    def test_replace_strategy(self):
        strategies = replace(
            DEFAULT_SA_STRATEGIES,
            neighbor_generator=swap_neighbor,
        )

        self.assertIs(
            strategies.neighbor_generator,
            swap_neighbor,
        )

        self.assertIs(
            DEFAULT_SA_STRATEGIES.neighbor_generator,
            two_opt_neighbor,
        )


# ============================================================
# SIMULATED ANNEALING TESTS
# ============================================================

class TestSimulatedAnnealing(unittest.TestCase):

    def make_fast_config(
        self,
        seed: int = 42,
    ) -> SAConfig:

        return SAConfig(
            initial_temperature=100,
            cooling_rate=0.95,
            minimum_temperature=0.01,
            iterations_per_temperature=10,
            max_iterations=200,
            random_seed=seed,
        )


    def test_returns_sa_result(self):
        result = simulated_annealing(
            make_sample_1(),
            self.make_fast_config(),
        )

        self.assertIsInstance(
            result,
            SAResult,
        )


    def test_best_tour_is_valid(self):
        instance = make_sample_1()

        result = simulated_annealing(
            instance,
            self.make_fast_config(),
        )

        self.assertTrue(
            validate_tour(
                instance,
                result.tour,
            )
        )


    def test_initial_tour_is_valid(self):
        instance = make_sample_1()

        result = simulated_annealing(
            instance,
            self.make_fast_config(),
        )

        self.assertTrue(
            validate_tour(
                instance,
                result.initial_tour,
            )
        )


    def test_reported_best_cost_matches_tour(self):
        instance = make_sample_1()

        result = simulated_annealing(
            instance,
            self.make_fast_config(),
        )

        self.assertEqual(
            result.cost,
            calculate_tour_cost(
                instance,
                result.tour,
            ),
        )


    def test_reported_initial_cost_matches_tour(self):
        instance = make_sample_1()

        result = simulated_annealing(
            instance,
            self.make_fast_config(),
        )

        self.assertEqual(
            result.initial_cost,
            calculate_tour_cost(
                instance,
                result.initial_tour,
            ),
        )


    def test_best_never_worse_than_initial(self):
        result = simulated_annealing(
            make_sample_1(),
            self.make_fast_config(),
        )

        self.assertLessEqual(
            result.cost,
            result.initial_cost,
        )


    def test_iteration_limit_respected(self):
        config = SAConfig(
            initial_temperature=1000,
            cooling_rate=0.999,
            minimum_temperature=0.0001,
            iterations_per_temperature=10,
            max_iterations=37,
            random_seed=1,
        )

        result = simulated_annealing(
            make_sample_1(),
            config,
        )

        self.assertEqual(
            result.total_iterations,
            37,
        )


    def test_temperature_stopping_condition(self):
        config = SAConfig(
            initial_temperature=8,
            cooling_rate=0.5,
            minimum_temperature=1,
            iterations_per_temperature=2,
            max_iterations=100,
            random_seed=1,
        )

        result = simulated_annealing(
            make_sample_1(),
            config,
        )

        # Temperature levels:
        #
        # T=8 -> 2 iterations -> T=4
        # T=4 -> 2 iterations -> T=2
        # T=2 -> 2 iterations -> T=1
        # stop

        self.assertEqual(
            result.total_iterations,
            6,
        )

        self.assertEqual(
            result.final_temperature,
            1,
        )


    def test_accepted_move_counts_are_sane(self):
        result = simulated_annealing(
            make_sample_1(),
            self.make_fast_config(),
        )

        self.assertGreaterEqual(
            result.accepted_moves,
            0,
        )

        self.assertLessEqual(
            result.accepted_moves,
            result.total_iterations,
        )

        self.assertGreaterEqual(
            result.worse_moves_accepted,
            0,
        )

        self.assertLessEqual(
            result.worse_moves_accepted,
            result.accepted_moves,
        )


    def test_fixed_seed_is_reproducible(self):
        instance = make_sample_1()

        config_1 = self.make_fast_config(
            seed=12345
        )

        config_2 = self.make_fast_config(
            seed=12345
        )

        result_1 = simulated_annealing(
            instance,
            config_1,
        )

        result_2 = simulated_annealing(
            instance,
            config_2,
        )

        self.assertEqual(
            result_1.initial_tour,
            result_2.initial_tour,
        )

        self.assertEqual(
            result_1.tour,
            result_2.tour,
        )

        self.assertEqual(
            result_1.cost,
            result_2.cost,
        )

        self.assertEqual(
            result_1.accepted_moves,
            result_2.accepted_moves,
        )

        self.assertEqual(
            result_1.worse_moves_accepted,
            result_2.worse_moves_accepted,
        )

        # Do NOT compare execution_time.
        # Naturally that can differ.


    def test_greedy_initialization(self):
        instance = make_sample_1()

        strategies = replace(
            DEFAULT_SA_STRATEGIES,
            initializer=greedy_initializer,
        )

        result = simulated_annealing(
            instance,
            self.make_fast_config(),
            strategies,
        )

        greedy_result = greedy_tsp(
            instance
        )

        self.assertEqual(
            result.initial_tour,
            greedy_result.tour,
        )

        self.assertEqual(
            result.initial_cost,
            greedy_result.cost,
        )

        self.assertLessEqual(
            result.cost,
            greedy_result.cost,
        )


    def test_swap_strategy_can_be_injected(self):
        strategies = replace(
            DEFAULT_SA_STRATEGIES,
            neighbor_generator=swap_neighbor,
        )

        result = simulated_annealing(
            make_sample_1(),
            self.make_fast_config(),
            strategies,
        )

        self.assertIsInstance(
            result,
            SAResult,
        )


    def test_insertion_strategy_can_be_injected(self):
        strategies = replace(
            DEFAULT_SA_STRATEGIES,
            neighbor_generator=insertion_neighbor,
        )

        result = simulated_annealing(
            make_sample_1(),
            self.make_fast_config(),
            strategies,
        )

        self.assertIsInstance(
            result,
            SAResult,
        )


    def test_random_neighbor_strategy_can_be_injected(self):
        strategies = replace(
            DEFAULT_SA_STRATEGIES,
            neighbor_generator=random_neighbor,
        )

        result = simulated_annealing(
            make_sample_1(),
            self.make_fast_config(),
            strategies,
        )

        self.assertTrue(
            validate_tour(
                make_sample_1(),
                result.tour,
            )
        )


    def test_custom_strategies_are_actually_used(self):
        instance = make_sample_1()

        initial_tour = [
            0, 1, 2, 3, 4
        ]

        initial_cost = calculate_tour_cost(
            instance,
            initial_tour,
        )

        def fixed_initializer(instance):
            return (
                initial_tour.copy(),
                initial_cost,
            )

        def fixed_neighbor(
            instance,
            tour,
        ):
            return [
                0, 2, 1, 3, 4
            ]

        def reject_everything(
            current_cost,
            new_cost,
            temperature,
        ):
            return False

        def immediate_cooling(
            temperature,
            config,
        ):
            return 0

        strategies = SAStrategies(
            initializer=fixed_initializer,
            neighbor_generator=fixed_neighbor,
            acceptance_rule=reject_everything,
            cooling_schedule=immediate_cooling,
        )

        config = SAConfig(
            initial_temperature=10,
            minimum_temperature=1,
            iterations_per_temperature=3,
            max_iterations=100,
        )

        result = simulated_annealing(
            instance,
            config,
            strategies,
        )

        self.assertEqual(
            result.tour,
            initial_tour,
        )

        self.assertEqual(
            result.cost,
            initial_cost,
        )

        self.assertEqual(
            result.accepted_moves,
            0,
        )

        self.assertEqual(
            result.total_iterations,
            3,
        )


# ============================================================
# REPORTING TESTS
# ============================================================

class TestReporting(unittest.TestCase):

    def test_format_tour_closes_cycle(self):
        tour = [0, 1, 4, 3, 2]

        result = format_tour(tour)

        self.assertEqual(
            result,
            "0 -> 1 -> 4 -> 3 -> 2 -> 0",
        )


    def test_format_tour_does_not_modify_original(self):
        tour = [0, 1, 2]
        original = tour.copy()

        format_tour(tour)

        self.assertEqual(
            tour,
            original,
        )


    def test_print_greedy_result(self):
        result = AlgorithmResult(
            algorithm_name="Greedy",
            tour=[0, 1, 2],
            cost=20,
            execution_time=0.001,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_result(result)

        text = output.getvalue()

        self.assertIn(
            "GREEDY",
            text,
        )

        self.assertIn(
            "0 -> 1 -> 2 -> 0",
            text,
        )

        self.assertIn(
            "20",
            text,
        )

        self.assertNotIn(
            "Worse Moves Accepted",
            text,
        )


    def test_print_sa_result(self):
        result = SAResult(
            algorithm_name="Simulated Annealing",

            tour=[0, 1, 2],
            cost=10,
            execution_time=0.2,

            initial_tour=[0, 2, 1],
            initial_cost=30,

            total_iterations=100,
            accepted_moves=50,
            worse_moves_accepted=20,

            initial_temperature=1000,
            final_temperature=1,
            cooling_rate=0.995,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_result(result)

        text = output.getvalue()

        self.assertIn(
            "SIMULATED ANNEALING",
            text,
        )

        self.assertIn(
            "Initial Cost: 30",
            text,
        )

        self.assertIn(
            "Total Iterations: 100",
            text,
        )

        self.assertIn(
            "Accepted Moves: 50",
            text,
        )

        self.assertIn(
            "Worse Moves Accepted: 20",
            text,
        )


    def test_print_comparison_when_sa_wins(self):
        greedy_result = AlgorithmResult(
            "Greedy",
            [0, 1, 2],
            100,
            0.01,
        )

        sa_result = SAResult(
            algorithm_name="Simulated Annealing",
            tour=[0, 2, 1],
            cost=80,
            execution_time=0.1,

            initial_tour=[0, 1, 2],
            initial_cost=100,

            total_iterations=100,
            accepted_moves=50,
            worse_moves_accepted=10,

            initial_temperature=1000,
            final_temperature=1,
            cooling_rate=0.995,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_comparison(
                greedy_result,
                sa_result,
            )

        text = output.getvalue()

        self.assertIn(
            "Simulated Annealing",
            text,
        )

        self.assertIn(
            "20.00%",
            text,
        )


    def test_print_comparison_tie(self):
        greedy_result = AlgorithmResult(
            "Greedy",
            [0, 1, 2],
            100,
            0.01,
        )

        sa_result = SAResult(
            algorithm_name="Simulated Annealing",
            tour=[0, 2, 1],
            cost=100,
            execution_time=0.1,

            initial_tour=[0, 1, 2],
            initial_cost=120,

            total_iterations=100,
            accepted_moves=50,
            worse_moves_accepted=10,

            initial_temperature=1000,
            final_temperature=1,
            cooling_rate=0.995,
        )

        output = io.StringIO()

        with redirect_stdout(output):
            print_comparison(
                greedy_result,
                sa_result,
            )

        self.assertIn(
            "same cost",
            output.getvalue(),
        )


# ============================================================
# CROSS-COMPONENT / INTEGRATION TESTS
# ============================================================

class TestIntegration(unittest.TestCase):

    def test_sample_1_full_pipeline(self):
        instance = make_sample_1()

        greedy_result = greedy_tsp(
            instance
        )

        config = SAConfig(
            max_iterations=500,
            random_seed=42,
        )

        sa_result = simulated_annealing(
            instance,
            config,
        )

        self.assertTrue(
            validate_tour(
                instance,
                greedy_result.tour,
            )
        )

        self.assertTrue(
            validate_tour(
                instance,
                sa_result.tour,
            )
        )

        self.assertEqual(
            greedy_result.cost,
            calculate_tour_cost(
                instance,
                greedy_result.tour,
            ),
        )

        self.assertEqual(
            sa_result.cost,
            calculate_tour_cost(
                instance,
                sa_result.tour,
            ),
        )


    def test_every_neighbor_strategy_with_sa(self):
        instance = make_sample_1()

        config = SAConfig(
            initial_temperature=100,
            cooling_rate=0.9,
            minimum_temperature=1,
            iterations_per_temperature=10,
            max_iterations=100,
            random_seed=42,
        )

        operators = [
            two_opt_neighbor,
            swap_neighbor,
            insertion_neighbor,
            random_neighbor,
        ]

        for operator in operators:
            with self.subTest(
                operator=operator.__name__
            ):
                strategies = replace(
                    DEFAULT_SA_STRATEGIES,
                    neighbor_generator=operator,
                )

                result = simulated_annealing(
                    instance,
                    config,
                    strategies,
                )

                self.assertTrue(
                    validate_tour(
                        instance,
                        result.tour,
                    )
                )


    def test_asymmetric_problem_end_to_end(self):
        instance = TSPInstance(
            3,
            ASYMMETRIC_MATRIX,
        )

        greedy_result = greedy_tsp(
            instance
        )

        config = SAConfig(
            max_iterations=100,
            random_seed=5,
        )

        sa_result = simulated_annealing(
            instance,
            config,
        )

        self.assertTrue(
            validate_tour(
                instance,
                greedy_result.tour,
            )
        )

        self.assertTrue(
            validate_tour(
                instance,
                sa_result.tour,
            )
        )


    def test_two_city_edge_case_end_to_end(self):
        instance = TSPInstance(
            2,
            [
                [0, 7],
                [11, 0],
            ],
        )

        greedy_result = greedy_tsp(
            instance
        )

        config = SAConfig(
            initial_temperature=10,
            cooling_rate=0.5,
            minimum_temperature=1,
            iterations_per_temperature=2,
            max_iterations=10,
            random_seed=1,
        )

        sa_result = simulated_annealing(
            instance,
            config,
        )

        self.assertEqual(
            greedy_result.tour,
            [0, 1],
        )

        self.assertEqual(
            greedy_result.cost,
            18,
        )

        self.assertTrue(
            validate_tour(
                instance,
                sa_result.tour,
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)