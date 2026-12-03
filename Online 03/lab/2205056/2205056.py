from game_runner import GameResult, PlayerConfig, play_game
from game_state import GameState
from heuristics import (
    EvaluationContext,
    HeuristicFunction,
    HeuristicWeights,
    heuristic_1,
    heuristic_2,
    heuristic_3,
    heuristic_4,
    heuristic_5,
    heuristic_6,
    heuristic_7
)
from move_ordering import (
    MoveOrderingContext,
    MoveOrderingFunction,
    capture_first_ordering,
    extra_turn_first_ordering,
    heuristic_based_ordering,
    natural_ordering,
    random_ordering,
)
from search import (
    SearchAlgorithm,
    SearchReport,
    SearchRuntime,
    SearchSettings,
    choose_best_move,
    choose_best_move_with_report,
    iterative_deepening_search,
    iterative_deepening_search_with_report,
)
from terminal_ui import print_board, print_game_history


def main() -> None:
    initial_pits = [
        [4, 0, 0, 0, 4, 4],
        [4, 4, 4, 4, 0, 0],
    ]
    initial_stores = [0, 20]
    starting_player = 0

    weights = HeuristicWeights(
        store_difference_weight=1.0,
        side_stones_weight=0.5,
        preceding_extra_turn_weight=2.0,
        preceding_captured_stones_weight=1.5,
        extra_turn_opportunity_weight=1.0,
        mobility_weight=0.5,
        progress_weight=2.0,
        near_store_stones_weight=0.5,
    )

    selected_heuristic = heuristic_7
    selected_move_ordering = natural_ordering
    selected_search = iterative_deepening_search_with_report

    max_depth = 4
    time_limit_seconds = None
    node_budget = None
    preferred_root_enabled = False

    # =============================================================

    state = GameState(starting_player)
    state.pits = [row.copy() for row in initial_pits]
    state.stores = initial_stores.copy()
    state.current_player = starting_player

    total_stones = sum(map(sum, state.pits)) + sum(state.stores)
    if total_stones != state.TOTAL_STONES:
        raise ValueError(
            f"Invalid position: expected {state.TOTAL_STONES} stones, "
            f"found {total_stones}."
        )
    if state.is_game_over():
        raise ValueError("The supplied position is already terminal.")

    settings = SearchSettings(
        heuristic=selected_heuristic,
        weights=weights,
        move_ordering=selected_move_ordering,
        max_depth=max_depth,
        time_limit_seconds=time_limit_seconds,
        node_budget=node_budget,
        preferred_root_enabled=preferred_root_enabled,
    )

    print("Initial Board")
    print_board(state)

    report = selected_search(state, settings)

    print(f"Depth: {settings.max_depth}")
    print(f"Selected Move: {report.selected_pit_index}")
    print(f"Final Evaluation: {report.value}")


if __name__ == "__main__":
    main()
