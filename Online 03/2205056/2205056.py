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
    # ========================= LAB KNOBS =========================

    # replace these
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

    selected_heuristic = heuristic_1
    selected_move_ordering = natural_ordering
    selected_search = choose_best_move_with_report

    max_depth = 4
    time_limit_seconds = None
    node_budget = None
    preferred_root_enabled = False

    # set these here
    print_resulting_board = True
    print_search_statistics = False

    # play_game() starts from the standard board
    play_complete_game = False
    full_game_starting_player = 0
    full_game_print_history = True

    full_game_player_0_search = choose_best_move
    full_game_player_0_heuristic = heuristic_5
    full_game_player_0_ordering = natural_ordering
    full_game_player_0_depth = 4

    full_game_player_1_search = iterative_deepening_search
    full_game_player_1_heuristic = heuristic_6
    full_game_player_1_ordering = heuristic_based_ordering
    full_game_player_1_depth = 12
    full_game_player_1_node_budget = 2_000
    full_game_player_1_time_limit = None
    full_game_player_1_preferred_root = True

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

    # add values here before running the search
    opponent = 1 - state.current_player
    
    print("Initial Board")
    print_board(state)

    report = selected_search(state, settings)

    print(f"Opponent Storage: {state.stores[opponent]}")
    print(f"Selected Move: {report.selected_pit_index}")
    print(f"Final Evaluation: {report.value}")

    if print_search_statistics:
        print(f"Nodes Visited: {report.nodes_visited}")
        print(f"Alpha-Beta Cutoffs: {report.alpha_beta_cutoffs}")
        print(f"Deepest Completed Depth: {report.deepest_completed_depth}")
        print(f"Elapsed Time: {report.elapsed_seconds:.6f} seconds")
        print(f"Timed Out: {'Yes' if report.timed_out else 'No'}")
        print(
            "Node Budget Exhausted: "
            f"{'Yes' if report.node_budget_exhausted else 'No'}"
        )

    if print_resulting_board:
        resulting_state = state.copy()
        resulting_state.apply_move(report.selected_pit_index)
        print("Resulting Board")
        print_board(resulting_state)

    if play_complete_game:
        player_0_settings = SearchSettings(
            heuristic=full_game_player_0_heuristic,
            weights=weights,
            move_ordering=full_game_player_0_ordering,
            max_depth=full_game_player_0_depth,
        )

        player_1_settings = SearchSettings(
            heuristic=full_game_player_1_heuristic,
            weights=weights,
            move_ordering=full_game_player_1_ordering,
            max_depth=full_game_player_1_depth,
            time_limit_seconds=full_game_player_1_time_limit,
            node_budget=full_game_player_1_node_budget,
            preferred_root_enabled=full_game_player_1_preferred_root,
        )

        player_0 = PlayerConfig(
            search_algorithm=full_game_player_0_search,
            search_settings=player_0_settings,
        )
        player_1 = PlayerConfig(
            search_algorithm=full_game_player_1_search,
            search_settings=player_1_settings,
        )

        game_result = play_game(
            player_0,
            player_1,
            full_game_starting_player,
            record_history=full_game_print_history,
        )

        print("Complete Game")
        if full_game_print_history:
            print_game_history(game_result)
        else:
            winner = (
                "Draw"
                if game_result.winner is None
                else f"Player {game_result.winner}"
            )
            print(f"Winner: {winner}")
            print(f"Final Stores: {game_result.final_stores}")
            print(f"Total Moves: {game_result.move_count}")


if __name__ == "__main__":
    main()
