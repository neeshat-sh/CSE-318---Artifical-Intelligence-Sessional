import pytest

import search as search_module

from game_runner import GameResult, MoveRecord, PlayerConfig, play_game
from game_state import Destination, GameState, MoveResult
from heuristics import (
    EvaluationContext,
    HeuristicWeights,
    count_extra_turn_opportunities,
    count_mobile_pits,
    count_stones_close_to_store,
    heuristic_1,
    heuristic_2,
    heuristic_3,
    heuristic_4,
    heuristic_5,
    heuristic_6,
    winning_progress,
)
from move_ordering import (
    MoveOrderingContext,
    capture_first_ordering,
    extra_turn_first_ordering,
    heuristic_based_ordering,
    natural_ordering,
    random_ordering,
)
from search import (
    SearchNode,
    SearchReport,
    SearchRuntime,
    SearchSettings,
    SearchTimeout,
    choose_best_move,
    choose_best_move_with_report,
    iterative_deepening_search,
    iterative_deepening_search_with_report,
    minimax_alpha_beta_value,
)
from terminal_ui import print_board, print_game_history


DEFAULT_WEIGHTS = HeuristicWeights(
    store_difference_weight=1.0,
    side_stones_weight=1.0,
    preceding_extra_turn_weight=1.0,
    preceding_captured_stones_weight=1.0,
    extra_turn_opportunity_weight=1.0,
    mobility_weight=1.0,
    progress_weight=1.0,
    near_store_stones_weight=1.0,
)


def make_settings(
    depth: int = 2,
    heuristic=heuristic_1,
    move_ordering=natural_ordering,
    time_limit_seconds: float | None = None,
) -> SearchSettings:
    return SearchSettings(
        max_depth=depth,
        heuristic=heuristic,
        weights=DEFAULT_WEIGHTS,
        move_ordering=move_ordering,
        time_limit_seconds=time_limit_seconds,
    )


def snapshot(state: GameState) -> tuple[list[list[int]], list[int], int]:
    return (
        [row.copy() for row in state.pits],
        state.stores.copy(),
        state.current_player,
    )


def make_context(
    state: GameState,
    root_player: int = 0,
    move_result: MoveResult | None = None,
    last_moving_player: int | None = None,
) -> EvaluationContext:
    return EvaluationContext(
        state=state,
        root_player=root_player,
        last_move_result=move_result,
        last_moving_player=last_moving_player,
    )


def first_legal_move(state: GameState, settings: SearchSettings) -> int:
    del settings
    return state.valid_pit_indices()[0]


# ---------------------------------------------------------------------------
# GameState
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("starting_player", [None, 0, 1])
def test_initial_state(starting_player):
    state = GameState(starting_player)

    assert state.pits == [[4] * 6, [4] * 6]
    assert state.stores == [0, 0]
    assert state.current_player == (0 if starting_player is None else starting_player)
    assert sum(map(sum, state.pits)) + sum(state.stores) == state.TOTAL_STONES


def test_valid_pit_indices_and_validation():
    state = GameState(0)
    state.pits[0] = [0, 2, 0, 1, 0, 3]

    assert state.valid_pit_indices() == [1, 3, 5]
    assert state.is_valid_pit(1)
    assert not state.is_valid_pit(0)
    assert not state.is_valid_pit(-1)
    assert not state.is_valid_pit(6)


@pytest.mark.parametrize("pit_index", [-1, 6])
def test_apply_move_rejects_out_of_range_pits(pit_index):
    with pytest.raises(ValueError):
        GameState(0).apply_move(pit_index)


def test_apply_move_rejects_empty_pit():
    state = GameState(0)
    state.pits[0][2] = 0

    with pytest.raises(ValueError):
        state.apply_move(2)


def test_normal_sowing_and_player_switch():
    state = GameState(0)

    result = state.apply_move(0)

    assert state.pits[0] == [0, 5, 5, 5, 5, 4]
    assert state.stores == [0, 0]
    assert state.current_player == 1
    assert result == MoveResult(extra_turn=False, captured_stones=0)


def test_extra_turn_keeps_same_player():
    state = GameState(0)
    state.pits = [[1, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1]]

    result = state.apply_move(5)

    assert result.extra_turn is True
    assert state.current_player == 0
    assert state.stores[0] == 1


def test_sowing_wraps_and_skips_opponent_store():
    state = GameState(0)
    state.pits = [[14, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]]
    stones_before = sum(map(sum, state.pits)) + sum(state.stores)

    state.apply_move(0)

    assert state.stores[0] == 1
    assert state.stores[1] == 0
    assert state.pits[0][1] == 3
    assert sum(map(sum, state.pits)) + sum(state.stores) == stones_before


def test_capture_moves_both_sides_to_moving_players_store():
    state = GameState(0)
    state.pits = [[1, 1, 0, 0, 0, 0], [1, 1, 1, 4, 1, 1]]

    result = state.apply_move(1)

    assert result.captured_stones == 5
    assert state.stores[0] == 5
    assert state.pits[0][2] == 0
    assert state.pits[1][3] == 0


def test_no_capture_when_opposite_pit_is_empty():
    state = GameState(0)
    state.pits = [[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1]]

    result = state.apply_move(1)

    assert result.captured_stones == 0
    assert state.pits[0][2] == 1


@pytest.mark.parametrize(
    "pits, expected",
    [
        ([[0] * 6, [1, 0, 0, 0, 0, 0]], True),
        ([[1, 0, 0, 0, 0, 0], [0] * 6], True),
        ([[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], False),
    ],
)
def test_game_over_detection(pits, expected):
    state = GameState(0)
    state.pits = pits

    assert state.is_game_over() is expected


def test_collect_remaining_stones_empties_all_pits():
    state = GameState(0)
    state.pits = [[0] * 6, [1, 2, 3, 4, 5, 6]]
    state.stores = [10, 17]

    state.collect_remaining_stones()

    assert state.pits == [[0] * 6, [0] * 6]
    assert state.stores == [10, 38]


@pytest.mark.parametrize(
    "stores, winner",
    [([30, 18], 0), ([18, 30], 1), ([24, 24], None)],
)
def test_get_winner(stores, winner):
    state = GameState(0)
    state.pits = [[0] * 6, [0] * 6]
    state.stores = stores

    assert state.get_winner() == winner


def test_get_winner_rejects_nonterminal_state():
    with pytest.raises(RuntimeError):
        GameState(0).get_winner()


@pytest.mark.parametrize(
    "stores, root_player, expected",
    [
        ([30, 18], 0, float("inf")),
        ([30, 18], 1, float("-inf")),
        ([24, 24], 0, 0.0),
    ],
)
def test_terminal_utility(stores, root_player, expected):
    state = GameState(0)
    state.pits = [[0] * 6, [0] * 6]
    state.stores = stores

    assert state.terminal_utility(root_player) == expected


def test_copy_is_independent():
    state = GameState(1)
    copied = state.copy()

    copied.pits[0][0] = 99
    copied.stores[0] = 99
    copied.current_player = 0

    assert state.pits[0][0] == 4
    assert state.stores[0] == 0
    assert state.current_player == 1


# ---------------------------------------------------------------------------
# Heuristics and feature helpers
# ---------------------------------------------------------------------------


def test_heuristic_1_is_root_relative():
    state = GameState(0)
    state.stores = [9, 4]

    assert heuristic_1(make_context(state, 0), DEFAULT_WEIGHTS) == 5.0
    assert heuristic_1(make_context(state, 1), DEFAULT_WEIGHTS) == -5.0


def test_heuristic_2_combines_store_and_side_differences():
    state = GameState(0)
    state.stores = [8, 3]
    state.pits = [[2, 2, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]]
    weights = HeuristicWeights(store_difference_weight=2, side_stones_weight=3)

    assert heuristic_2(make_context(state), weights) == 19.0


@pytest.mark.parametrize(
    "last_player, expected_feature",
    [(0, 1), (1, -1), (None, 0)],
)
def test_heuristic_3_signs_preceding_extra_turn(last_player, expected_feature):
    state = GameState(0)
    weights = HeuristicWeights(preceding_extra_turn_weight=2)
    result = None if last_player is None else MoveResult(True, 0)

    value = heuristic_3(make_context(state, 0, result, last_player), weights)

    assert value == 2 * expected_feature


@pytest.mark.parametrize(
    "last_player, expected_feature",
    [(0, 4), (1, -4), (None, 0)],
)
def test_heuristic_4_signs_preceding_capture(last_player, expected_feature):
    state = GameState(0)
    weights = HeuristicWeights(preceding_captured_stones_weight=2)
    result = None if last_player is None else MoveResult(False, 4)

    value = heuristic_4(make_context(state, 0, result, last_player), weights)

    assert value == 2 * expected_feature


@pytest.mark.parametrize(
    "store_stones, expected",
    [(0, 0.0), (5, 0.04), (25, 1.0), (30, 1.0)],
)
def test_winning_progress_is_squared_and_capped(store_stones, expected):
    state = GameState(0)
    state.stores[0] = store_stones

    assert winning_progress(state, 0) == pytest.approx(expected)


def test_count_mobile_pits():
    state = GameState(0)
    state.pits[1] = [0, 2, 0, 3, 0, 4]

    assert count_mobile_pits(state, 1) == 3


def test_count_extra_turn_opportunities_handles_direct_and_wrapped_moves():
    state = GameState(0)
    state.pits[0] = [6, 0, 17, 0, 2, 14]

    # Pits 0 and 4 reach the store directly. Pits 2 and 5 reach it after
    # one full route. Empty pits are not counted.
    assert count_extra_turn_opportunities(state, 0) == 4


def test_count_stones_close_to_store_ignores_overflow_after_first_store():
    state = GameState(0)
    state.pits[0] = [10, 0, 0, 0, 0, 4]

    assert count_stones_close_to_store(state, 0) == 7


def test_heuristic_5_combines_tactical_features():
    state = GameState(0)
    state.pits = [[6, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0]]
    weights = HeuristicWeights(
        extra_turn_opportunity_weight=2,
        mobility_weight=3,
    )

    # H4 is zero. Opportunity difference is 2; mobility difference is 1.
    assert heuristic_5(make_context(state), weights) == 7.0


def test_heuristic_6_combines_positional_features():
    state = GameState(0)
    state.stores = [5, 0]
    state.pits = [[6, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0]]
    weights = HeuristicWeights(
        progress_weight=10,
        near_store_stones_weight=1,
        extra_turn_opportunity_weight=2,
    )

    expected = 10 * (5 / 25) ** 2 + (7 - 1) + 2 * (2 - 0)
    assert heuristic_6(make_context(state), weights) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------------------


def ordering_context(
    state: GameState,
    root_player: int | None = None,
) -> MoveOrderingContext:
    return MoveOrderingContext(
        state=state,
        valid_moves=state.valid_pit_indices(),
        root_player=state.current_player if root_player is None else root_player,
        heuristic=heuristic_1,
        weights=DEFAULT_WEIGHTS,
    )


def test_natural_ordering_returns_copy_without_mutating_input():
    state = GameState(0)
    context = ordering_context(state)

    ordered = natural_ordering(context)
    ordered.reverse()

    assert context.valid_moves == [0, 1, 2, 3, 4, 5]


def test_random_ordering_returns_permutation_without_mutating_input():
    state = GameState(0)
    context = ordering_context(state)
    original = context.valid_moves.copy()

    ordered = random_ordering(context)

    assert sorted(ordered) == original
    assert context.valid_moves == original


def test_extra_turn_first_ordering():
    state = GameState(0)

    ordered = extra_turn_first_ordering(ordering_context(state))

    assert ordered[0] == 2
    assert sorted(ordered) == [0, 1, 2, 3, 4, 5]


def test_capture_first_ordering():
    state = GameState(0)
    state.pits = [[1, 1, 0, 0, 0, 0], [1, 1, 1, 4, 1, 1]]

    ordered = capture_first_ordering(ordering_context(state))

    assert ordered[0] == 1
    assert sorted(ordered) == [0, 1]


def test_heuristic_based_ordering_descends_at_max_node():
    state = GameState(0)

    ordered = heuristic_based_ordering(ordering_context(state, root_player=0))

    assert ordered[:4] == [2, 3, 4, 5]


def test_heuristic_based_ordering_ascends_at_min_node():
    state = GameState(1)

    ordered = heuristic_based_ordering(ordering_context(state, root_player=0))

    assert ordered[:4] == [2, 3, 4, 5]


@pytest.mark.parametrize(
    "ordering",
    [extra_turn_first_ordering, capture_first_ordering, heuristic_based_ordering],
)
def test_simulation_based_ordering_does_not_modify_state(ordering):
    state = GameState(0)
    before = snapshot(state)

    ordering(ordering_context(state))

    assert snapshot(state) == before


# ---------------------------------------------------------------------------
# Fixed-depth alpha-beta search
# ---------------------------------------------------------------------------


def test_depth_zero_uses_selected_heuristic():
    state = GameState(0)
    state.stores = [9, 4]
    node = SearchNode(
        state=state,
        remaining_depth=0,
        root_player=0,
        alpha=float("-inf"),
        beta=float("inf"),
        last_move_result=None,
        last_moving_player=None,
    )

    assert minimax_alpha_beta_value(node, make_settings(), SearchRuntime()) == 5.0


def test_terminal_node_uses_terminal_utility_before_heuristic():
    state = GameState(0)
    state.pits = [[0] * 6, [0] * 6]
    state.stores = [10, 38]
    node = SearchNode(
        state=state,
        remaining_depth=0,
        root_player=0,
        alpha=float("-inf"),
        beta=float("inf"),
        last_move_result=None,
        last_moving_player=None,
    )

    assert minimax_alpha_beta_value(
        node,
        make_settings(),
        SearchRuntime(),
    ) == float("-inf")


def test_depth_one_selects_first_highest_valued_move():
    state = GameState(0)

    assert choose_best_move(state, make_settings(depth=1)) == 2


def test_player_one_maximizes_from_own_perspective():
    state = GameState(1)

    assert choose_best_move(state, make_settings(depth=1)) == 2


def test_extra_turn_child_remains_max_node():
    state = GameState(0)
    state.pits = [[0, 0, 0, 1, 2, 1], [1, 1, 1, 1, 1, 1]]
    first_result = state.apply_move(5)
    node = SearchNode(
        state=state,
        remaining_depth=1,
        root_player=0,
        alpha=float("-inf"),
        beta=float("inf"),
        last_move_result=first_result,
        last_moving_player=0,
    )

    assert state.current_player == 0
    assert minimax_alpha_beta_value(
        node,
        make_settings(depth=1),
        SearchRuntime(),
    ) == 2.0


def test_opponent_node_minimizes_root_value():
    state = GameState(1)
    node = SearchNode(
        state=state,
        remaining_depth=1,
        root_player=0,
        alpha=float("-inf"),
        beta=float("inf"),
        last_move_result=None,
        last_moving_player=None,
    )

    assert minimax_alpha_beta_value(
        node,
        make_settings(depth=1),
        SearchRuntime(),
    ) == -1.0


def test_forced_loss_still_returns_only_valid_move():
    state = GameState(0)
    state.pits = [[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]]
    state.stores = [10, 36]

    assert choose_best_move(state, make_settings(depth=1)) == 5


def test_search_does_not_modify_original_state():
    state = GameState(0)
    before = snapshot(state)

    choose_best_move(state, make_settings(depth=3))

    assert snapshot(state) == before


def test_choose_best_move_rejects_invalid_depth():
    with pytest.raises(ValueError):
        choose_best_move(GameState(0), make_settings(depth=0))


def test_choose_best_move_rejects_terminal_state():
    state = GameState(0)
    state.pits = [[0] * 6, [1, 0, 0, 0, 0, 0]]

    with pytest.raises(RuntimeError):
        choose_best_move(state, make_settings())


# ---------------------------------------------------------------------------
# Iterative deepening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_ids_matches_fixed_depth_alpha_beta(depth):
    state = GameState(0)
    settings = make_settings(depth=depth)

    assert iterative_deepening_search(state, settings) == choose_best_move(
        state,
        settings,
    )


def test_ids_does_not_modify_state_or_settings():
    state = GameState(1)
    settings = make_settings(depth=3)
    state_before = snapshot(state)

    move = iterative_deepening_search(state, settings)

    assert state.is_valid_pit(move)
    assert snapshot(state) == state_before
    assert settings.max_depth == 3


def test_ids_rejects_invalid_depth():
    with pytest.raises(ValueError):
        iterative_deepening_search(GameState(0), make_settings(depth=0))


def test_ids_rejects_terminal_state():
    state = GameState(0)
    state.pits = [[0] * 6, [1, 0, 0, 0, 0, 0]]

    with pytest.raises(RuntimeError):
        iterative_deepening_search(state, make_settings())


@pytest.mark.parametrize("time_limit", [0.0, -0.1, -5.0])
def test_ids_rejects_nonpositive_time_limit(time_limit):
    settings = make_settings(depth=3, time_limit_seconds=time_limit)

    with pytest.raises(ValueError):
        iterative_deepening_search(GameState(0), settings)


def test_fixed_depth_search_still_works_without_explicit_runtime():
    state = GameState(0)

    move = choose_best_move(state, make_settings(depth=2))

    assert state.is_valid_pit(move)


def test_search_runtime_counts_nodes_and_cutoffs():
    state = GameState(0)
    runtime = SearchRuntime()

    move = choose_best_move(
        state,
        make_settings(depth=4),
        runtime,
    )

    assert state.is_valid_pit(move)
    assert runtime.nodes_visited > 0
    assert runtime.alpha_beta_cutoffs > 0


def test_depth_one_node_count_includes_root():
    state = GameState(0)
    runtime = SearchRuntime()

    choose_best_move(state, make_settings(depth=1), runtime)

    # One root plus one child for each of the six legal root moves.
    assert runtime.nodes_visited == 7


def test_fixed_depth_search_report_contains_complete_statistics():
    state = GameState(0)

    report = choose_best_move_with_report(state, make_settings(depth=4))

    assert isinstance(report, SearchReport)
    assert state.is_valid_pit(report.selected_pit_index)
    assert report.value is not None
    assert report.nodes_visited > 0
    assert report.alpha_beta_cutoffs > 0
    assert report.deepest_completed_depth == 4
    assert report.elapsed_seconds >= 0.0
    assert report.timed_out is False


def test_fixed_depth_wrapper_returns_report_move():
    state = GameState(0)
    settings = make_settings(depth=3)

    report = choose_best_move_with_report(state, settings)
    move = choose_best_move(state, settings)

    assert move == report.selected_pit_index


def test_untimed_ids_report_matches_fixed_depth_report():
    state = GameState(0)
    settings = make_settings(depth=4)

    fixed_report = choose_best_move_with_report(state, settings)
    ids_report = iterative_deepening_search_with_report(state, settings)

    assert ids_report.selected_pit_index == fixed_report.selected_pit_index
    assert ids_report.value == fixed_report.value
    assert ids_report.deepest_completed_depth == settings.max_depth
    assert ids_report.nodes_visited >= fixed_report.nodes_visited
    assert ids_report.elapsed_seconds >= 0.0
    assert ids_report.timed_out is False


def test_expired_runtime_interrupts_recursive_search(monkeypatch):
    state = GameState(0)
    runtime = SearchRuntime(deadline=10.0)
    node = SearchNode(
        state=state,
        remaining_depth=2,
        root_player=0,
        alpha=float("-inf"),
        beta=float("inf"),
        last_move_result=None,
        last_moving_player=None,
    )
    monkeypatch.setattr(search_module, "perf_counter", lambda: 10.0)

    with pytest.raises(SearchTimeout):
        minimax_alpha_beta_value(node, make_settings(), runtime)


def test_ids_immediate_timeout_returns_legal_fallback_without_mutation(monkeypatch):
    state = GameState(0)
    state_before = snapshot(state)
    clock_calls = 0

    def fake_clock() -> float:
        nonlocal clock_calls
        clock_calls += 1
        return 100.0 if clock_calls == 1 else 101.0

    monkeypatch.setattr(search_module, "perf_counter", fake_clock)
    settings = make_settings(depth=5, time_limit_seconds=0.5)

    move = iterative_deepening_search(state, settings)

    assert move == state.valid_pit_indices()[0]
    assert state.is_valid_pit(move)
    assert snapshot(state) == state_before


def test_immediate_timeout_report_identifies_fallback(monkeypatch):
    state = GameState(0)
    clock_calls = 0

    def fake_clock() -> float:
        nonlocal clock_calls
        clock_calls += 1
        return 100.0 if clock_calls == 1 else 101.0

    monkeypatch.setattr(search_module, "perf_counter", fake_clock)

    report = iterative_deepening_search_with_report(
        state,
        make_settings(depth=5, time_limit_seconds=0.5),
    )

    assert report.selected_pit_index == state.valid_pit_indices()[0]
    assert report.value is None
    assert report.deepest_completed_depth == 0
    assert report.nodes_visited == 1
    assert report.alpha_beta_cutoffs == 0
    assert report.timed_out is True


def test_ids_discards_incomplete_iteration(monkeypatch):
    state = GameState(0)
    searched_depths: list[int] = []

    def controlled_depth_search(
        search_state: GameState,
        depth_settings: SearchSettings,
        runtime: SearchRuntime,
    ) -> tuple[int, float]:
        del search_state, runtime
        searched_depths.append(depth_settings.max_depth)
        if depth_settings.max_depth == 1:
            return 4, 10.0
        raise SearchTimeout

    monkeypatch.setattr(
        search_module,
        "_choose_best_move_at_depth",
        controlled_depth_search,
    )

    report = iterative_deepening_search_with_report(
        state,
        make_settings(depth=5, time_limit_seconds=1.0),
    )

    assert searched_depths == [1, 2]
    assert report.selected_pit_index == 4
    assert report.value == 10.0
    assert report.deepest_completed_depth == 1
    assert report.timed_out is True


# ---------------------------------------------------------------------------
# Game runner, history snapshots, and terminal presentation
# ---------------------------------------------------------------------------


def make_player_config(search_algorithm=first_legal_move) -> PlayerConfig:
    return PlayerConfig(
        search_algorithm=search_algorithm,
        search_settings=make_settings(depth=1),
    )


def test_play_game_finishes_and_conserves_stones():
    player = make_player_config()

    result = play_game(player, player, starting_player=0, record_history=False)

    assert isinstance(result, GameResult)
    assert sum(result.final_stores) == GameState.TOTAL_STONES
    assert result.winner in (0, 1, None)
    assert result.move_count > 0
    assert result.move_history == ()


def test_recorded_history_contains_one_independent_snapshot_per_move():
    player = make_player_config()

    result = play_game(player, player, starting_player=0, record_history=True)

    assert len(result.move_history) == result.move_count
    assert [record.move_number for record in result.move_history] == list(
        range(1, result.move_count + 1)
    )
    assert all(
        isinstance(record.move_result, MoveResult)
        for record in result.move_history
    )
    assert len({id(record.state_after_move) for record in result.move_history}) == (
        result.move_count
    )
    assert all(
        sum(map(sum, record.state_after_move.pits))
        + sum(record.state_after_move.stores)
        == GameState.TOTAL_STONES
        for record in result.move_history
    )


def test_initial_and_move_snapshots_do_not_alias_live_or_each_other():
    player = make_player_config()
    result = play_game(player, player, starting_player=0, record_history=True)
    first_record = result.move_history[0]
    second_record = result.move_history[1]
    second_before = snapshot(second_record.state_after_move)

    first_record.state_after_move.pits[0][0] = 999

    assert result.initial_state.pits == [[4] * 6, [4] * 6]
    assert snapshot(second_record.state_after_move) == second_before


def test_move_record_preserves_player_before_possible_switch():
    player = make_player_config()
    result = play_game(player, player, starting_player=0, record_history=True)

    for index, record in enumerate(result.move_history[:-1]):
        if record.move_result.extra_turn:
            expected_next_player = record.moving_player
        else:
            expected_next_player = 1 - record.moving_player

        assert result.move_history[index + 1].moving_player == expected_next_player


def test_game_runner_rejects_invalid_strategy_move():
    def invalid_move(state: GameState, settings: SearchSettings) -> int:
        del state, settings
        return -1

    player = make_player_config(invalid_move)

    with pytest.raises(RuntimeError):
        play_game(player, player, starting_player=0)


def test_print_board_contains_players_stores_and_current_player(capsys):
    print_board(GameState(1))

    output = capsys.readouterr().out
    assert "Player 0" in output
    assert "Player 1" in output
    assert "Store 0" in output
    assert "Store 1" in output
    assert "Current player: 1" in output


def test_print_game_history_reports_moves_and_final_result(capsys):
    player = make_player_config()
    result = play_game(player, player, starting_player=0, record_history=True)

    print_game_history(result)

    output = capsys.readouterr().out
    assert "Initial state" in output
    assert "Move 1" in output
    assert f"Total moves: {result.move_count}" in output
    assert f"Final stores: {result.final_stores}" in output
    assert ("Winner: Player" in output) or ("Result: Draw" in output)
