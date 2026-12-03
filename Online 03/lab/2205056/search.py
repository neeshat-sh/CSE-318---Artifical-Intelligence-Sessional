from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter

from game_state import GameState, MoveResult
from heuristics import HeuristicFunction, HeuristicWeights, EvaluationContext
from move_ordering import MoveOrderingContext, MoveOrderingFunction


@dataclass(frozen=True)
class SearchSettings:
    max_depth: int
    heuristic: HeuristicFunction
    weights: HeuristicWeights
    move_ordering: MoveOrderingFunction 
    time_limit_seconds: float | None = None
    node_budget: int | None = None
    preferred_root_enabled: bool = False

@dataclass(frozen=True)
class SearchNode:
    state: GameState
    remaining_depth: int
    root_player: int
    alpha: float
    beta: float
    last_move_result: MoveResult | None
    last_moving_player: int | None
    
@dataclass
class SearchRuntime:
    deadline: float | None = None
    nodes_visited: int = 0
    node_budget: int | None = None
    alpha_beta_cutoffs: int = 0
    deepest_completed_depth: int = 0
    
class SearchTimeout(Exception):
    """Raised when the search exceeds its allotted time."""
    
class SearchNodeBudgetExceeded(Exception):
    """Raised when the search exhausts its node budget."""

@dataclass(frozen=True)
class SearchReport:
    selected_pit_index: int
    value: float | None
    nodes_visited: int
    alpha_beta_cutoffs: int
    deepest_completed_depth: int
    elapsed_seconds: float
    timed_out: bool
    node_budget_exhausted: bool
    
    
SearchAlgorithm = Callable[
    [
        GameState,
        SearchSettings
    ],
    int
]


def visit_node(runtime: SearchRuntime) -> None:
    if runtime.deadline is not None and perf_counter() >= runtime.deadline:
        raise SearchTimeout
    
    if runtime.node_budget is not None and runtime.nodes_visited >= runtime.node_budget:
        raise SearchNodeBudgetExceeded
    
    runtime.nodes_visited += 1
    

def minimax_alpha_beta_value(
                node: SearchNode,
                settings: SearchSettings,
                runtime: SearchRuntime | None = None
            ) -> float:
    
    if runtime is not None:
        visit_node(runtime)
    
    if node.state.is_game_over():
        return node.state.terminal_utility(node.root_player)
    
    if node.remaining_depth > 1:
        context = EvaluationContext(
                    state=node.state,
                    root_player=node.root_player,
                    last_move_result=node.last_move_result,
                    last_moving_player=node.last_moving_player,
                    remaining_depth=node.remaining_depth
        )
        return settings.heuristic(
            context,
            settings.weights
        )
    
    if node.remaining_depth == 1:
            context = EvaluationContext(
                state=node.state,
                root_player=node.root_player,
                last_move_result=node.last_move_result,
                last_moving_player=node.last_moving_player,
                remaining_depth=node.remaining_depth
            )
            return settings.heuristic(
                context,
                settings.weights
            )
    
    if node.remaining_depth <= 0:
        context = EvaluationContext(
            state=node.state,
            root_player=node.root_player,
            last_move_result=node.last_move_result,
            last_moving_player=node.last_moving_player,
            remaining_depth=node.remaining_depth
        )
        return settings.heuristic(
            context,
            settings.weights
        )
    
    valid_pit_indices = node.state.valid_pit_indices()
    moving_player = node.state.current_player
    is_maximizing = moving_player == node.root_player
    
    if is_maximizing:
        best_value = float('-inf')
    else:
        best_value = float('inf')
    
    
    ordered_pit_indices = settings.move_ordering(
        MoveOrderingContext(
            state=node.state,
            valid_moves=valid_pit_indices,
            root_player=node.root_player,
            heuristic=settings.heuristic,
            weights=settings.weights
        )
    ) 
    
    alpha = node.alpha
    beta = node.beta
    
    for pit_index in ordered_pit_indices:
        state_copy = node.state.copy()
        move_result = state_copy.apply_move(pit_index)
        
        child_value = minimax_alpha_beta_value(
                                SearchNode(
                                    state=state_copy, 
                                    remaining_depth=node.remaining_depth - 1, 
                                    root_player=node.root_player,
                                    alpha=alpha,
                                    beta=beta,
                                    last_move_result=move_result, 
                                    last_moving_player=moving_player,
                                ),
                                settings,
                                runtime
                            )
        
        if is_maximizing:
            best_value = max(best_value, child_value)
            alpha = max(best_value, alpha)
        else:
            best_value = min(best_value, child_value)
            beta = min(best_value, beta)
            
        if beta <= alpha:
            if runtime is not None:
                runtime.alpha_beta_cutoffs += 1
            break
    
    return best_value


def _choose_best_move_at_depth(
    state: GameState,
    settings: SearchSettings,
    runtime: SearchRuntime,
    preferred_root_move: int | None = None
) -> tuple[int, float]:
    
    visit_node(runtime)
        
    if state.is_game_over():
        raise RuntimeError("Cannot choose a move after the game is over.")
    
    remaining_depth = settings.max_depth
    if remaining_depth < 1:
        raise ValueError("Search depth must be at least 1.")
    
    root_player = state.current_player
    moving_player = root_player
    valid_pit_indices = state.valid_pit_indices()
    
    best_move: int | None = None
    best_value = float('-inf')
    
    alpha = float('-inf')
    beta = float('inf')
    
    ordered_pit_indices = settings.move_ordering(
        MoveOrderingContext(
            state=state,
            valid_moves=valid_pit_indices,
            root_player=root_player,
            heuristic=settings.heuristic,
            weights=settings.weights
        )
    )
    
    if preferred_root_move is not None and preferred_root_move in ordered_pit_indices:
        ordered_pit_indices.remove(preferred_root_move)
        ordered_pit_indices = [preferred_root_move] + ordered_pit_indices
        
    for pit_index in ordered_pit_indices:
        state_copy = state.copy()
        move_result = state_copy.apply_move(pit_index)
        child_value = minimax_alpha_beta_value(
            SearchNode(
                state=state_copy,
                remaining_depth=remaining_depth - 1,
                root_player=root_player,
                alpha=alpha,
                beta=beta,
                last_move_result=move_result,
                last_moving_player=moving_player,
            ),
            settings,
            runtime,
        )
        if best_move is None or child_value > best_value:
            best_value = child_value
            best_move = pit_index
            
        alpha = max(alpha, best_value)
        
    if best_move is None:
        raise RuntimeError("No valid move found in a nonterminal state.")
    return best_move, best_value


def choose_best_move(
    state: GameState,
    settings: SearchSettings,
    runtime: SearchRuntime | None = None,
) -> int:
    report = choose_best_move_with_report(
        state,
        settings,
        runtime,
    )
    return report.selected_pit_index

        
def choose_best_move_with_report(
    state: GameState,
    settings: SearchSettings,
    runtime: SearchRuntime | None = None,
) -> SearchReport:
    
    start_time = perf_counter()

    if runtime is None:
        deadline = None 
        if settings.time_limit_seconds is not None:
            deadline = start_time + settings.time_limit_seconds
        runtime = SearchRuntime(
            deadline=deadline, 
            node_budget=settings.node_budget
        )
    
    best_move, best_value = _choose_best_move_at_depth(
        state,
        settings,
        runtime,
    )

    runtime.deepest_completed_depth = settings.max_depth
    elapsed_seconds = perf_counter() - start_time

    return SearchReport(
        selected_pit_index=best_move,
        value=best_value,
        nodes_visited=runtime.nodes_visited,
        alpha_beta_cutoffs=runtime.alpha_beta_cutoffs,
        deepest_completed_depth=runtime.deepest_completed_depth,
        elapsed_seconds=elapsed_seconds,
        timed_out=False,
        node_budget_exhausted=False
    )


def iterative_deepening_search(
    state: GameState,
    settings: SearchSettings,
) -> int:
    report = iterative_deepening_search_with_report(state, settings)
    return report.selected_pit_index


def iterative_deepening_search_with_report(
    state: GameState,
    settings: SearchSettings,
) -> SearchReport:
    if settings.max_depth < 1:
        raise ValueError("Search depth must be at least 1.")

    if state.is_game_over():
        raise RuntimeError("Cannot choose a move after the game is over.")

    if (
        settings.time_limit_seconds is not None
        and settings.time_limit_seconds <= 0
    ):
        raise ValueError("Time limit must be positive.")
    
    if settings.node_budget is not None and settings.node_budget <= 0:
        raise ValueError("Node budget must be positive.")

    valid_moves = state.valid_pit_indices()
    best_move = valid_moves[0]
    best_value: float | None = None

    start_time = perf_counter()

    deadline = None
    if settings.time_limit_seconds is not None:
        deadline = start_time + settings.time_limit_seconds

    runtime = SearchRuntime(deadline=deadline, node_budget=settings.node_budget)
    timed_out = False
    node_budget_exhausted = False
    
    preferred_root_move: int | None = None
    for depth in range(1, settings.max_depth + 1):
        depth_settings = replace(settings, max_depth=depth)

        try:
            completed_move, completed_value = _choose_best_move_at_depth(
                state,
                depth_settings,
                runtime,
                preferred_root_move,
            )
        except SearchTimeout:
            timed_out = True
            break
        except SearchNodeBudgetExceeded:
            node_budget_exhausted = True
            break

        best_move = completed_move
        best_value = completed_value
        if settings.preferred_root_enabled:
            preferred_root_move = best_move
        runtime.deepest_completed_depth = depth

    elapsed_seconds = perf_counter() - start_time

    return SearchReport(
        selected_pit_index=best_move,
        value=best_value,
        nodes_visited=runtime.nodes_visited,
        alpha_beta_cutoffs=runtime.alpha_beta_cutoffs,
        deepest_completed_depth=runtime.deepest_completed_depth,
        elapsed_seconds=elapsed_seconds,
        timed_out=timed_out,
        node_budget_exhausted=node_budget_exhausted
    )