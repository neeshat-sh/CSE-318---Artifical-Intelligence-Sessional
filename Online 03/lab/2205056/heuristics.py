from collections.abc import Callable
from dataclasses import dataclass

from game_state import GameState, MoveResult


@dataclass(frozen=True)
class EvaluationContext:
    state: GameState
    root_player: int
    last_move_result: MoveResult | None 
    last_moving_player: int | None
    remaining_depth: int | None = None
    

@dataclass(frozen=True)
class HeuristicWeights:
    store_difference_weight: float = 0.0
    side_stones_weight: float = 0.0
    preceding_extra_turn_weight: float = 0.0
    preceding_captured_stones_weight: float = 0.0
    extra_turn_opportunity_weight: float = 0.0
    mobility_weight: float = 0.0
    progress_weight: float = 0.0
    near_store_stones_weight: float = 0.0
    

HeuristicFunction = Callable[
    [
        EvaluationContext, 
        HeuristicWeights
    ],
    float
]

def heuristic_1(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    """
    Evaluate the state using 
        1. store difference
    """
    state = context.state
    root_player = context.root_player
    opponent = 1 - root_player
    return float(state.stores[root_player] - state.stores[opponent])



def heuristic_2(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    """
    Evaluate the state using 
        1. store difference
        2. side-stone difference 
    """
    
    state = context.state
    root_player = context.root_player
    opponent = 1 - root_player
    
    store_weight = weights.store_difference_weight
    side_stones_weight = weights.side_stones_weight
    
    root_side_stones = sum(state.pits[root_player])
    opponent_side_stones = sum(state.pits[opponent])
    
    return float(store_weight * heuristic_1(context, weights)
                 + side_stones_weight * (root_side_stones - opponent_side_stones))
    
    
def heuristic_3(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    """
    Evaluate the state using 
        1. store difference
        2. side-stone difference 
        3. preceding extra turn    
    """
    
    preceding_extra_turn_weight = weights.preceding_extra_turn_weight
    root_player = context.root_player
    preceding_extra_turn_feature = 0
    move_result = context.last_move_result
    last_moving_player = context.last_moving_player
    if move_result is not None and last_moving_player is not None and move_result.extra_turn:
        if last_moving_player == root_player:
            preceding_extra_turn_feature = 1
        else:
            preceding_extra_turn_feature = -1
    
    return heuristic_2(context, weights) + preceding_extra_turn_weight * preceding_extra_turn_feature


def heuristic_4(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    """
    Evaluate the state using 
        1. store difference
        2. side-stone difference 
        3. preceding extra turn    
        4. preceding capture
    """
    preceding_captured_stones_weight = weights.preceding_captured_stones_weight
    root_player = context.root_player
    preceding_captured_stones_feature = 0
    move_result = context.last_move_result
    last_moving_player = context.last_moving_player
    if move_result is not None and last_moving_player is not None and move_result.captured_stones > 0:
        if last_moving_player == root_player:
            preceding_captured_stones_feature = move_result.captured_stones
        else:
            preceding_captured_stones_feature = -move_result.captured_stones
    
    return heuristic_3(context, weights) + preceding_captured_stones_weight * preceding_captured_stones_feature


    


### Feature Helpers ###
def winning_progress(
    state: GameState,
    player: int
) -> float:
    progress = state.stores[player] / state.STONES_NEEDED_TO_WIN
    return min(progress, 1.0) ** 2

def count_mobile_pits(
    state: GameState,
    player: int
) -> int:
    return sum(1 for pit in state.pits[player] if pit > 0) 

def count_extra_turn_opportunities(
    state: GameState,
    player: int
) -> int:
    number_of_sowing_destinations = state.PLAYER_COUNT * state.PITS_PER_PLAYER + 1
    pits_with_extra_turn = 0
    for pit_index, stones in enumerate(state.pits[player]):
        distance_from_store = state.PITS_PER_PLAYER - pit_index
        if stones > 0 and stones % number_of_sowing_destinations == distance_from_store:
            pits_with_extra_turn += 1
            
    return pits_with_extra_turn

def count_stones_close_to_store(
    state: GameState,
    player: int
) -> int:
    
    stones_close_to_store = 0
    for pit_index, stones in enumerate(state.pits[player]):
        stones_close_to_store += min(stones, state.PITS_PER_PLAYER - pit_index)
        
    return stones_close_to_store


def heuristic_5(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    """
    Evaluate the state using 
        1. store difference
        2. side-stone difference 
        3. preceding extra turn    
        4. preceding capture      
        5. extra-turn opportunities
        6. mobility
    """
    state = context.state
    root_player = context.root_player
    opponent = 1 - root_player
    extra_turn_opportunity_difference = count_extra_turn_opportunities(state, root_player) - count_extra_turn_opportunities(state, opponent) 
    mobility_difference = count_mobile_pits(state, root_player) - count_mobile_pits(state, opponent)
    
    return (
        heuristic_4(context, weights) 
        + weights.extra_turn_opportunity_weight * extra_turn_opportunity_difference
        + weights.mobility_weight * mobility_difference
    )
    
def heuristic_6(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    """
    Evaluate the state using 
        1. store difference
        2. side-stone difference
        3. winning progress
        4. near-store stones
        5. extra-turn opportunities      
    """
    state = context.state
    root_player = context.root_player
    opponent = 1 - root_player
        
    winning_progress_difference = winning_progress(state, root_player) - winning_progress(state, opponent)
    near_store_stones_difference = count_stones_close_to_store(state, root_player) - count_stones_close_to_store(state, opponent)
    extra_turn_opportunity_difference = count_extra_turn_opportunities(state, root_player) - count_extra_turn_opportunities(state, opponent) 
    
    return (
        heuristic_2(context, weights)
        + weights.progress_weight * winning_progress_difference
        + weights.near_store_stones_weight * near_store_stones_difference
        + weights.extra_turn_opportunity_weight * extra_turn_opportunity_difference
    )
    
    
def get_S(
    state: GameState,
    player: int
) -> int:
    return state.stores[player]   

def get_B(
    state: GameState,
    player: int
) -> int:
    sum_bins = 0
    for pit in state.pits[player]:
        sum_bins += pit
        
    return sum_bins

def heuristic_7(
    context: EvaluationContext,
    weights: HeuristicWeights
) -> float:
    assert context.remaining_depth is not None
    
    remaining_depth = context.remaining_depth
    root_player = context.root_player
    opponent = 1 - root_player
    
    state = context.state.copy()
    S_m = get_S(state, root_player)
    S_o = get_B(state, opponent)
    
    B_m = get_B(state, root_player)
    B_o = get_B(state, opponent)
    
    return float(2 * (S_m - S_o) + (B_m - B_o) if remaining_depth > 1 else 5 * (S_m - S_o) + 3 * (B_m - B_o))
    
        
    