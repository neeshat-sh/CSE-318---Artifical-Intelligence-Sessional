from collections.abc import Callable
import random
from dataclasses import dataclass

from game_state import GameState
from heuristics import HeuristicFunction, HeuristicWeights, EvaluationContext


@dataclass(frozen=True)
class MoveOrderingContext:
    state: GameState
    valid_moves: list[int]
    root_player: int
    heuristic: HeuristicFunction
    weights: HeuristicWeights
    

MoveOrderingFunction = Callable[
    [
        MoveOrderingContext
    ],
    list[int]
]



def natural_ordering(
    context: MoveOrderingContext   
) -> list[int]:
    """
    Natural ordering (as returned by the game state) examines pits in ascending internal index order,
    which corresponds to furthest-from-store first.
    """
    return context.valid_moves.copy()


# def random_ordering(
#     context: MoveOrderingContext   
# ) -> list[int]:
#     moves = context.valid_moves.copy()
#     random.shuffle(moves)
#     return moves


def extra_turn_first_ordering(
    context: MoveOrderingContext   
) -> list[int]:
    
    extra_turn_moves: list[int] = []
    regular_moves: list[int] = []
    
    valid_moves = context.valid_moves
    for pit_index in valid_moves:
        state_copy = context.state.copy()
        move_result =  state_copy.apply_move(pit_index)
        if move_result.extra_turn:
            extra_turn_moves.append(pit_index)
        else:
            regular_moves.append(pit_index)
            
    return extra_turn_moves + regular_moves


def capture_first_ordering(
    context: MoveOrderingContext   
) -> list[int]:
    
    capture_moves: list[int] = []
    non_capture_moves: list[int] = []
    
    valid_moves = context.valid_moves
    for pit_index in valid_moves:
        state_copy = context.state.copy()
        move_result =  state_copy.apply_move(pit_index)
        if move_result.captured_stones > 0:
            capture_moves.append(pit_index)
        else:
            non_capture_moves.append(pit_index)
                
    return capture_moves + non_capture_moves


def heuristic_based_ordering(
    context: MoveOrderingContext   
) -> list[int]:
    
    moving_player = context.state.current_player
    scored_moves: list[tuple[int, float]] = []
    
    valid_moves = context.valid_moves
    root_player = context.root_player
    for pit_index in valid_moves:
        state_copy = context.state.copy()
        move_result = state_copy.apply_move(pit_index)
        
        if state_copy.is_game_over():
            value = state_copy.terminal_utility(root_player)
        else:
            value =  context.heuristic(
                        EvaluationContext(
                            # must be the state_copy after applying move not a fresh copy!!
                            state=state_copy,
                            root_player=root_player, 
                            last_move_result=move_result, 
                            last_moving_player=moving_player
                        ), 
                        context.weights
                    )
        
        scored_moves.append((pit_index, value))
        
    is_maximizing = context.state.current_player == root_player
    scored_moves.sort(key=lambda move_and_value: move_and_value[1], reverse=is_maximizing)
    
    ordered_moves = [move_and_value[0] for move_and_value in scored_moves]
    return ordered_moves

