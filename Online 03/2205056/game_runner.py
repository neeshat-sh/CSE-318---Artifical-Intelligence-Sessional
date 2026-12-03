from dataclasses import dataclass

from search import SearchAlgorithm, SearchSettings
from game_state import GameState, MoveResult


@dataclass(frozen=True)
class PlayerConfig:
    search_algorithm: SearchAlgorithm
    search_settings: SearchSettings
   
    
@dataclass(frozen=True)
class MoveRecord:
    move_number: int
    moving_player: int
    selected_pit_index: int 
    move_result: MoveResult
    state_after_move: GameState
        

@dataclass(frozen=True)
class GameResult:
    winner: int | None
    final_stores: tuple[int, int]
    move_count: int
    starting_player: int
    initial_state: GameState
    move_history: tuple[MoveRecord, ...] 
        


def play_game(
    player_0: PlayerConfig, 
    player_1: PlayerConfig, 
    starting_player: int, 
    record_history: bool = False, 
    initial_state: GameState | None = None,
) -> GameResult:
    
    state = (
        GameState(starting_player)
        if initial_state is None
        else initial_state.copy()
    )
    initial_state = state.copy()
    move_count = 0
    configurations = (player_0, player_1)
    
    move_history: list[MoveRecord] = []
    
    while not state.is_game_over():
        moving_player = state.current_player
        configuration = configurations[moving_player]
        
        selected_pit = configuration.search_algorithm(
                                    state, 
                                    configuration.search_settings
                                )
        
        if state.is_valid_pit(selected_pit):
            move_result = state.apply_move(selected_pit)
            
            # counts every pit selection, including extra turns
            move_count += 1
            
            if record_history:
                move_record = MoveRecord(
                    move_number=move_count,
                    moving_player=moving_player,
                    selected_pit_index=selected_pit,
                    move_result=move_result,
                    state_after_move=state.copy()
                )
                move_history.append(move_record)    
            
        else:
            raise RuntimeError(f"Invalid pit {selected_pit} in game loop for player: {state.current_player}")
    
    return GameResult(
        winner=state.get_winner(),
        final_stores=(state.stores[0], state.stores[1]),
        move_count=move_count,
        starting_player=starting_player,
        initial_state=initial_state,
        move_history=tuple(move_history)
    )  
        
    