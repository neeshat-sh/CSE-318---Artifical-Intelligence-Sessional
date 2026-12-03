from typing import NamedTuple, Literal

class Destination(NamedTuple):
    location_type: Literal["pit", "store"]
    player: int 
    pit_index: int | None
    
class MoveResult(NamedTuple):
    extra_turn: bool
    captured_stones: int
        

class GameState:
    INITIAL_STONES_PER_PIT = 4
    PITS_PER_PLAYER = 6
    PLAYER_COUNT = 2
    DEFAULT_STARTING_PLAYER = 0
    TOTAL_STONES = PLAYER_COUNT * PITS_PER_PLAYER * INITIAL_STONES_PER_PIT
    STONES_NEEDED_TO_WIN = (TOTAL_STONES // 2) + 1
    
    def __init__(self, starting_player: int | None = None):
        self.pits = [[self.INITIAL_STONES_PER_PIT] * self.PITS_PER_PLAYER 
                     for _ in range(self.PLAYER_COUNT)]
        self.stores = [0 for _ in range(self.PLAYER_COUNT)]
        if starting_player is not None:
            assert starting_player == 0 or starting_player == 1
        self.current_player = (
                                self.DEFAULT_STARTING_PLAYER 
                                if starting_player is None 
                                else starting_player
                            )
        
    def valid_pit_indices(self) -> list[int]:
        valid_pit_indices = []
        for pit_index, pit in enumerate(self.pits[self.current_player]):
            if pit > 0:
                valid_pit_indices.append(pit_index)
                
        return valid_pit_indices
    
    
    def is_valid_pit(self, pit_index: int) -> bool:
        if pit_index < 0 or pit_index >= self.PITS_PER_PLAYER:
            return False
        
        if self.pits[self.current_player][pit_index] <= 0:
            return False
        
        return True
    
    
    def apply_move(self, pit_index: int) -> MoveResult:
        if not self.is_valid_pit(pit_index):
            raise ValueError(f"Invalid pit index: {pit_index}")
        
        moving_player = self.current_player
        opponent = 1 - moving_player
        
        sowing_route: list[Destination] = []
        
        for route_pit_index in range(self.PITS_PER_PLAYER):
            sowing_route.append(Destination("pit", moving_player, route_pit_index))
        
        sowing_route.append(Destination("store", moving_player, None))
        
        for route_pit_index in range(self.PITS_PER_PLAYER):
            sowing_route.append(Destination("pit", opponent, route_pit_index))
        
        stones = self.pits[moving_player][pit_index]
        self.pits[moving_player][pit_index] = 0
        
        route_index = pit_index + 1
        final_destination: Destination | None = None
        
        while stones > 0:
            stones -= 1
            destination = sowing_route[route_index]
            if destination.location_type == "pit":
                if destination.pit_index is not None:
                    self.pits[destination.player][destination.pit_index] += 1 
                else:
                    raise RuntimeError(
                                f"Corrupted pit index at sowing-route position: {route_index}"
                            )
            else:
                self.stores[destination.player] += 1
            final_destination = destination
            route_index = (route_index + 1) % len(sowing_route)
        
        assert final_destination is not None
        captured_stones = self.capture_if_applicable(final_destination, moving_player)

        if self.is_game_over():
            self.collect_remaining_stones()
            extra_turn = False
        elif self.earned_extra_turn(final_destination, moving_player):
            extra_turn = True
        else:
            self.switch_player() 
            extra_turn = False
                
        return MoveResult(extra_turn, captured_stones)
    
        
    def capture_if_applicable(self, final_destination: Destination, moving_player: int) -> int:
        if final_destination.location_type != "pit":
            return 0
        if final_destination.player != moving_player:
            return 0
        if final_destination.pit_index is None:
            return 0
        if self.pits[moving_player][final_destination.pit_index] != 1:
            return 0
        
        opponent = 1 - moving_player
        opposite_index = (self.PITS_PER_PLAYER - 1) - final_destination.pit_index
        if self.pits[opponent][opposite_index] <= 0:
            return 0
        
        captured = 1 + self.pits[opponent][opposite_index]
        self.stores[moving_player] += captured
        
        self.pits[moving_player][final_destination.pit_index] = 0
        self.pits[opponent][opposite_index] = 0
        
        return captured
            
                        
    def switch_player(self) -> None:
        self.current_player = 1 - self.current_player
        
        
    def earned_extra_turn(self, final_destination: Destination, moving_player: int) -> bool:
        return (final_destination.location_type == "store" 
                and final_destination.player == moving_player) 
        
        
    def is_game_over(self) -> bool:
        for player_pits in self.pits:
            all_empty = True
            for pit in player_pits:
                if pit != 0:
                    all_empty = False
                    break
            if all_empty:
                return True 
        return False
    
    
    def collect_remaining_stones(self) -> None:
        for player, player_pits in enumerate(self.pits):
            for pit_index, pit in enumerate(player_pits):
                self.stores[player] += pit
                self.pits[player][pit_index] = 0
                
                
    def get_winner(self) -> int | None:
        if not self.is_game_over():
            raise RuntimeError("Cannot determine winner before the game is over.")
        
        
        assert (self.stores[0] + self.stores[1] == self.TOTAL_STONES)
        if self.stores[0] > self.stores[1]:
            return 0
        elif self.stores[1] > self.stores[0]: 
            return 1
        else:               
            return None
        
    def terminal_utility(self, root_player: int) -> float:
        assert (root_player == 0 or root_player == 1)
        winner = self.get_winner()
        if winner is None: 
            return 0.0
        if winner == root_player:
            return float('inf')
        return float('-inf')        
        
                
    def copy(self) -> "GameState":
        state_copy = GameState(self.current_player)
        
        state_copy.pits = [row.copy() for row in self.pits]
        state_copy.stores = self.stores.copy()
        state_copy.current_player = self.current_player
        
        return state_copy        
        
                
            
                
    
    