from game_state import GameState
from game_runner import GameResult


def print_board(state: GameState) -> None:
    player_1_pits = reversed(state.pits[1])

    print(f"          Player 1: {list(player_1_pits)}")
    print(f"Store 1: {state.stores[1]:2}                  Store 0: {state.stores[0]:2}")
    print(f"          Player 0: {state.pits[0]}")
    print(f"Current player: {state.current_player}")


def print_game_history(result: GameResult) -> None:
    print("Initial state")
    print_board(result.initial_state)

    for record in result.move_history:
        print(f"\nMove {record.move_number}")
        print(
            f"Player {record.moving_player} selected "
            f"pit {record.selected_pit_index}"
        )

        if record.move_result.captured_stones > 0:
            print(f"Captured stones: {record.move_result.captured_stones}")

        if record.move_result.extra_turn:
            print("Extra turn earned")

        print_board(record.state_after_move)

    print("\nGame over")
    print(f"Final stores: {result.final_stores}")
    print(f"Total moves: {result.move_count}")

    if result.winner is None:
        print("Result: Draw")
    else:
        print(f"Winner: Player {result.winner}")
        