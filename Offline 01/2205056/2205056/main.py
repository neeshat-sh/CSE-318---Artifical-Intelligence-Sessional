import sys

from astar import a_star_search
from heuristic import hamming, manhattan, euclidean, linear_conflict, custom_heuristic

def is_solvable(board: list, k: int) -> bool:
    flat = [val for row in board for val in row if val != 0]

    inversions = sum(
        1
        for i in range(len(flat))
        for j in range(i + 1, len(flat))
        if flat[i] > flat[j]
    )

    if k % 2 == 1:
        return inversions % 2 == 0

    blank_row_from_top = next(
        r for r, row in enumerate(board) if 0 in row
    )
    blank_row_from_bottom = k - blank_row_from_top

    if blank_row_from_bottom % 2 == 0:
        return inversions % 2 == 1
    else:
        return inversions % 2 == 0

def read_from_file(filename) -> tuple:
    with open(filename, 'r') as file:
        board_size = int(file.readline())
        board = []
        for _ in range(board_size):
            row = list(map(int, file.readline().split()))
            board.append(row)
    
    return (board_size, board)

def main():
    k, board = read_from_file('input.txt')
    # print(board) 
    if(is_solvable(board, k)):
        num_moves, _, path, _, _ = a_star_search(board, custom_heuristic, 1)
        print(f"Minimum number of moves = {num_moves}")
        # print("Number of explored nodes = ", num_explored_nodes)
        for p in path:
            print("\n")
            print(p)
    else:
        print("Unsolvable puzzle")

if __name__ == "__main__":
    with open('output.txt', 'w') as out:
        sys.stdout = out
        main()
    sys.stdout = sys.__stdout__