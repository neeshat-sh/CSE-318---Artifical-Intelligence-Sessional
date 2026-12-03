from collections.abc import Callable

class Node:
    # (dr, dc) for each direction the blank can move. Order matters: it
    # fixes tie-breaking in the search, so equally-optimal solutions come
    # out as the same path every run. To support a new movement rule
    # (e.g. torus wraparound), change how a candidate (nr, nc) is
    # validated/wrapped in generate_neighbours -- this list itself doesn't
    # need to change.
    MOVES = [
        (0, -1),  # left
        (0, 1),   # right
        (-1, 0),  # up
        (1, 0),   # down
    ]
    
    def __init__(self, board: list, goal_board: list, move_count: int, heuristic: Callable[[list, list], int], move_history : list, weight: float = 1):
        self.board = board
        self.goal_board = goal_board
        self.move_count = move_count
        self.heuristic = heuristic
        self.weight = weight
        self.move_history = move_history
        self.priority = self.move_count + weight * heuristic(board, goal_board)
        self.prev = None

    def get_blank(self) -> tuple | None:
        for (ridx, row) in enumerate(self.board):
            for (cidx, val) in enumerate(row):
                if (val == 0):
                    return (ridx, cidx)
        return None

    def get_swapped_board(self, r: int, c: int, nr: int, nc: int) -> list:
        board = [row[:] for row in self.board]
        board[r][c], board[nr][nc] = board[nr][nc], board[r][c]
        return board

    def generate_neighbours(self) -> list:
        neighbours = []
        r, c = self.get_blank()
        k = len(self.board)

        for dr, dc in self.MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < k and 0 <= nc < k:
                last_tile_moved = self.board[nr][nc]
                move_history = list(self.move_history)
                move_history[last_tile_moved] += 1
                move_cost = move_history[last_tile_moved] * last_tile_moved
                child = Node(self.get_swapped_board(r, c, nr, nc), self.goal_board, 
                             self.move_count + move_cost, self.heuristic, move_history, self.weight)
                child.prev = self
                neighbours.append(child)

        return neighbours

    def is_solved(self) -> bool:
        for r, row in enumerate(self.board):
            for c, val in enumerate(row):
                if val != self.goal_board[r][c]:
                    return False
        return True

    def __str__(self) -> str:
        return "\n".join(" ".join(str(val) for val in row) for row in self.board)
