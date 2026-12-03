from collections.abc import Callable

class Node:
    MOVES = [
        (0, -1),  # left
        (0, 1),   # right
        (-1, 0),  # up
        (1, 0),   # down
    ]

    def __init__(self, board: list, goal_board: list, move_count: int, heuristic: Callable[[list, list], int], moved_tile: int, weight: float = 1):
        self.board = board
        self.goal_board = goal_board
        self.move_count = move_count
        self.heuristic = heuristic
        self.weight = weight
        self.priority = move_count + weight * heuristic(board, goal_board)
        self.prev = None
        self.moved_tile = moved_tile

    def get_blank(self) -> list:
        blank_pos = []
        for (ridx, row) in enumerate(self.board):
            for (cidx, val) in enumerate(row):
                if (val == 0):
                    blank_pos.append((ridx, cidx))
        return blank_pos

    def get_swapped_board(self, r: int, c: int, nr: int, nc: int) -> list:
        board = [row[:] for row in self.board]
        board[r][c], board[nr][nc] = board[nr][nc], board[r][c]
        return board
    
    def swap_cells(board: list, r: int, c: int, nr: int, nc: int) -> list:
        b = [row[:] for row in board]
        b[r][c], b[nr][nc] = b[nr][nc], b[r][c]
        return b

    def generate_neighbours(self) -> list:
        neighbours = []
        b1, b2 = self.get_blank()
        r1, c1 = b1
        r2, c2 = b2
        
        k = len(self.board)

        for dr, dc in self.MOVES:
            nr, nc = r1 + dr, c1 + dc
            if 0 <= nr < k and 0 <= nc < k:
                moved_tile = self.board[nr][nc]
                child = Node(self.get_swapped_board(r1, c1, nr, nc), self.goal_board, self.move_count + 1, self.heuristic, moved_tile, self.weight)
                child.prev = self
                neighbours.append(child)
            nr, nc = r2 + dr, c2 + dc
            if 0 <= nr < k and 0 <= nc < k:
                moved_tile = self.board[nr][nc]
                child = Node(self.get_swapped_board(r2, c2, nr, nc), self.goal_board, self.move_count + 1, self.heuristic, moved_tile, self.weight)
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
    
# values[1:] + values[:1]    # rotate left by 1
# values[-1:] + values[:-1]  # rotate right by 1
