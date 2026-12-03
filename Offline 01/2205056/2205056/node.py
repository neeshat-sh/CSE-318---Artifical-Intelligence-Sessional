from collections.abc import Callable
class Node:
    def __init__(self, board: list, move_count: int, heuristic: Callable[[list], int], weight: float = 1):
        self.board = board
        self.move_count = move_count
        self.heuristic = heuristic
        self.weight = weight
        self.priority = move_count + weight * heuristic(board)
        self.prev = None
        
    def get_blank(self) -> tuple | None:
        for (ridx, row) in enumerate(self.board):
            for (cidx, val) in enumerate(row):
                if (val == 0):
                    return (ridx, cidx)  
        return None
    
    def left_valid(self, blankidx) -> bool:
        return (blankidx[1] > 0)
    
    def right_valid(self, blankidx) -> bool:
        k = len(self.board)
        return (blankidx[1] < (k - 1))
    
    def up_valid(self, blankidx) -> bool:
        return (blankidx[0] > 0)
    
    def down_valid(self, blankidx) -> bool:
        k = len(self.board)
        return (blankidx[0] < (k - 1))
    
    def get_left_move_board(self, blankidx) -> list:
        r, c = blankidx
        
        board = [row[:] for row in self.board]
        
        board[r][c], board[r][c-1] = board[r][c-1], board[r][c]
        
        return board
    
    def get_right_move_board(self, blankidx) -> list:
        r, c = blankidx
        
        board = [row[:] for row in self.board]
        
        board[r][c], board[r][c+1] = board[r][c+1], board[r][c]
        
        return board
    
    def get_up_move_board(self, blankidx) -> list:
        r, c = blankidx
        
        board = [row[:] for row in self.board]
        
        board[r][c], board[r-1][c] = board[r-1][c], board[r][c]
        
        return board
    
    def get_down_move_board(self, blankidx) -> list:
        r, c = blankidx
        
        board = [row[:] for row in self.board]
        
        board[r][c], board[r+1][c] = board[r+1][c], board[r][c]
        
        return board
    
    def generate_neighbours(self) -> list:
        neighbours = []
        blankidx = self.get_blank()
        if(self.left_valid(blankidx)):
            left = Node(self.get_left_move_board(blankidx), self.move_count + 1, self.heuristic, self.weight)
            left.prev = self
            neighbours.append(left)
        if(self.right_valid(blankidx)):
            right = Node(self.get_right_move_board(blankidx), self.move_count + 1, self.heuristic, self.weight)
            right.prev = self
            neighbours.append(right)
        if(self.up_valid(blankidx)):
            up = Node(self.get_up_move_board(blankidx), self.move_count + 1, self.heuristic, self.weight)
            up.prev = self
            neighbours.append(up)
        if(self.down_valid(blankidx)):
            down = Node(self.get_down_move_board(blankidx), self.move_count + 1, self.heuristic, self.weight)
            down.prev = self
            neighbours.append(down)
            
        return neighbours
    
    def is_solved(self) -> bool:
        flat = [val for row in self.board for val in row] 
        for (idx, val) in enumerate(flat):
            if (val != (idx + 1) and val != 0):
                return False
        
        return True
    
    def __str__(self):
        return "\n".join(" ".join(str(val) for val in row) for row in self.board)
            
        
    