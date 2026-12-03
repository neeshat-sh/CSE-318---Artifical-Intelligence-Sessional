from node import Node
import heapq
import time
from itertools import count
from collections.abc import Callable

def board_key(board):
    return tuple(tuple(row) for row in board)

def a_star_search(initialboard: list, heuristic: Callable[[list], int], weight: float = 1, time_limit: float = None) -> tuple:
    node = Node(initialboard, 0, heuristic, weight)

    heap: list[tuple[int, int, Node]] = []
    closed = set()
    counter = count()
    heapq.heappush(heap, (node.priority, node.move_count, next(counter), node))
    goal_node = None
    num_explored_nodes = 0

    start_time = time.time()
    timed_out = False

    while heap:
        if time_limit is not None and (time.time() - start_time) > time_limit:
            timed_out = True
            break

        _, _, _, current = heapq.heappop(heap)

        key = board_key(current.board)
        if key in closed:
            continue

        if current.is_solved():
            goal_node = current
            break

        num_explored_nodes += 1
        closed.add(key)

        neighbours = current.generate_neighbours()

        for neighbour in neighbours:
            if board_key(neighbour.board) not in closed:
                heapq.heappush(heap, (neighbour.priority, neighbour.move_count, next(counter), neighbour))

    elapsed = time.time() - start_time

    if goal_node is None:
        return (None, num_explored_nodes, None, elapsed, timed_out)

    num_moves = goal_node.move_count
    path = []

    current = goal_node
    while current is not None:
        path.append(current)
        current = current.prev

    path.reverse()

    return (num_moves, num_explored_nodes, path, elapsed, False)
            
            
    
        
            
            
        
        
                
            
                

