import random
from graph import Graph, read_graph
from core import cut_weight, sigma, delta

# side labels
X = 0; Y = 1

UNASSIGNED = -1

def randomized_maxcut(graph: Graph, n_trials=100) -> float:
    total_cut_weight = 0
    for _ in range (n_trials):
        side = [UNASSIGNED for _ in range (graph.n + 1)]
        
        for v in range (1, graph.n + 1):
            side[v] = random.randint(0, 1)
        
        total_cut_weight += cut_weight(graph, side)
        
    return (total_cut_weight / n_trials)

def _seed_from_max_edge(graph:Graph) -> list:
    # what lambda edge: edge[2] means: it's a small anonymous function 
    # — equivalent to writing def get_weight(edge): return edge[2] 
    # and passing get_weight as the key, 
    # just without needing to name and define it separately. 
    # Given each edge is (u, v, w), edge[2] pulls out the weight.
    max_edge = max(graph.edge_list, key=lambda edge: edge[2])
    u, v, _ = max_edge
    
    side = [UNASSIGNED for _ in range(graph.n + 1)]
    
    side[u] = X
    side[v] = Y
    
    return side
    
def greedy_construct(graph: Graph) -> list:
    side = _seed_from_max_edge(graph)
    
    for v in range(1, graph.n + 1):
        if side[v] == UNASSIGNED:
            # what vertex v contributes if placed in X
            wX = sigma(graph, v, Y, side)
            # what vertex v contributes if placed in Y
            wY = sigma(graph, v, X, side)
            if wX > wY:
                side[v] = X
            else:
                side[v] = Y
                
    return side

# def semi_greedy_construct(graph: Graph, alpha: float = 0.5) -> list:
#     side = _seed_from_max_edge(graph)
    
#     while UNASSIGNED in side[1:]:
#         candidates = []
#         for v in range(1, graph.n + 1):
#             if side[v] == UNASSIGNED:
#                 wX = sigma(graph, v, Y, side)
#                 wY = sigma(graph, v, X, side)
#                 candidates.append((v, wX, wY))
                
#         flat = [val for _, wX, wY in candidates for val in (wX, wY)]
            
#         wmax = max(flat)
#         wmin = min(flat)
        
#         mu = wmin + alpha * (wmax - wmin)
        
#         rcl = []
#         for v, wX, wY in candidates:
#             if max(wX, wY) >= mu:
#                 rcl.append((v, wX, wY))
                
#         chosen = random.choice(rcl)
        
#         v, wX, wY = chosen
#         if wX > wY:
#             side[v] = X
#         else:
#             side[v] = Y
            
#     return side

def semi_greedy_construct(graph: Graph, alpha: float = 0.5) -> list:
    side = _seed_from_max_edge(graph)

    # wX_arr[v] == sigma(graph, v, Y, side)  (value of placing v in X)
    # wY_arr[v] == sigma(graph, v, X, side)  (value of placing v in Y)
    # maintained incrementally instead of recomputed from scratch each pass
    wX_arr = [0] * (graph.n + 1)
    wY_arr = [0] * (graph.n + 1)

    def propagate(v, s):
        # v was just placed on side s; update its still-unassigned neighbors
        for u, w in graph.adjacency_list[v]:
            if side[u] == UNASSIGNED:
                if s == X:
                    wY_arr[u] += w
                else:
                    wX_arr[u] += w

    # apply the effect of the two seed vertices placed by _seed_from_max_edge
    for v in range(1, graph.n + 1):
        if side[v] != UNASSIGNED:
            propagate(v, side[v])

    while UNASSIGNED in side[1:]:
        candidates = []
        for v in range(1, graph.n + 1):
            if side[v] == UNASSIGNED:
                candidates.append((v, wX_arr[v], wY_arr[v]))

        flat = [val for _, wX, wY in candidates for val in (wX, wY)]

        wmax = max(flat)
        wmin = min(flat)

        mu = wmin + alpha * (wmax - wmin)

        rcl = []
        for v, wX, wY in candidates:
            if max(wX, wY) >= mu:
                rcl.append((v, wX, wY))

        chosen = random.choice(rcl)

        v, wX, wY = chosen
        s = X if wX > wY else Y
        side[v] = s
        propagate(v, s)

    return side


def semi_greedy_construct_2(graph: Graph, alpha: float = 0.5) -> list:
    side = _seed_from_max_edge(graph)

    # wX_arr[v] == sigma(graph, v, Y, side)  (value of placing v in X)
    # wY_arr[v] == sigma(graph, v, X, side)  (value of placing v in Y)
    # maintained incrementally instead of recomputed from scratch each pass
    wX_arr = [0] * (graph.n + 1)
    wY_arr = [0] * (graph.n + 1)

    def propagate(v, s):
        # v was just placed on side s; update its still-unassigned neighbors
        for u, w in graph.adjacency_list[v]:
            if side[u] == UNASSIGNED:
                if s == X:
                    wY_arr[u] += w
                else:
                    wX_arr[u] += w

    # apply the effect of the two seed vertices placed by _seed_from_max_edge
    for v in range(1, graph.n + 1):
        if side[v] != UNASSIGNED:
            propagate(v, side[v])

    while UNASSIGNED in side[1:]:
        candidates = []
        for v in range(1, graph.n + 1):
            if side[v] == UNASSIGNED:
                candidates.append((v, wX_arr[v], wY_arr[v]))

        flat = [val for _, wX, wY in candidates for val in (wX, wY)]

        wmax = max(flat)
        wmin = min(flat)

        mu = wmin + alpha * (wmax - wmin)

        rcl = []
        for v, wX, wY in candidates:
            if max(wX, wY) >= mu:
                rcl.append((v, wX, wY))

        # g values for all candidates in rcl
        rcl_weights = [max(wX, wY) for _, wX, wY in rcl]
        gmax = max(rcl_weights)
        gmin = min(rcl_weights)
        
        if gmin < 0:
            rcl_weights = [w - gmin for w in rcl_weights]
        
        if gmax == gmin: 
            chosen = random.choice(rcl)
        else: 
            chosen = random.choices(rcl, weights=rcl_weights, k = 1)[0]
        
        v, wX, wY = chosen
        s = X if wX > wY else Y
        side[v] = s
        propagate(v, s)

    return side


 
def local_search(graph: Graph, side: list) -> tuple:
    side = side.copy()  # local copy
    iteration_count = 0

    delta_arr = [0 for _ in range(graph.n + 1)]
    for v in range(1, graph.n + 1):
        delta_arr[v] = delta(graph, v, side)

    while True:
        # find the vertex (1..n) with the max delta
        best_v = max(range(1, graph.n + 1), key=lambda v: delta_arr[v])
        best_delta = delta_arr[best_v]

        if best_delta > 0:
            side[best_v] = 1 - side[best_v] # side flipped
            iteration_count += 1

            # own delta changed
            delta_arr[best_v] = delta(graph, best_v, side)

            # neighbors' deltas changed too
            for u, _ in graph.adjacency_list[best_v]:
                delta_arr[u] = delta(graph, u, side)
        else:
            break

    return (side, iteration_count)
  

def grasp(graph: Graph, max_iterations: int, alpha = 0.5) -> tuple:
    best_side = None
    best_weight = None
    
    for _ in range(max_iterations):
        candidate_side = semi_greedy_construct(graph, alpha)
        candidate_side, _ = local_search(graph, candidate_side)
        candidate_weight = cut_weight(graph, candidate_side)
        
        if best_side is None or candidate_weight > best_weight:
            best_side = candidate_side
            best_weight = candidate_weight
    
    return (best_side, best_weight)

def grasp_2(graph: Graph, max_iterations: int, alpha = 0.5) -> tuple:
    best_side = None
    best_weight = None
    
    for _ in range(max_iterations):
        candidate_side = semi_greedy_construct_2(graph, alpha)
        candidate_side, _ = local_search(graph, candidate_side)
        candidate_weight = cut_weight(graph, candidate_side)
        
        if best_side is None or candidate_weight > best_weight:
            best_side = candidate_side
            best_weight = candidate_weight
    
    return (best_side, best_weight)
