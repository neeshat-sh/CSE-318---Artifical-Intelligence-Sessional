from graph import Graph, read_graph

# side labels = {0, 1}

def sigma(graph: Graph, v: int, target_side: int, side: list) -> int:
    total_weight = 0
    # adds up weights of edges to target_side : v placed in other
    for u, w in graph.adjacency_list[v]:
        if side[u] == target_side:
            total_weight += w
            
    return total_weight

def delta(graph: Graph, v: int, side: list) -> int:
    own_side = side[v]
    other_side = 1 - own_side
    
    sigma_own = sigma(graph, v, own_side, side) # value of sigma when moved
    sigma_other = sigma(graph, v, other_side, side) # value of sigma when stayed
    
    return sigma_own - sigma_other

def cut_weight(graph: Graph, side: list) -> int:
    total_weight = 0
    for u, v, w in graph.edge_list:
        if side[u] != side[v]:
            total_weight += w
            
    return total_weight

    
            