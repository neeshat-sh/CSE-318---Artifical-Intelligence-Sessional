# Need	                    Uniform (all equal)	                Weighted (favor some)

# One pick	            random.choice(seq)	                random.choices(seq, weights=w, k=1)[0]

# Several picks, 
# no duplicates	        random.sample(seq, k)	            (not built-in — see below)

# Several picks, 
# duplicates OK	        random.choices(seq, k=n)	        random.choices(seq, weights=w, k=n)

# Reorder everything	random.shuffle(seq) (in-place)	        —

# "With probability 
# p, do X"	            random.random() < p	                    —

# Raw number 
# in a range	        random.randint(a,b) (ints) / 
#                      random.uniform(a,b) (floats)	            —

# weighted sampling without replacement
# Manual, repeated weighted draw-and-remove
pool = list(rcl)
weights = list(rcl_weights)
picked = []
for _ in range(k):
    choice = random.choices(pool, weights=weights, k=1)[0]
    idx = pool.index(choice)
    picked.append(pool.pop(idx))
    weights.pop(idx)



noise_scale = 5.0  # a single tunable constant, same for every candidate this run
# noise_scale = 0.1 * average_g_value
noisy_candidates = []
for v, wX, wY in candidates:
    g_v = max(wX, wY)
    noisy_g = g_v + random.gauss(0, noise_scale)  # fresh random draw each iteration
    noisy_candidates.append((v, wX, wY, noisy_g))


  
# random.betavariate(a, b) takes two shape parameters:
# a == b → symmetric around 0.5
# Both large (like a=b=2) → probability mass bunches up in the middle, tapering toward the edges — bell-ish, but naturally clipped to [0,1] (unlike a Gaussian, which would need manual clamping to stay in range)
# Both small (like a=b=0.5) → the opposite: mass piles up near 0 and 1, rarely picking values near the middle
# a=b=1 → collapses to plain random.uniform(0,1)
# α is only meaningful in [0, 1]; anything outside that range doesn't correspond to a valid RCL rule
# betavariate is mathematically defined only on [0,1], so every draw is automatically valid
alpha = random.betavariate(2, 2)  # a fresh, different alpha each iteration


def semi_greedy_construct_cardinality(graph: Graph, k: int) -> list:
    side = _seed_from_max_edge(graph)

    wX_arr = [0] * (graph.n + 1)
    wY_arr = [0] * (graph.n + 1)

    def propagate(v, s):
        for u, w in graph.adjacency_list[v]:
            if side[u] == UNASSIGNED:
                if s == X:
                    wY_arr[u] += w
                else:
                    wX_arr[u] += w

    for v in range(1, graph.n + 1):
        if side[v] != UNASSIGNED:
            propagate(v, side[v])

    while UNASSIGNED in side[1:]:
        candidates = []
        for v in range(1, graph.n + 1):
            if side[v] == UNASSIGNED:
                candidates.append((v, wX_arr[v], wY_arr[v]))

        # cardinality-based RCL: top-k by greedy value, instead of a mu threshold
        candidates.sort(key=lambda c: max(c[1], c[2]), reverse=True)
        rcl = candidates[:k]  # naturally handles "fewer than k left" -- just takes what's there

        chosen = random.choice(rcl)  # still uniform among the top-k

        v, wX, wY = chosen
        s = X if wX > wY else Y
        side[v] = s
        propagate(v, s)

    return side

def _grasp_cardinality(k):
    def fn(graph, seed, alpha):  # alpha ignored on purpose -- see note above
        random.seed(seed)
        _, best = grasp_generic(graph, GRASP_ITERATIONS, lambda: semi_greedy_construct_cardinality(graph, k))
        return best
    return fn

ALGORITHMS = {
    "GRASP-1 (value-based)": _grasp_uniform,
    "Cardinality k=3": _grasp_cardinality(3),
    "Cardinality k=5": _grasp_cardinality(5),
    "Cardinality k=10": _grasp_cardinality(10),
}


# place inside graph.py 
def average_degree(graph: Graph) -> float:
    return 2 * len(graph.edge_list) / graph.n


def max_degree_vertex(graph: Graph) -> tuple:
    """Returns (vertex, degree) for the highest-degree vertex."""
    v = max(range(1, graph.n + 1), key=lambda v: len(graph.adjacency_list[v]))
    return v, len(graph.adjacency_list[v])


def degree(graph: Graph, v: int) -> int:
    return len(graph.adjacency_list[v])

improving = [(v, delta_arr[v]) for v in range(1, g.n + 1) if delta_arr[v] > 0]
if improving:
    verts, deltas = zip(*improving) # split pair list into two parallel lists
    chosen_v = random.choices(verts, weights = deltas, k = 1)[0]
    
    
    
import numpy as np 
k = np.random.b