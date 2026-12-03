"""
main.py

Single-graph driver: reads ONE graph from INPUT_FILE and runs every
registered algorithm (across every configured alpha) on just that graph.

WHERE TO MAKE CHANGES FOR A NEW TASK:
  1. INPUT_FILE     -- path to the one graph file you were given
  2. ALPHAS_TO_RUN   -- which alpha values to test on it
  3. ALGORITHMS      -- registry of "label -> function"; add/remove entries
  4. GRASP_ITERATIONS / N_TRIALS -- tunable knobs for whatever a new variant needs
Everything from "CORE DRIVER" onward should not need edits for a typical task.
"""

import csv
import hashlib
import random

from graph import read_graph
from core import cut_weight
from algorithms import (
    randomized_maxcut,
    greedy_construct,
    semi_greedy_construct,
    semi_greedy_construct_2,
    local_search,
    grasp,
    grasp_2,
)

# ============================================================
# 1. CONFIG -- edit these for each new task
# ============================================================

INPUT_FILE = "input.txt"
OUTPUT_CSV = "results.csv"

# EDIT ME: which alpha values to test.
ALPHAS_TO_RUN = [0.3, 0.7]

# EDIT ME: knobs any registered algorithm might need.
GRASP_ITERATIONS = 20
N_TRIALS = 30  # for anything that reports an average over several runs

SEED_BASE = 1000

# ============================================================
# 2. ALGORITHM REGISTRY -- add/remove entries here
# ============================================================
# Every function must have signature (graph, seed, alpha) -> a single number.
# `seed` is already unique per (label, alpha) call -- just random.seed(seed)
# as the first line of any new variant. 

def _randomized(graph, seed, alpha):
    random.seed(seed)
    return round(randomized_maxcut(graph, N_TRIALS), 2)


def _greedy(graph, seed, alpha):
    return cut_weight(graph, greedy_construct(graph))  # deterministic


def _semi_greedy_avg(graph, seed, alpha):
    random.seed(seed)
    vals = [cut_weight(graph, semi_greedy_construct(graph, alpha)) for _ in range(N_TRIALS)]
    return round(sum(vals) / len(vals), 2)


def _local_search_avg(graph, seed, alpha):
    random.seed(seed)
    vals = []
    for _ in range(N_TRIALS):
        side = semi_greedy_construct(graph, alpha)
        final_side, _ = local_search(graph, side)
        vals.append(cut_weight(graph, final_side))
    return round(sum(vals) / len(vals), 2)


def _grasp_uniform(graph, seed, alpha):
    random.seed(seed)
    _, best = grasp(graph, GRASP_ITERATIONS, alpha)
    return best


def _grasp_biased(graph, seed, alpha):
    random.seed(seed)
    _, best = grasp_2(graph, GRASP_ITERATIONS, alpha)
    return best


# EDIT ME: register every algorithm variant you want as a column in the
# output table. Key = column label (shown in CSV/console), value = function above.
ALGORITHMS = {
    "Randomized (avg)": _randomized,
    "Greedy": _greedy,
    "Semi-Greedy (avg)": _semi_greedy_avg,
    "Local Search (avg)": _local_search_avg,
    "GRASP-1 (uniform)": _grasp_uniform,
    "GRASP-2 (biased)": _grasp_biased,
}

# ============================================================
# 3. CORE DRIVER 
# ============================================================

def seed_for(algo_label, alpha):
    """Deterministic seed per (algorithm, alpha), independent of run order --
    lets you regenerate any single cell on demand (see reproduce_cell)."""
    key = f"{algo_label}|{alpha}"
    digest = hashlib.md5(key.encode()).hexdigest()
    return SEED_BASE + int(digest[:8], 16) % 1_000_000


def run_all(graph, alphas=None, algorithms=None):
    """Runs every (alpha, algorithm) combination on the one loaded graph.
    Returns a list of result rows (long format: one row per cell)."""
    alphas = alphas if alphas is not None else ALPHAS_TO_RUN
    algorithms = algorithms if algorithms is not None else ALGORITHMS

    rows = []
    print(f"Graph: |V|={graph.n}, |E|={len(graph.edge_list)}")
    for alpha in alphas:
        for label, fn in algorithms.items():
            seed = seed_for(label, alpha)
            value = fn(graph, seed, alpha)
            print(f"  alpha={alpha}  {label}: {value}")
            rows.append({
                "|V|": graph.n,
                "|E|": len(graph.edge_list),
                "alpha": alpha,
                "algorithm": label,
                "value": value,
            })
    return rows


def reproduce_cell(graph, algo_label, alpha):
    """Regenerate a single (algorithm, alpha) result in isolation, e.g.
    reproduce_cell(g, "GRASP-2 (biased)", 0.7)."""
    seed = seed_for(algo_label, alpha)
    value = ALGORITHMS[algo_label](graph, seed, alpha)
    print(f"alpha={alpha}  {algo_label}: {value}")
    return value


def write_csv(rows, path=OUTPUT_CSV):
    if not rows:
        print("No rows to write.")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to '{path}'.")


def print_comparison_table(rows, algorithms=None):
    """Pretty-prints alpha (rows) x algorithm (columns) directly to console."""
    algorithms = algorithms if algorithms is not None else ALGORITHMS
    labels = list(algorithms.keys())

    grouped = {}
    for r in rows:
        grouped.setdefault(r["alpha"], {})[r["algorithm"]] = r["value"]

    col_width = max(14, max((len(l) for l in labels), default=14) + 2)
    header = f"{'alpha':<8}" + "".join(f"{l:<{col_width}}" for l in labels)
    print("\n" + header)
    print("-" * len(header))
    for alpha, values in sorted(grouped.items()):
        line = f"{alpha:<8}"
        line += "".join(f"{values.get(l, ''):<{col_width}}" for l in labels)
        print(line)


if __name__ == "__main__":
    g = read_graph(INPUT_FILE)
    results = run_all(g)
    write_csv(results)
    print_comparison_table(results)

    # To regenerate a single cell on demand (e.g. during evaluation):
    #   reproduce_cell(g, "GRASP-2 (biased)", 0.7)