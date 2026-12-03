"""
main.py

WHERE TO MAKE CHANGES FOR A NEW TASK:
  1. GRAPHS_TO_RUN               -- which graph numbers to test
  2. ALPHAS_TO_RUN               -- which alpha values to test
  3. ALGORITHMS                  -- registry of "label -> function"; add/remove entries
  4. GRASP_ITERATIONS / N_TRIALS -- tunable knobs for whatever a new variant needs
Everything from "CORE DRIVER" onward should not need edits for a typical task.
"""

import csv
import glob
import hashlib
import os
import random
import re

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

GRAPH_DIR = "set1"
GRAPH_PATTERN = "g*.rud"
OUTPUT_CSV = "comparison.csv"

# EDIT ME: which graph numbers to test. Keep it short during a timed lab
# unless the task explicitly wants the full 54.
GRAPHS_TO_RUN = [1, 2, 3, 11, 12, 13]

# EDIT ME: which alpha values to test.
ALPHAS_TO_RUN = [0.3, 0.7]

# EDIT ME: GRASP iteration budget (and anything else a new variant needs).
GRASP_ITERATIONS = 20
N_TRIALS = 30  # for any algorithm that reports an average over several runs

SEED_BASE = 1000

# 24 known-best/upper-bound values from the assignment spec (optional --
# leave as-is, harmless if a graph you test isn't in here).
KNOWN_BEST = {
    "G1": 12078, "G2": 12084, "G3": 12077,
    "G11": 627, "G12": 621, "G13": 645,
    "G14": 3187, "G15": 3169, "G16": 3172,
    "G22": 14123, "G23": 14129, "G24": 14131,
    "G32": 1560, "G33": 1537, "G34": 1541,
    "G35": 8000, "G36": 7996, "G37": 8009,
    "G43": 7027, "G44": 7022, "G45": 7020,
    "G48": 6000, "G49": 6000, "G50": 5988,
}

# ============================================================
# 2. ALGORITHM REGISTRY -- add/remove entries here
# ============================================================
# Every function must have the signature (graph, seed, alpha) -> a single
# number (the value that goes in the comparison table for that cell).
# `seed` is already a unique, deterministic int per (graph, label, alpha)
# call -- just do `random.seed(seed)` as the first line of any new variant.
# For a deterministic algorithm (e.g. Greedy) that ignores randomness
# entirely, just ignore the seed argument -- see the commented example below.

def _grasp_uniform(graph, seed, alpha):
    random.seed(seed)
    _, best = grasp(graph, GRASP_ITERATIONS, alpha)
    return best


def _grasp_biased(graph, seed, alpha):
    random.seed(seed)
    _, best = grasp_2(graph, GRASP_ITERATIONS, alpha)
    return best


# --- examples, adapt as a new task requires ---
#
# def _greedy(graph, seed, alpha):
#     return cut_weight(graph, greedy_construct(graph))  # deterministic, no seed needed
#
# def _semi_greedy_avg(graph, seed, alpha):
#     random.seed(seed)
#     vals = [cut_weight(graph, semi_greedy_construct(graph, alpha)) for _ in range(N_TRIALS)]
#     return round(sum(vals) / len(vals), 2)
#
# def _local_search_from_semi_greedy(graph, seed, alpha):
#     random.seed(seed)
#     side = semi_greedy_construct(graph, alpha)
#     final_side, n_iters = local_search(graph, side)
#     return cut_weight(graph, final_side)

# EDIT ME: register every algorithm variant you want as a column in the
# output table. Key = column label (shown in the CSV/console), value = the
# function above.
ALGORITHMS = {
    "GRASP-1 (uniform)": _grasp_uniform,
    "GRASP-2 (biased)": _grasp_biased,
}

# ============================================================
# 3. CORE DRIVER 
# ============================================================

def graph_number(path):
    return int(re.search(r"(\d+)", os.path.basename(path)).group(1))


def find_graph_path(graph_num):
    candidates = glob.glob(os.path.join(GRAPH_DIR, GRAPH_PATTERN))
    for p in candidates:
        if graph_number(p) == graph_num:
            return p
    raise FileNotFoundError(f"No graph file found for G{graph_num} in '{GRAPH_DIR}'")


def seed_for(graph_num, algo_label, alpha):
    """Deterministic seed for one (graph, algorithm, alpha) cell, independent
    of run order or of what other algorithms/alphas are configured -- so any
    single cell can be regenerated on demand (see reproduce_cell below).
    Uses md5 rather than Python's built-in hash(), since hash() on strings
    is randomized per-process and would NOT reproduce the same seed twice."""
    key = f"{graph_num}|{algo_label}|{alpha}"
    digest = hashlib.md5(key.encode()).hexdigest()
    return SEED_BASE + int(digest[:8], 16) % 1_000_000


def run_all(graphs=None, alphas=None, algorithms=None):
    """Runs every (graph, alpha, algorithm) combination and returns a list of
    result rows (long format: one row per cell)."""
    graphs = graphs if graphs is not None else GRAPHS_TO_RUN
    alphas = alphas if alphas is not None else ALPHAS_TO_RUN
    algorithms = algorithms if algorithms is not None else ALGORITHMS

    rows = []
    for graph_num in graphs:
        path = find_graph_path(graph_num)
        g = read_graph(path)
        name = f"G{graph_num}"
        print(f"--- {name} (|V|={g.n}, |E|={len(g.edge_list)}) ---")

        for alpha in alphas:
            for label, fn in algorithms.items():
                seed = seed_for(graph_num, label, alpha)
                value = fn(g, seed, alpha)
                print(f"  alpha={alpha}  {label}: {value}")
                rows.append({
                    "Name": name,
                    "|V|": g.n,
                    "|E|": len(g.edge_list),
                    "alpha": alpha,
                    "algorithm": label,
                    "value": value,
                    "Known best/upper bound": KNOWN_BEST.get(name, ""),
                })
    return rows


def reproduce_cell(graph_num, algo_label, alpha):
    """Regenerate a single (graph, algorithm, alpha) result in isolation --
    e.g. reproduce_cell(11, "GRASP-2 (biased)", 0.7)."""
    path = find_graph_path(graph_num)
    g = read_graph(path)
    seed = seed_for(graph_num, algo_label, alpha)
    value = ALGORITHMS[algo_label](g, seed, alpha)
    print(f"G{graph_num}  alpha={alpha}  {algo_label}: {value}")
    return value


def write_long_csv(rows, path=OUTPUT_CSV):
    """One row per (graph, alpha, algorithm)"""
    if not rows:
        print("No rows to write.")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to '{path}'.")


def print_comparison_table(rows, algorithms=None):
    """prints a pivoted comparison table to the console: one line per
    (graph, alpha), one column per algorithm."""
    algorithms = algorithms if algorithms is not None else ALGORITHMS
    labels = list(algorithms.keys())

    # group rows by (graph, alpha)
    grouped = {}
    for r in rows:
        key = (r["Name"], r["alpha"])
        grouped.setdefault(key, {})[r["algorithm"]] = r["value"]

    col_width = max(12, max((len(l) for l in labels), default=12) + 2)
    header = f"{'Graph':<8}{'alpha':<8}" + "".join(f"{l:<{col_width}}" for l in labels) + "known best"
    print("\n" + header)
    print("-" * len(header))
    for (name, alpha), values in sorted(grouped.items()):
        known = KNOWN_BEST.get(name, "")
        line = f"{name:<8}{alpha:<8}"
        line += "".join(f"{values.get(l, ''):<{col_width}}" for l in labels)
        line += str(known)
        print(line)


if __name__ == "__main__":
    results = run_all()
    write_long_csv(results)
    print_comparison_table(results)

    # To regenerate a single cell on demand (e.g. during evaluation):
    #   reproduce_cell(11, "GRASP-2 (biased)", 0.7)
