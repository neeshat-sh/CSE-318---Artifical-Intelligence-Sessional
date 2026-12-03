"""
runner.py

Runs Randomized, Greedy, Semi-Greedy, Local Search, and GRASP on every
benchmark graph in GRAPH_DIR, and writes results to OUTPUT_CSV.

Each algorithm, for each graph, is seeded independently (see seed_for()).
Any single algorithm on any single graph can be regenerated in
isolation -- e.g. just GRASP on G22 -- without needing to replay the other
algorithms or other graphs first. See reproduce_one() below.
"""

import csv
import glob
import os
import random
import re

from graph import read_graph
from core import cut_weight
from algorithms import (
    randomized_maxcut,
    greedy_construct,
    semi_greedy_construct,
    local_search,
    grasp,
)

GRAPH_DIR = "set1"
GRAPH_PATTERN = "g*.rud"
OUTPUT_CSV = "2205056_results.csv"

N_RANDOM_TRIALS = 100
N_SEMI_GREEDY_TRIALS = 30
N_LOCAL_SEARCH_RESTARTS = 50
GRASP_MAX_ITERATIONS = 50
ALPHA = 0.5
SEED_BASE = 1000

# distinct offset per algorithm so each can be seeded independently
ALGO_OFFSET = {
    "randomized": 1,
    "semi_greedy": 2,
    "local_search": 3,
    "grasp": 4,
}


def seed_for(graph_num, algo):
    """Deterministic, algorithm-specific seed: same graph+algo always
    gives the same seed, regardless of what else has run before it."""
    return SEED_BASE + graph_num * 10 + ALGO_OFFSET[algo]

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

CSV_HEADER = [
    "Name", "|V|", "|E|",
    "Randomized-1 (avg)",
    "Greedy-1",
    "Semi-greedy-1 (avg)", "alpha",
    "Local-1 iterations (avg)", "Local-1 value (avg)",
    "GRASP-1 iterations", "GRASP-1 value (best)",
    "Known best/upper bound",
]


def graph_number(path):
    return int(re.search(r"(\d+)", os.path.basename(path)).group(1))


def run_randomized(g, num):
    random.seed(seed_for(num, "randomized"))
    return round(randomized_maxcut(g, N_RANDOM_TRIALS), 2)


def run_greedy(g, _):
    return cut_weight(g, greedy_construct(g))  # deterministic, no seed needed


def run_semi_greedy(g, num):
    random.seed(seed_for(num, "semi_greedy"))
    vals = [cut_weight(g, semi_greedy_construct(g, ALPHA)) for _ in range(N_SEMI_GREEDY_TRIALS)]
    return round(sum(vals) / len(vals), 2)


def run_local_search(g, num):
    random.seed(seed_for(num, "local_search"))
    iters, vals = [], []
    for _ in range(N_LOCAL_SEARCH_RESTARTS):
        side = semi_greedy_construct(g, ALPHA)
        final_side, n_iters = local_search(g, side)
        iters.append(n_iters)
        vals.append(cut_weight(g, final_side))
    return round(sum(iters) / len(iters), 2), round(sum(vals) / len(vals), 2)


def run_grasp(g, num):
    random.seed(seed_for(num, "grasp"))
    _, best = grasp(g, GRASP_MAX_ITERATIONS, ALPHA)
    return best


ALGORITHMS = {
    "randomized": run_randomized,
    "greedy": run_greedy,
    "semi_greedy": run_semi_greedy,
    "local_search": run_local_search,
    "grasp": run_grasp,
}


def process_graph(path):
    num = graph_number(path)
    name = f"G{num}"
    g = read_graph(path)

    ls_iters, ls_avg = run_local_search(g, num)

    return {
        "Name": name,
        "|V|": g.n,
        "|E|": len(g.edge_list),
        "Randomized-1 (avg)": run_randomized(g, num),
        "Greedy-1": run_greedy(g, num),
        "Semi-greedy-1 (avg)": run_semi_greedy(g, num),
        "alpha": ALPHA,
        "Local-1 iterations (avg)": ls_iters,
        "Local-1 value (avg)": ls_avg,
        "GRASP-1 iterations": GRASP_MAX_ITERATIONS,
        "GRASP-1 value (best)": run_grasp(g, num),
        "Known best/upper bound": KNOWN_BEST.get(name, ""),
    }


def reproduce_one(graph_path, algorithm=None):
    """Regenerate results for one graph -- optionally just one algorithm.

    algorithm: one of "randomized", "greedy", "semi_greedy", "local_search",
    "grasp", or None to run all five. Matches exactly what process_graph()
    would have produced for this (graph, algorithm) pair in the full run.
    """
    num = graph_number(graph_path)
    g = read_graph(graph_path)

    if algorithm is None:
        row = process_graph(graph_path)
        for k, v in row.items():
            print(f"{k}: {v}")
        return row

    result = ALGORITHMS[algorithm](g, num)
    print(f"G{num} -- {algorithm}: {result}")
    return result


def main():
    paths = sorted(glob.glob(os.path.join(GRAPH_DIR, GRAPH_PATTERN)), key=graph_number)
    if not paths:
        print(f"No graph files found in '{GRAPH_DIR}' matching '{GRAPH_PATTERN}'.")
        return

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        for i, path in enumerate(paths, 1):
            print(f"[{i}/{len(paths)}] {os.path.basename(path)}")
            writer.writerow(process_graph(path))

    print(f"\nDone. Results written to '{OUTPUT_CSV}'.")


if __name__ == "__main__":
    main()
    #   reproduce_one("set1/g22.rud")                     # all 5 algorithms
    #   reproduce_one("set1/g22.rud", "grasp")            # just GRASP on G22
    #   reproduce_one("set1/g43.rud", "local_search")     # just local search on G43
