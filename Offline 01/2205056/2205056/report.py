import csv

from astar import a_star_search
from heuristic import hamming, manhattan, euclidean, linear_conflict, custom_heuristic


HEURISTICS = {
    'hamming': hamming,
    'manhattan': manhattan,
    'euclidean': euclidean,
    'linear_conflict': linear_conflict,
    'custom': custom_heuristic,
}


def read_from_file(filename):
    boards = []
    with open(filename, 'r') as file:
        lines = iter(file)
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            grid_size = int(line)
            board = [list(map(int, next(lines).split())) for _ in range(grid_size)]
            boards.append(board)
    return boards


def prompt_heuristic():
    options = list(HEURISTICS.keys())
    while True:
        print("Available heuristics:")
        for i, name in enumerate(options, start=1):
            print(f"  {i}. {name}")
        choice = input(f"Choose a heuristic [1-{len(options)}] (default: custom): ").strip()

        if choice == "":
            return HEURISTICS['custom']

        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return HEURISTICS[options[int(choice) - 1]]

        if choice in HEURISTICS:
            return HEURISTICS[choice]

        print(f"'{choice}' is not valid -- pick a number from the list or type the name exactly.\n")


def prompt_filename(prompt_text, default):
    value = input(f"{prompt_text} (default: {default}): ").strip()
    return value if value else default


def prompt_time_limit(default=90):
    while True:
        value = input(f"Per-run time limit in seconds (default: {default}): ").strip()
        if value == "":
            return default
        try:
            return float(value)
        except ValueError:
            print(f"'{value}' is not a valid number -- try again.\n")


def main():
    print("=== Weighted A* Puzzle Runner ===\n")

    input_file = prompt_filename("Input puzzle file", "report_input.txt")
    heuristic_fn = prompt_heuristic()
    output_file = prompt_filename("Output CSV filename", "weighted_astar_results.csv")
    time_limit = prompt_time_limit()

    print() 

    boards = read_from_file(input_file)
    weights = [1.0, 1.2, 2.0, 5.0]
    total_runs = len(boards) * len(weights)
    run_count = 0

    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'board', 'weight', 'moves', 'nodes_explored', 'time_sec', 'timed_out'
        ])
        writer.writeheader()

        for board_idx, board in enumerate(boards, start=1):
            for weight in weights:
                run_count += 1
                print(f"[{run_count}/{total_runs}] board={board_idx} W={weight} ... running", flush=True)

                num_moves, num_explored_nodes, path, elapsed, timed_out = a_star_search(
                    board, heuristic_fn, weight, time_limit=time_limit
                )

                row = {
                    'board': board_idx,
                    'weight': weight,
                    'moves': num_moves if num_moves is not None else 'DNF',
                    'nodes_explored': num_explored_nodes,
                    'time_sec': round(elapsed, 2),
                    'timed_out': timed_out,
                }
                writer.writerow(row)
                f.flush()

                status = f"TIMED OUT after {elapsed:.1f}s (explored {num_explored_nodes} nodes)" if timed_out else \
                          f"moves={num_moves} nodes={num_explored_nodes} ({elapsed:.2f}s)"
                print(f"[{run_count}/{total_runs}] board={board_idx} W={weight} -> {status}", flush=True)

    print(f"\nDone. Results written to {output_file}")


if __name__ == "__main__":
    main()