from pathlib import Path

import tsplib95


SOURCE_DIR = Path("tsplib_original")
OUTPUT_DIR = Path("benchmark_instances")

INSTANCES = (
    ("gr17", "gr17.tsp"),
    ("gr21", "gr21.tsp"),
    ("ft53", "ft53.atsp"),
    ("kroA100", "kroA100.tsp"),
    ("rbg323", "rbg323.atsp"),
)


def convert_instance(name: str, filename: str) -> None:
    input_path = SOURCE_DIR / filename
    output_path = OUTPUT_DIR / f"{name}.txt"

    problem = tsplib95.load(input_path)

    nodes = list(problem.get_nodes())
    n = len(nodes)

    matrix = [
        [
            int(problem.get_weight(i, j))
            for j in nodes
        ]
        for i in nodes
    ]

    # Our assignment requires Cost(i, i) = 0.
    # Some TSPLIB ATSP instances use a very large diagonal
    # value to prohibit self-travel.
    for i in range(n):
        matrix[i][i] = 0

    assert len(matrix) == n
    assert all(len(row) == n for row in matrix)

    symmetric = all(
        matrix[i][j] == matrix[j][i]
        for i in range(n)
        for j in range(n)
    )

    with open(output_path, "w") as file:
        file.write(f"{n}\n")

        for row in matrix:
            file.write(
                " ".join(map(str, row)) + "\n"
            )

    print(
        f"{name:<8} "
        f"{n:>3} cities | "
        f"{'symmetric' if symmetric else 'asymmetric'} | "
        f"{output_path}"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    for name, filename in INSTANCES:
        convert_instance(name, filename)


if __name__ == "__main__":
    main()