"""
Typical lab-test workflow:
    1. Add the input file(s).
    2. Register any newly implemented strategy.
    3. Describe the comparison in EXPERIMENTS.
    4. Optionally add a custom statistic.
    5. Run:
           python main.py
       or:
           python main.py path/to/one_input.txt

All individual runs and summary rows are written to ONE central CSV file.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from greedy import greedy_tsp
from models import SAConfig, TSPInstance
from reporting import format_tour
from sa_strategies import (
    SAStrategies,
    greedy_initializer,
    random_initializer,
    two_opt_neighbor,
    swap_neighbor,
    insertion_neighbor,
    random_neighbor,
    metropolis_acceptance,
    geometric_cooling,
)
from simulated_annealing import simulated_annealing
from utils import read_input


# =====================================================================
# =====================================================================
#                    EDIT ZONE 1
#                  INPUTS, OUTPUTS, REPEATS
# =====================================================================
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

# Add/remove benchmark graph / cost-matrix files here.
# Keys are short names used in console output and CSV.
INSTANCE_FILES = {
    # "input": BASE_DIR / "input.txt",
    "ft53": BASE_DIR / "benchmark_instances" / "ft53.txt",
    # "gr17": BASE_DIR / "benchmark_instances" / "gr17.txt",
    # "kroA100": BASE_DIR / "benchmark_instances" / "kroA100.txt",
}

# Optional. Leave unknown instances out.
KNOWN_OPTIMUMS = {
    "ft53": 6905,
    # "gr17": 2085,
    # "gr21": 2707,
    # "kroA100": 21282,
    # "rbg323": 1326,
}

# Used for repeated randomized runs.
SEEDS = [11, 22, 33, 44, 55]

# One central output file for EVERYTHING.
OUTPUT_CSV = BASE_DIR / "lab_results.csv"

# "overwrite" = start fresh every execution.
# "append"    = preserve old rows and add this execution's rows.
CSV_MODE = "overwrite"

# If True, every result can also report improvement against one fixed
# Greedy baseline. The baseline is evaluated once per input instance.
COMPUTE_GREEDY_BASELINE = True
BASELINE_GREEDY_NAME = "nearest_neighbor"


# =====================================================================
# =====================================================================
#                    EDIT ZONE 2
#                    STRATEGY REGISTRIES
# =====================================================================
# =====================================================================
#
# Example:
#
# from my_strategies import cheapest_insertion_greedy, reverse_or_swap
#
# GREEDY_ALGORITHMS["cheapest_insertion"] = cheapest_insertion_greedy
# NEIGHBOR_GENERATORS["reverse_or_swap"] = reverse_or_swap
#

GREEDY_ALGORITHMS: dict[str, Callable] = {
    "nearest_neighbor": greedy_tsp,

    # Add new Greedy algorithms here:
    # "cheapest_insertion": cheapest_insertion_greedy,
    # "randomized_greedy": randomized_greedy,
}

INITIALIZERS: dict[str, Callable] = {
    "random": random_initializer,
    "greedy": greedy_initializer,

    # "my_initializer": my_initializer,
}

NEIGHBOR_GENERATORS: dict[str, Callable] = {
    "two_opt": two_opt_neighbor,
    "swap": swap_neighbor,
    "insertion": insertion_neighbor,

    # "mixed" randomly picks from the available built-in move types.
    "mixed": random_neighbor,

    # "my_neighbor": my_neighbor,
}

ACCEPTANCE_RULES: dict[str, Callable] = {
    "metropolis": metropolis_acceptance,

    # "threshold": threshold_acceptance,
}

COOLING_SCHEDULES: dict[str, Callable] = {
    "geometric": geometric_cooling,

    # "linear": linear_cooling,
}


# =====================================================================
# =====================================================================
#                       EDIT ZONE 3
#                     EXPERIMENT REQUESTS
# =====================================================================
# =====================================================================
#
#
# Each experiment contains:
#
#   name:
#       Label written to console / CSV.
#
#   enabled:
#       True to run, False to ignore.
#
#   instances:
#       "all"
#       OR ["ft53", "gr17"]
#
#   repeats:
#       Default repetitions for SA variants in that experiment.
#
#   base:
#       Settings shared by all variants.
#
#   variants:
#       Things being compared. A variant can be a Greedy algorithm or SA.
#       Variant settings OVERRIDE base settings.
#
# SA setting names understood by the template:
#
#   initializer
#   neighbor
#   acceptance
#   cooling_schedule
#   initial_temperature
#   cooling_rate
#   minimum_temperature
#   iterations_per_temperature
#   max_iterations
#
# Greedy setting:
#
#   greedy
#
# ---------------------------------------------------------------------
# EXAMPLE A: Greedy vs SA
# ---------------------------------------------------------------------
#
# {
#     "name": "greedy_vs_sa",
#     "enabled": True,
#     "instances": "all",
#     "repeats": 5,
#     "base": {
#         "initializer": "greedy",
#         "neighbor": "mixed",
#         "acceptance": "metropolis",
#         "cooling_schedule": "geometric",
#         "initial_temperature": 1000.0,
#         "cooling_rate": 0.995,
#     },
#     "variants": [
#         {
#             "label": "Nearest Neighbor",
#             "kind": "greedy",
#             "greedy": "nearest_neighbor",
#             "repeats": 1,
#         },
#         {
#             "label": "Simulated Annealing",
#             "kind": "sa",
#         },
#     ],
# }
#
# ---------------------------------------------------------------------
# EXAMPLE B: compare neighborhoods
# ---------------------------------------------------------------------
#
# "variants": [
#     {"label": "2-opt",     "kind": "sa", "neighbor": "two_opt"},
#     {"label": "Swap",      "kind": "sa", "neighbor": "swap"},
#     {"label": "Insertion", "kind": "sa", "neighbor": "insertion"},
#     {"label": "Mixed",     "kind": "sa", "neighbor": "mixed"},
# ]
#
# ---------------------------------------------------------------------
# EXAMPLE C: temperature sweep
# ---------------------------------------------------------------------
#
# "variants": [
#     {"label": "T0=100",  "kind": "sa", "initial_temperature": 100.0},
#     {"label": "T0=1000", "kind": "sa", "initial_temperature": 1000.0},
#     {"label": "T0=5000", "kind": "sa", "initial_temperature": 5000.0},
# ]
#
# ---------------------------------------------------------------------
# EXAMPLE D: compare two new Greedy algorithms
# ---------------------------------------------------------------------
#
# "variants": [
#     {"label": "Nearest",  "kind": "greedy", "greedy": "nearest_neighbor"},
#     {"label": "MyNewOne", "kind": "greedy", "greedy": "my_new_greedy"},
# ]
#
# You can mix Greedy and SA variants in the SAME experiment.

EXPERIMENTS = [
    {
        "name": "quick_lab_test",
        "enabled": True,
        "instances": "all",
        "repeats": 5,

        # Shared SA defaults for this experiment.
        "base": {
            "initializer": "greedy",
            "neighbor": "mixed",
            "acceptance": "metropolis",
            "cooling_schedule": "geometric",

            "initial_temperature": 1000.0,
            "cooling_rate": 0.995,
            "minimum_temperature": SAConfig.DEFAULT_MINIMUM_TEMPERATURE,
            "iterations_per_temperature": SAConfig.DEFAULT_ITERATIONS_PER_TEMPERATURE,
            "max_iterations": SAConfig.DEFAULT_MAX_ITERATIONS,
        },

        # -------------------------------------------------------------
        # MODIFY THESE VARIANTS IF NEEDED.
        # -------------------------------------------------------------
        "variants": [
            {
                "label": "Nearest Neighbor",
                "kind": "greedy",
                "greedy": "nearest_neighbor",
                "repeats": 1,
            },
            {
                "label": "SA - Mixed",
                "kind": "sa",
            },

            # Example:
            # {
            #     "label": "SA - Insertion",
            #     "kind": "sa",
            #     "neighbor": "insertion",
            # },
        ],
    },

    # Add another experiment dictionary here for
    # more than one comparison.
]


# =====================================================================
# =====================================================================
#                       EDIT ZONE 4
#                    EXTRA / CUSTOM METRICS
# =====================================================================
# =====================================================================
#
# Add any statistic that the lab question specifically requests.
# Return a dictionary; every key automatically becomes a CSV column.
#
# `result`   = AlgorithmResult / SAResult
# `instance` = TSPInstance
# `context`  = experiment/variant information
#
# Examples:
#
# return {
#     "accepted_ratio": (
#         result.accepted_moves / result.total_iterations
#         if getattr(result, "total_iterations", 0) else 0
#     )
# }
#
# Or calculate a statistic from result.tour / instance.cost_matrix.

def custom_metrics(
    result: Any,
    instance: TSPInstance,
    context: dict[str, Any],
) -> dict[str, Any]:
    return {}


# These metrics are summarized automatically.
# Add a field here if you want its average/min/max in summary rows.
SUMMARY_RULES = {
    "cost": ("min", "mean", "max"),
    "execution_time": ("mean",),
    "initial_cost": ("mean",),
    "accepted_moves": ("mean",),
    "worse_moves_accepted": ("mean",),
    "total_iterations": ("mean",),
    "gap_to_optimum_pct": ("mean",),
    "improvement_vs_greedy_pct": ("mean",),
}


# =====================================================================
# =====================================================================
#              NO EDITS BELOW
# =====================================================================
# =====================================================================


def load_instances() -> dict[str, TSPInstance]:
    """
    Normal mode:
        Uses INSTANCE_FILES.

    Quick lab-test mode:
        python main.py some_input.txt another_input.txt

    If command-line files are supplied, they replace INSTANCE_FILES for
    that execution.
    """
    if len(sys.argv) > 1:
        files = {
            Path(arg).stem: Path(arg)
            for arg in sys.argv[1:]
        }
    else:
        files = INSTANCE_FILES

    if not files:
        raise ValueError(
            "No input files configured. Add files to INSTANCE_FILES "
            "or run: python main.py path/to/input.txt"
        )

    instances: dict[str, TSPInstance] = {}

    for name, path in files.items():
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Input for '{name}' was not found: {path}"
            )

        instances[name] = read_input(str(path))

    return instances


def seed_for_trial(trial: int) -> int:
    """Return a repeatable seed even if repeats > len(SEEDS)."""
    index = trial - 1

    if index < len(SEEDS):
        return SEEDS[index]

    return 1000 + trial


def get_selected_instances(
    experiment: dict[str, Any],
    all_instances: dict[str, TSPInstance],
) -> dict[str, TSPInstance]:

    requested = experiment.get("instances", "all")

    if requested == "all":
        return all_instances

    selected = {}

    for name in requested:
        if name not in all_instances:
            raise KeyError(
                f"Experiment '{experiment['name']}' requested unknown "
                f"instance '{name}'."
            )

        selected[name] = all_instances[name]

    return selected


def make_sa_strategies(settings: dict[str, Any]) -> SAStrategies:
    initializer_name = settings.get("initializer", "random")
    neighbor_name = settings.get("neighbor", "two_opt")
    acceptance_name = settings.get("acceptance", "metropolis")
    cooling_name = settings.get("cooling_schedule", "geometric")

    try:
        initializer = INITIALIZERS[initializer_name]
        neighbor = NEIGHBOR_GENERATORS[neighbor_name]
        acceptance = ACCEPTANCE_RULES[acceptance_name]
        cooling = COOLING_SCHEDULES[cooling_name]
    except KeyError as error:
        raise KeyError(
            f"Unknown strategy name: {error}. "
            "Check LAB TEST EDIT ZONE 2."
        ) from error

    return SAStrategies(
        initializer=initializer,
        neighbor_generator=neighbor,
        acceptance_rule=acceptance,
        cooling_schedule=cooling,
    )


def make_sa_config(
    settings: dict[str, Any],
    seed: int,
) -> SAConfig:
    """
    If SAConfig later gains another field, this is the one engine helper
    you may need to extend.
    """
    return SAConfig(
        initial_temperature=settings.get(
            "initial_temperature",
            SAConfig.DEFAULT_INITIAL_TEMPERATURE,
        ),
        cooling_rate=settings.get(
            "cooling_rate",
            SAConfig.DEFAULT_COOLING_RATE,
        ),
        minimum_temperature=settings.get(
            "minimum_temperature",
            SAConfig.DEFAULT_MINIMUM_TEMPERATURE,
        ),
        iterations_per_temperature=settings.get(
            "iterations_per_temperature",
            SAConfig.DEFAULT_ITERATIONS_PER_TEMPERATURE,
        ),
        max_iterations=settings.get(
            "max_iterations",
            SAConfig.DEFAULT_MAX_ITERATIONS,
        ),
        random_seed=seed,
    )


def result_to_dict(result: Any) -> dict[str, Any]:
    """
    Automatically extracts dataclass fields.

    Advantage:
    if you later add a new statistic field to AlgorithmResult / SAResult,
    it will normally appear in the central CSV without changing this code.
    """
    if is_dataclass(result):
        data = asdict(result)
    elif hasattr(result, "__dict__"):
        data = vars(result).copy()
    else:
        data = {}

    # Format tour compactly instead of storing Python list syntax.
    if "tour" in data:
        data["tour"] = format_tour(data["tour"])

    # Keep the CSV simple if a future result contains nested values.
    for key, value in list(data.items()):
        if isinstance(value, (dict, tuple, set)):
            data[key] = str(value)

    return data


def run_greedy(
    instance: TSPInstance,
    algorithm_name: str,
):
    if algorithm_name not in GREEDY_ALGORITHMS:
        raise KeyError(
            f"Unknown Greedy algorithm '{algorithm_name}'. "
            "Register it in LAB TEST EDIT ZONE 2."
        )

    return GREEDY_ALGORITHMS[algorithm_name](instance)


def run_sa(
    instance: TSPInstance,
    settings: dict[str, Any],
    seed: int,
):
    config = make_sa_config(settings, seed)
    strategies = make_sa_strategies(settings)

    return simulated_annealing(
        instance,
        config,
        strategies,
    )


def calculate_gap(
    cost: float | int | None,
    optimum: float | int | None,
) -> float | None:
    if cost is None or optimum in (None, 0):
        return None

    return (cost - optimum) / optimum * 100


def calculate_improvement(
    baseline: float | int | None,
    cost: float | int | None,
) -> float | None:
    if baseline in (None, 0) or cost is None:
        return None

    return (baseline - cost) / baseline * 100


def build_greedy_baselines(
    instances: dict[str, TSPInstance],
) -> dict[str, float]:
    if not COMPUTE_GREEDY_BASELINE:
        return {}

    if BASELINE_GREEDY_NAME not in GREEDY_ALGORITHMS:
        raise KeyError(
            f"BASELINE_GREEDY_NAME '{BASELINE_GREEDY_NAME}' is not "
            "registered."
        )

    baselines = {}

    for instance_name, instance in instances.items():
        result = run_greedy(
            instance,
            BASELINE_GREEDY_NAME,
        )
        baselines[instance_name] = result.cost

    return baselines


def build_run_row(
    experiment_name: str,
    instance_name: str,
    instance: TSPInstance,
    variant: dict[str, Any],
    settings: dict[str, Any],
    trial: int,
    seed: int | None,
    result: Any,
    baseline_cost: float | int | None,
) -> dict[str, Any]:

    row: dict[str, Any] = {
        "row_type": "run",
        "experiment": experiment_name,
        "instance": instance_name,
        "cities": instance.number_of_cities,
        "variant": variant["label"],
        "kind": variant["kind"],
        "trial": trial,
        "seed": "" if seed is None else seed,
    }

    # Record the active algorithm / strategy settings.
    if variant["kind"] == "greedy":
        row["greedy_algorithm"] = settings.get(
            "greedy",
            BASELINE_GREEDY_NAME,
        )
    else:
        row.update({
            "initializer": settings.get("initializer", "random"),
            "neighbor": settings.get("neighbor", "two_opt"),
            "acceptance": settings.get("acceptance", "metropolis"),
            "cooling_schedule": settings.get(
                "cooling_schedule",
                "geometric",
            ),
            "initial_temperature": settings.get(
                "initial_temperature",
                SAConfig.DEFAULT_INITIAL_TEMPERATURE,
            ),
            "cooling_rate": settings.get(
                "cooling_rate",
                SAConfig.DEFAULT_COOLING_RATE,
            ),
            "minimum_temperature": settings.get(
                "minimum_temperature",
                SAConfig.DEFAULT_MINIMUM_TEMPERATURE,
            ),
            "iterations_per_temperature": settings.get(
                "iterations_per_temperature",
                SAConfig.DEFAULT_ITERATIONS_PER_TEMPERATURE,
            ),
            "max_iterations": settings.get(
                "max_iterations",
                SAConfig.DEFAULT_MAX_ITERATIONS,
            ),
        })

    # Automatically include fields already returned by your implementation.
    row.update(result_to_dict(result))

    cost = getattr(result, "cost", None)

    optimum = KNOWN_OPTIMUMS.get(instance_name)
    if optimum is not None:
        row["known_optimum"] = optimum
        row["gap_to_optimum_pct"] = calculate_gap(
            cost,
            optimum,
        )

    if baseline_cost is not None:
        row["greedy_baseline_cost"] = baseline_cost
        row["improvement_vs_greedy_pct"] = calculate_improvement(
            baseline_cost,
            cost,
        )

    # Hook for any lab-specific statistic.
    context = {
        "experiment": experiment_name,
        "instance_name": instance_name,
        "variant": variant,
        "settings": settings,
        "trial": trial,
        "seed": seed,
        "greedy_baseline_cost": baseline_cost,
        "known_optimum": optimum,
    }

    row.update(
        custom_metrics(
            result,
            instance,
            context,
        )
    )

    return row


def print_run(row: dict[str, Any]) -> None:
    """
    Compact console output. The CSV contains the full detail.
    """
    parts = [
        f"[RUN]",
        str(row["experiment"]),
        str(row["instance"]),
        str(row["variant"]),
        f"trial={row['trial']}",
    ]

    if row.get("seed", "") != "":
        parts.append(f"seed={row['seed']}")

    if "cost" in row:
        parts.append(f"cost={row['cost']}")

    if "execution_time" in row:
        parts.append(
            f"time={float(row['execution_time']):.4f}s"
        )

    if row.get("gap_to_optimum_pct") is not None:
        parts.append(
            f"gap={float(row['gap_to_optimum_pct']):.2f}%"
        )

    if row.get("improvement_vs_greedy_pct") is not None:
        parts.append(
            "improvement="
            f"{float(row['improvement_vs_greedy_pct']):.2f}%"
        )

    print(" | ".join(parts))


def aggregate(values: list[float], operation: str) -> float:
    if operation == "min":
        return min(values)

    if operation == "mean":
        return mean(values)

    if operation == "max":
        return max(values)

    raise ValueError(
        f"Unknown summary operation '{operation}'."
    )


def make_summary_rows(
    run_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Creates one summary row per:
        experiment + instance + variant
    """
    groups: dict[
        tuple[str, str, str],
        list[dict[str, Any]]
    ] = {}

    for row in run_rows:
        key = (
            str(row["experiment"]),
            str(row["instance"]),
            str(row["variant"]),
        )
        groups.setdefault(key, []).append(row)

    summaries = []

    for (experiment, instance, variant), rows in groups.items():
        first = rows[0]

        summary: dict[str, Any] = {
            "row_type": "summary",
            "experiment": experiment,
            "instance": instance,
            "cities": first.get("cities", ""),
            "variant": variant,
            "kind": first.get("kind", ""),
            "number_of_runs": len(rows),
        }

        # Preserve useful settings in the summary row.
        for key in (
            "greedy_algorithm",
            "initializer",
            "neighbor",
            "acceptance",
            "cooling_schedule",
            "initial_temperature",
            "cooling_rate",
            "minimum_temperature",
            "iterations_per_temperature",
            "max_iterations",
            "known_optimum",
            "greedy_baseline_cost",
        ):
            if key in first:
                summary[key] = first[key]

        for metric, operations in SUMMARY_RULES.items():
            values = []

            for row in rows:
                value = row.get(metric)

                if isinstance(value, (int, float)):
                    values.append(float(value))

            if not values:
                continue

            for operation in operations:
                column = f"{metric}_{operation}"
                summary[column] = aggregate(
                    values,
                    operation,
                )

        summaries.append(summary)

    return summaries


def print_summary(row: dict[str, Any]) -> None:
    parts = [
        "[SUMMARY]",
        str(row["experiment"]),
        str(row["instance"]),
        str(row["variant"]),
        f"runs={row['number_of_runs']}",
    ]

    if "cost_min" in row:
        parts.append(
            f"best={row['cost_min']:.2f}"
        )

    if "cost_mean" in row:
        parts.append(
            f"avg={row['cost_mean']:.2f}"
        )

    if "cost_max" in row:
        parts.append(
            f"worst={row['cost_max']:.2f}"
        )

    if "execution_time_mean" in row:
        parts.append(
            f"avg_time={row['execution_time_mean']:.4f}s"
        )

    print(" | ".join(parts))


def execute_experiments(
    instances: dict[str, TSPInstance],
) -> list[dict[str, Any]]:

    all_run_rows: list[dict[str, Any]] = []

    greedy_baselines = build_greedy_baselines(
        instances
    )

    for experiment in EXPERIMENTS:
        if not experiment.get("enabled", True):
            continue

        experiment_name = experiment["name"]

        selected_instances = get_selected_instances(
            experiment,
            instances,
        )

        base_settings = experiment.get(
            "base",
            {},
        )

        print(
            "\n"
            + "=" * 72
            + f"\nEXPERIMENT: {experiment_name}\n"
            + "=" * 72
        )

        for instance_name, instance in selected_instances.items():
            print(
                f"\nInstance: {instance_name} "
                f"({instance.number_of_cities} cities)"
            )

            for variant in experiment["variants"]:
                settings = {
                    **base_settings,
                    **variant,
                }

                kind = variant["kind"].lower()

                if kind not in ("greedy", "sa"):
                    raise ValueError(
                        f"Variant '{variant['label']}' has invalid kind "
                        f"'{kind}'. Use 'greedy' or 'sa'."
                    )

                # Greedy defaults to one run because it is deterministic.
                default_repeats = (
                    1
                    if kind == "greedy"
                    else experiment.get("repeats", 5)
                )

                repeats = int(
                    variant.get(
                        "repeats",
                        default_repeats,
                    )
                )

                print(
                    f"\n--- {variant['label']} "
                    f"({kind}, {repeats} run(s)) ---"
                )

                for trial in range(
                    1,
                    repeats + 1,
                ):
                    if kind == "greedy":
                        seed = None

                        result = run_greedy(
                            instance,
                            settings.get(
                                "greedy",
                                BASELINE_GREEDY_NAME,
                            ),
                        )

                    else:
                        seed = seed_for_trial(trial)

                        result = run_sa(
                            instance,
                            settings,
                            seed,
                        )

                    row = build_run_row(
                        experiment_name=experiment_name,
                        instance_name=instance_name,
                        instance=instance,
                        variant=variant,
                        settings=settings,
                        trial=trial,
                        seed=seed,
                        result=result,
                        baseline_cost=greedy_baselines.get(
                            instance_name
                        ),
                    )

                    all_run_rows.append(row)
                    print_run(row)

    return all_run_rows


def ordered_fieldnames(
    rows: list[dict[str, Any]],
) -> list[str]:
    """
    Keeps important columns near the front while still supporting any
    future/custom result fields automatically.
    """
    preferred = [
        "row_type",
        "experiment",
        "instance",
        "cities",
        "variant",
        "kind",
        "number_of_runs",
        "trial",
        "seed",

        "greedy_algorithm",
        "initializer",
        "neighbor",
        "acceptance",
        "cooling_schedule",

        "initial_temperature",
        "cooling_rate",
        "minimum_temperature",
        "iterations_per_temperature",
        "max_iterations",

        "initial_cost",
        "cost",

        "known_optimum",
        "gap_to_optimum_pct",
        "greedy_baseline_cost",
        "improvement_vs_greedy_pct",

        "execution_time",
        "total_iterations",
        "accepted_moves",
        "worse_moves_accepted",

        "tour",
    ]

    seen = set()
    fields = []

    # Preferred order first.
    for field in preferred:
        if any(field in row for row in rows):
            fields.append(field)
            seen.add(field)

    # Then all automatically discovered/custom fields.
    for row in rows:
        for field in row.keys():
            if field not in seen:
                fields.append(field)
                seen.add(field)

    return fields


def write_central_csv(
    path: Path,
    new_rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = list(new_rows)

    if CSV_MODE == "append" and path.exists():
        with path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            old_rows = list(
                csv.DictReader(file)
            )

        rows = old_rows + rows

    elif CSV_MODE != "overwrite":
        raise ValueError(
            "CSV_MODE must be 'overwrite' or 'append'."
        )

    if not rows:
        print("No result rows to write.")
        return

    fieldnames = ordered_fieldnames(rows)

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def main() -> None:
    instances = load_instances()

    run_rows = execute_experiments(
        instances
    )

    summary_rows = make_summary_rows(
        run_rows
    )

    print(
        "\n"
        + "=" * 72
        + "\nSUMMARIES\n"
        + "=" * 72
    )

    for row in summary_rows:
        print_summary(row)

    # Run rows and summary rows go into ONE central CSV.
    all_rows = run_rows + summary_rows

    write_central_csv(
        OUTPUT_CSV,
        all_rows,
    )

    print(
        "\n"
        + "=" * 72
        + "\nDONE\n"
        + "=" * 72
    )

    print(
        f"Run rows    : {len(run_rows)}"
    )
    print(
        f"Summary rows: {len(summary_rows)}"
    )
    print(
        f"Central CSV : {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
