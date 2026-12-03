"""Rerun only the corrected preferred-root IDS experiments.

Place this file beside game_state.py, heuristics.py, move_ordering.py, and the
updated search.py. The search module must define preferred_root_enabled in
SearchSettings and honor it inside iterative_deepening_search_with_report().
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from game_state import GameState
from heuristics import HeuristicWeights, heuristic_4
from move_ordering import heuristic_based_ordering
from search import (
    SearchReport,
    SearchSettings,
    iterative_deepening_search_with_report,
)


EXPERIMENT_NAME = "preferred_root"
DEFAULT_SEED = 17
DEFAULT_MAX_DEPTH = 20
NODE_BUDGETS = (2_000, 10_000)

BALANCED_WEIGHTS = HeuristicWeights(
    store_difference_weight=2.0,
    side_stones_weight=1.0,
    preceding_extra_turn_weight=1.5,
    preceding_captured_stones_weight=1.0,
    extra_turn_opportunity_weight=1.0,
    mobility_weight=0.25,
    progress_weight=10.0,
    near_store_stones_weight=0.5,
)


@dataclass(frozen=True)
class Strategy:
    name: str
    settings: SearchSettings


def make_strategy(node_budget: int, preferred_root_enabled: bool) -> Strategy:
    prefix = "ids_preferred" if preferred_root_enabled else "ids_no_preferred"
    return Strategy(
        name=f"{prefix}_{node_budget}",
        settings=SearchSettings(
            max_depth=DEFAULT_MAX_DEPTH,
            heuristic=heuristic_4,
            weights=BALANCED_WEIGHTS,
            move_ordering=heuristic_based_ordering,
            node_budget=node_budget,
            preferred_root_enabled=preferred_root_enabled,
        ),
    )


def play_recorded_game(
    player_0: Strategy,
    player_1: Strategy,
    starting_player: int,
    game_id: int,
    seed: int,
    matchup: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    state = GameState(starting_player)
    strategies = (player_0, player_1)
    search_rows: list[dict[str, Any]] = []
    move_number = 0
    game_start = perf_counter()

    while not state.is_game_over():
        moving_player = state.current_player
        strategy = strategies[moving_player]
        report: SearchReport = iterative_deepening_search_with_report(
            state,
            strategy.settings,
        )

        if not state.is_valid_pit(report.selected_pit_index):
            raise RuntimeError(
                f"Strategy {strategy.name} selected invalid pit "
                f"{report.selected_pit_index}."
            )

        state.apply_move(report.selected_pit_index)
        move_number += 1
        cutoff_rate = (
            report.alpha_beta_cutoffs / report.nodes_visited
            if report.nodes_visited > 0
            else 0.0
        )

        search_rows.append(
            {
                "experiment": EXPERIMENT_NAME,
                "matchup": matchup,
                "game_id": game_id,
                "move_number": move_number,
                "player": moving_player,
                "strategy": strategy.name,
                "selected_pit_index": report.selected_pit_index,
                "value": "" if report.value is None else report.value,
                "nodes_visited": report.nodes_visited,
                "alpha_beta_cutoffs": report.alpha_beta_cutoffs,
                "cutoff_rate": cutoff_rate,
                "deepest_completed_depth": report.deepest_completed_depth,
                "elapsed_seconds": report.elapsed_seconds,
                "timed_out": report.timed_out,
                "node_budget_exhausted": report.node_budget_exhausted,
            }
        )

    elapsed_seconds = perf_counter() - game_start
    winner_player = state.get_winner()
    winner_strategy = "" if winner_player is None else strategies[winner_player].name
    starter_strategy = strategies[starting_player].name

    game_row = {
        "experiment": EXPERIMENT_NAME,
        "matchup": matchup,
        "game_id": game_id,
        "seed": seed,
        "player_0_strategy": player_0.name,
        "player_1_strategy": player_1.name,
        "starting_player": starting_player,
        "winner_player": "" if winner_player is None else winner_player,
        "winner_strategy": winner_strategy,
        "starter_strategy": starter_strategy,
        "starter_won": winner_player == starting_player,
        "player_0_store": state.stores[0],
        "player_1_store": state.stores[1],
        "score_difference_p0": state.stores[0] - state.stores[1],
        "move_count": move_number,
        "elapsed_seconds": elapsed_seconds,
    }
    return game_row, search_rows


def run_experiments(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    game_rows: list[dict[str, Any]] = []
    search_rows: list[dict[str, Any]] = []
    game_id = 337

    for node_budget in NODE_BUDGETS:
        no_preference = make_strategy(node_budget, preferred_root_enabled=False)
        preferred = make_strategy(node_budget, preferred_root_enabled=True)
        matchup = f"{no_preference.name}__vs__{preferred.name}"

        # Four games: both strategy-to-player assignments and both starters.
        assignments = (
            (no_preference, preferred),
            (preferred, no_preference),
        )
        for player_0, player_1 in assignments:
            for starting_player in (0, 1):
                print(
                    f"Running game {game_id}: {player_0.name} vs "
                    f"{player_1.name}, starting player {starting_player}"
                )
                game_row, game_search_rows = play_recorded_game(
                    player_0,
                    player_1,
                    starting_player,
                    game_id,
                    seed,
                    matchup,
                )
                game_rows.append(game_row)
                search_rows.extend(game_search_rows)
                game_id += 1

    return game_rows, search_rows


def strategy_margin(game: dict[str, Any], strategy_name: str) -> int:
    margin_p0 = int(game["score_difference_p0"])
    if game["player_0_strategy"] == strategy_name:
        return margin_p0
    return -margin_p0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_summary_rows(
    games: list[dict[str, Any]],
    searches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for node_budget in NODE_BUDGETS:
        strategy_a = f"ids_no_preferred_{node_budget}"
        strategy_b = f"ids_preferred_{node_budget}"
        matchup_games = [
            game
            for game in games
            if {game["player_0_strategy"], game["player_1_strategy"]}
            == {strategy_a, strategy_b}
        ]

        a_wins = sum(game["winner_strategy"] == strategy_a for game in matchup_games)
        b_wins = sum(game["winner_strategy"] == strategy_b for game in matchup_games)
        draws = sum(game["winner_strategy"] == "" for game in matchup_games)
        count = len(matchup_games)

        def search_values(strategy: str, field: str) -> list[float]:
            return [
                float(row[field])
                for row in searches
                if row["strategy"] == strategy
            ]

        def interruption_rate(strategy: str) -> float:
            relevant = [row for row in searches if row["strategy"] == strategy]
            if not relevant:
                return 0.0
            interrupted = sum(
                bool(row["timed_out"] or row["node_budget_exhausted"])
                for row in relevant
            )
            return interrupted / len(relevant)

        rows.append(
            {
                "experiment": EXPERIMENT_NAME,
                "strategy_a": strategy_a,
                "strategy_b": strategy_b,
                "games": count,
                "strategy_a_wins": a_wins,
                "strategy_b_wins": b_wins,
                "draws": draws,
                "strategy_a_win_rate": a_wins / count,
                "strategy_b_win_rate": b_wins / count,
                "draw_rate": draws / count,
                "average_margin_for_a": mean(
                    [strategy_margin(game, strategy_a) for game in matchup_games]
                ),
                "average_moves": mean(
                    [float(game["move_count"]) for game in matchup_games]
                ),
                "average_game_seconds": mean(
                    [float(game["elapsed_seconds"]) for game in matchup_games]
                ),
                "strategy_a_nodes_per_move": mean(
                    search_values(strategy_a, "nodes_visited")
                ),
                "strategy_b_nodes_per_move": mean(
                    search_values(strategy_b, "nodes_visited")
                ),
                "strategy_a_cutoffs_per_move": mean(
                    search_values(strategy_a, "alpha_beta_cutoffs")
                ),
                "strategy_b_cutoffs_per_move": mean(
                    search_values(strategy_b, "alpha_beta_cutoffs")
                ),
                "strategy_a_completed_depth": mean(
                    search_values(strategy_a, "deepest_completed_depth")
                ),
                "strategy_b_completed_depth": mean(
                    search_values(strategy_b, "deepest_completed_depth")
                ),
                "strategy_a_interruption_rate": interruption_rate(strategy_a),
                "strategy_b_interruption_rate": interruption_rate(strategy_b),
            }
        )

    return rows


def build_ranking_rows(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strategy_names = sorted(
        {
            strategy
            for game in games
            for strategy in (game["player_0_strategy"], game["player_1_strategy"])
        }
    )
    rows: list[dict[str, Any]] = []

    for strategy in strategy_names:
        strategy_games = [
            game
            for game in games
            if strategy in (game["player_0_strategy"], game["player_1_strategy"])
        ]
        wins = sum(game["winner_strategy"] == strategy for game in strategy_games)
        draws = sum(game["winner_strategy"] == "" for game in strategy_games)
        losses = len(strategy_games) - wins - draws
        points_rate = (wins + 0.5 * draws) / len(strategy_games)
        rows.append(
            {
                "experiment": EXPERIMENT_NAME,
                "strategy": strategy,
                "games": len(strategy_games),
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "points_rate": points_rate,
                "average_score_margin": mean(
                    [strategy_margin(game, strategy) for game in strategy_games]
                ),
            }
        )

    rows.sort(
        key=lambda row: (row["points_rate"], row["average_score_margin"]),
        reverse=True,
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["approximate_best_tested"] = rank == 1

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_results(
    output_directory: Path,
    games: list[dict[str, Any]],
    searches: list[dict[str, Any]],
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    summaries = build_summary_rows(games, searches)
    rankings = build_ranking_rows(games)

    write_csv(output_directory / "preferred_root_games.csv", games, list(games[0]))
    write_csv(
        output_directory / "preferred_root_searches.csv",
        searches,
        list(searches[0]),
    )
    write_csv(
        output_directory / "preferred_root_summary.csv",
        summaries,
        list(summaries[0]),
    )
    ranking_fields = [
        "experiment",
        "rank",
        "strategy",
        "games",
        "wins",
        "draws",
        "losses",
        "points_rate",
        "average_score_margin",
        "approximate_best_tested",
    ]
    write_csv(
        output_directory / "preferred_root_ranking.csv",
        rankings,
        ranking_fields,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run only the corrected preferred-root IDS comparisons."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("preferred_root_rerun"),
        help="Directory for the four generated CSV files.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    games, searches = run_experiments(arguments.seed)
    write_results(arguments.output_dir, games, searches)
    print(f"Finished {len(games)} games and {len(searches)} recorded searches.")
    print(f"CSV files written to: {arguments.output_dir.resolve()}")


if __name__ == "__main__":
    main()
