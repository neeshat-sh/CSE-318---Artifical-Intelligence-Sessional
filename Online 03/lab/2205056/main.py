from collections.abc import Callable, Sequence
from csv import DictWriter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


from game_runner import GameResult, PlayerConfig, play_game
from game_state import GameState
from heuristics import (
    HeuristicWeights,
    heuristic_1,
    heuristic_2,
    heuristic_3,
    heuristic_4,
    heuristic_5,
    heuristic_6,
)
from move_ordering import (
    capture_first_ordering,
    extra_turn_first_ordering,
    heuristic_based_ordering,
    natural_ordering,
    random_ordering,
)
from search import (
    SearchReport,
    SearchSettings,
    choose_best_move_with_report,
    iterative_deepening_search_with_report,
)
from terminal_ui import print_game_history


SearchWithReport = Callable[[GameState, SearchSettings], SearchReport]


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    search: SearchWithReport
    settings: SearchSettings


@dataclass(frozen=True)
class MatchupConfig:
    name: str
    player_0: StrategyConfig
    player_1: StrategyConfig
    number_of_games: int
    starting_players: tuple[int, ...] = (0, 1)
    initial_state: GameState | None = None


@dataclass(frozen=True)
class CompletedGame:
    matchup_name: str
    game_number: int
    player_0_name: str
    player_1_name: str
    result: GameResult
    player_0_reports: tuple[SearchReport, ...]
    player_1_reports: tuple[SearchReport, ...]


class ReportingStrategy:
    """Adapts a report-producing search function for play_game()."""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.reports: list[SearchReport] = []

    def __call__(self, state: GameState, settings: SearchSettings) -> int:
        report = self.config.search(state, settings)
        self.reports.append(report)
        return report.selected_pit_index


def run_matchup(
    matchup: MatchupConfig,
    *,
    record_history: bool = False,
) -> list[CompletedGame]:
    if matchup.number_of_games < 1:
        raise ValueError("number_of_games must be at least 1")
    if not matchup.starting_players:
        raise ValueError("starting_players cannot be empty")
    if any(player not in (0, 1) for player in matchup.starting_players):
        raise ValueError("starting_players may contain only 0 and 1")

    completed_games: list[CompletedGame] = []

    for game_index in range(matchup.number_of_games):
        player_0_search = ReportingStrategy(matchup.player_0)
        player_1_search = ReportingStrategy(matchup.player_1)
        starting_player = matchup.starting_players[
            game_index % len(matchup.starting_players)
        ]

        result = play_game(
            PlayerConfig(player_0_search, matchup.player_0.settings),
            PlayerConfig(player_1_search, matchup.player_1.settings),
            starting_player,
            record_history,
        )

        completed_games.append(
            CompletedGame(
                matchup_name=matchup.name,
                game_number=game_index + 1,
                player_0_name=matchup.player_0.name,
                player_1_name=matchup.player_1.name,
                result=result,
                player_0_reports=tuple(player_0_search.reports),
                player_1_reports=tuple(player_1_search.reports),
            )
        )

    return completed_games


def _average(reports: Sequence[SearchReport], attribute: str) -> float:
    if not reports:
        return 0.0
    return mean(float(getattr(report, attribute)) for report in reports)


def print_game_summary(game: CompletedGame) -> None:
    result = game.result
    winner = "draw" if result.winner is None else f"player {result.winner}"

    print(
        f"{game.matchup_name} | game {game.game_number} | "
        f"start=P{result.starting_player} | winner={winner} | "
        f"stores={result.final_stores} | moves={result.move_count}"
    )

    for player, reports in enumerate(
        (game.player_0_reports, game.player_1_reports)
    ):
        name = game.player_0_name if player == 0 else game.player_1_name
        print(
            f"  P{player} {name}: searches={len(reports)}, "
            f"nodes/search={_average(reports, 'nodes_visited'):.1f}, "
            f"cutoffs/search={_average(reports, 'alpha_beta_cutoffs'):.1f}, "
            f"depth={_average(reports, 'deepest_completed_depth'):.2f}, "
            f"time/search={1000 * _average(reports, 'elapsed_seconds'):.2f} ms"
        )


def print_matchup_summary(games: Sequence[CompletedGame]) -> None:
    if not games:
        print("No games were played.")
        return

    wins = [0, 0]
    draws = 0
    for game in games:
        if game.result.winner is None:
            draws += 1
        else:
            wins[game.result.winner] += 1

    print(
        f"Summary: games={len(games)}, P0 wins={wins[0]}, "
        f"P1 wins={wins[1]}, draws={draws}"
    )


def export_games_csv(
    games: Sequence[CompletedGame],
    output_path: str | Path,
) -> None:
    fieldnames = [
        "matchup",
        "game_number",
        "player_0_strategy",
        "player_1_strategy",
        "starting_player",
        "winner",
        "player_0_store",
        "player_1_store",
        "move_count",
        "player_0_mean_nodes",
        "player_1_mean_nodes",
        "player_0_mean_cutoffs",
        "player_1_mean_cutoffs",
        "player_0_mean_depth",
        "player_1_mean_depth",
        "player_0_mean_time_ms",
        "player_1_mean_time_ms",
    ]

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for game in games:
            result = game.result
            writer.writerow(
                {
                    "matchup": game.matchup_name,
                    "game_number": game.game_number,
                    "player_0_strategy": game.player_0_name,
                    "player_1_strategy": game.player_1_name,
                    "starting_player": result.starting_player,
                    "winner": "draw" if result.winner is None else result.winner,
                    "player_0_store": result.final_stores[0],
                    "player_1_store": result.final_stores[1],
                    "move_count": result.move_count,
                    "player_0_mean_nodes": round(
                        _average(game.player_0_reports, "nodes_visited"), 3
                    ),
                    "player_1_mean_nodes": round(
                        _average(game.player_1_reports, "nodes_visited"), 3
                    ),
                    "player_0_mean_cutoffs": round(
                        _average(game.player_0_reports, "alpha_beta_cutoffs"), 3
                    ),
                    "player_1_mean_cutoffs": round(
                        _average(game.player_1_reports, "alpha_beta_cutoffs"), 3
                    ),
                    "player_0_mean_depth": round(
                        _average(game.player_0_reports, "deepest_completed_depth"), 3
                    ),
                    "player_1_mean_depth": round(
                        _average(game.player_1_reports, "deepest_completed_depth"), 3
                    ),
                    "player_0_mean_time_ms": round(
                        1000 * _average(game.player_0_reports, "elapsed_seconds"), 3
                    ),
                    "player_1_mean_time_ms": round(
                        1000 * _average(game.player_1_reports, "elapsed_seconds"), 3
                    ),
                }
            )


def main() -> None:
    # ---------- Change these configurations ----------
    default_weights = HeuristicWeights(
        store_difference_weight=1.0,
        side_stones_weight=0.5,
        preceding_extra_turn_weight=2.0,
        preceding_captured_stones_weight=1.5,
        extra_turn_opportunity_weight=1.0,
        mobility_weight=0.5,
        progress_weight=2.0,
        near_store_stones_weight=0.5,
    )

    strategy_a = StrategyConfig(
        name="H5 fixed-depth",
        search=choose_best_move_with_report,
        settings=SearchSettings(
            max_depth=4,
            heuristic=heuristic_5,
            weights=default_weights,
            move_ordering=natural_ordering,
        ),
    )

    strategy_b = StrategyConfig(
        name="H6 IDS",
        search=iterative_deepening_search_with_report,
        settings=SearchSettings(
            max_depth=20,
            heuristic=heuristic_6,
            weights=default_weights,
            move_ordering=heuristic_based_ordering,
            node_budget=2_000,
            # time_limit_seconds=0.05,
        ),
    )

    matchups = (
        MatchupConfig(
            name="H5 fixed-depth vs H6 IDS",
            player_0=strategy_a,
            player_1=strategy_b,
            number_of_games=2,
            starting_players=(0, 1),
        ),
        # Add more MatchupConfig(...) entries here when needed.
    )

    record_history = False
    print_each_game = True
    print_history = False
    csv_output: Path | None = Path("game_results.csv")
    # ---------------------------------------------------------------

    all_games: list[CompletedGame] = []

    for matchup in matchups:
        games = run_matchup(matchup, record_history=record_history or print_history)
        all_games.extend(games)

        if print_each_game:
            for game in games:
                print_game_summary(game)
                if print_history:
                    print_game_history(game.result)

        print_matchup_summary(games)
        print()

    if csv_output is not None:
        export_games_csv(all_games, csv_output)
        print(f"CSV written to: {csv_output.resolve()}")


if __name__ == "__main__":
    main()
