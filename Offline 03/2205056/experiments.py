from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, fields, replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

from game_state import GameState
from heuristics import (
    HeuristicFunction,
    HeuristicWeights,
    heuristic_1,
    heuristic_2,
    heuristic_3,
    heuristic_4,
    heuristic_5,
    heuristic_6,
)
from move_ordering import (
    MoveOrderingFunction,
    capture_first_ordering,
    extra_turn_first_ordering,
    heuristic_based_ordering,
    natural_ordering,
    random_ordering,
)
from search import (
    SearchNodeBudgetExceeded,
    SearchReport,
    SearchRuntime,
    SearchSettings,
    SearchTimeout,
    _choose_best_move_at_depth,
    choose_best_move_with_report,
    iterative_deepening_search_with_report,
)


ReportAlgorithm = Callable[[GameState, SearchSettings], SearchReport]


@dataclass(frozen=True)
class Strategy:
    name: str
    algorithm_name: str
    algorithm: ReportAlgorithm
    settings: SearchSettings
    heuristic_name: str
    ordering_name: str
    weights_name: str
    preferred_root_enabled: bool = True
    repeat_trials: bool = False


@dataclass(frozen=True)
class StrategyRow:
    strategy: str
    algorithm: str
    heuristic: str
    ordering: str
    weights: str
    max_depth: int
    time_limit_seconds: float | None
    node_budget: int | None
    preferred_root_enabled: bool
    store_difference_weight: float
    side_stones_weight: float
    preceding_extra_turn_weight: float
    preceding_captured_stones_weight: float
    extra_turn_opportunity_weight: float
    mobility_weight: float
    progress_weight: float
    near_store_stones_weight: float


@dataclass(frozen=True)
class GameRow:
    experiment: str
    matchup: str
    game_id: int
    seed: int
    player_0_strategy: str
    player_1_strategy: str
    starting_player: int
    winner_player: int | None
    winner_strategy: str | None
    starter_strategy: str
    starter_won: bool
    player_0_store: int
    player_1_store: int
    score_difference_p0: int
    move_count: int
    elapsed_seconds: float


@dataclass(frozen=True)
class SearchRow:
    experiment: str
    matchup: str
    game_id: int
    move_number: int
    player: int
    strategy: str
    selected_pit_index: int
    value: float | None
    nodes_visited: int
    alpha_beta_cutoffs: int
    cutoff_rate: float
    deepest_completed_depth: int
    elapsed_seconds: float
    timed_out: bool
    node_budget_exhausted: bool


@dataclass(frozen=True)
class SummaryRow:
    experiment: str
    strategy_a: str
    strategy_b: str
    games: int
    strategy_a_wins: int
    strategy_b_wins: int
    draws: int
    strategy_a_win_rate: float
    strategy_b_win_rate: float
    draw_rate: float
    average_margin_for_a: float
    average_moves: float
    average_game_seconds: float
    strategy_a_nodes_per_move: float
    strategy_b_nodes_per_move: float
    strategy_a_cutoffs_per_move: float
    strategy_b_cutoffs_per_move: float
    strategy_a_completed_depth: float
    strategy_b_completed_depth: float
    strategy_a_interruption_rate: float
    strategy_b_interruption_rate: float


@dataclass(frozen=True)
class RankingRow:
    experiment: str
    rank: int
    strategy: str
    games: int
    wins: int
    draws: int
    losses: int
    points_rate: float
    average_score_margin: float
    approximate_best_tested: bool


@dataclass(frozen=True)
class AdvantageRow:
    experiment: str
    games: int
    starter_wins: int
    nonstarter_wins: int
    draws: int
    starter_win_rate: float
    player_0_wins: int
    player_1_wins: int
    player_0_win_rate: float


@dataclass(frozen=True)
class Output:
    strategies: tuple[StrategyRow, ...]
    games: tuple[GameRow, ...]
    searches: tuple[SearchRow, ...]
    summaries: tuple[SummaryRow, ...]
    rankings: tuple[RankingRow, ...]
    advantages: tuple[AdvantageRow, ...]


REFERENCE_WEIGHTS = HeuristicWeights(
    store_difference_weight=1.0,
    side_stones_weight=-0.333,
    preceding_extra_turn_weight=2.163,
    preceding_captured_stones_weight=1.674,
    extra_turn_opportunity_weight=1.0,
    mobility_weight=0.25,
    progress_weight=10.0,
    near_store_stones_weight=0.5,
)
BALANCED_WEIGHTS = replace(
    REFERENCE_WEIGHTS,
    store_difference_weight=2.0,
    side_stones_weight=1.0,
    preceding_extra_turn_weight=1.5,
    preceding_captured_stones_weight=1.0,
)
STORE_HEAVY_WEIGHTS = replace(
    BALANCED_WEIGHTS,
    store_difference_weight=5.0,
    side_stones_weight=0.25,
    progress_weight=6.0,
)
TACTICAL_WEIGHTS = replace(
    BALANCED_WEIGHTS,
    preceding_extra_turn_weight=3.0,
    preceding_captured_stones_weight=3.0,
    extra_turn_opportunity_weight=2.0,
)
POSITIONAL_WEIGHTS = replace(
    BALANCED_WEIGHTS,
    side_stones_weight=1.5,
    preceding_extra_turn_weight=0.5,
    preceding_captured_stones_weight=0.5,
    progress_weight=15.0,
    near_store_stones_weight=1.0,
)

HEURISTICS: tuple[tuple[str, HeuristicFunction], ...] = (
    ("H1", heuristic_1), ("H2", heuristic_2), ("H3", heuristic_3),
    ("H4", heuristic_4), ("H5", heuristic_5), ("H6", heuristic_6),
)


def ids_without_preferred_root_with_report(
    state: GameState,
    settings: SearchSettings,
) -> SearchReport:
    """IDS control condition that does not reuse the previous root move."""
    if settings.max_depth < 1:
        raise ValueError("Search depth must be at least 1.")
    if state.is_game_over():
        raise RuntimeError("Cannot choose a move after the game is over.")
    if settings.time_limit_seconds is not None and settings.time_limit_seconds <= 0:
        raise ValueError("Time limit must be positive.")
    if settings.node_budget is not None and settings.node_budget < 1:
        raise ValueError("Node budget must be at least 1.")

    best_move = state.valid_pit_indices()[0]
    best_value: float | None = None
    start = perf_counter()
    deadline = None if settings.time_limit_seconds is None else start + settings.time_limit_seconds
    runtime = SearchRuntime(deadline=deadline, node_budget=settings.node_budget)
    timed_out = False
    budget_exhausted = False

    for depth in range(1, settings.max_depth + 1):
        try:
            move, value = _choose_best_move_at_depth(
                state,
                replace(settings, max_depth=depth),
                runtime,
                preferred_root_move=None,
            )
        except SearchTimeout:
            timed_out = True
            break
        except SearchNodeBudgetExceeded:
            budget_exhausted = True
            break
        best_move, best_value = move, value
        runtime.deepest_completed_depth = depth

    return SearchReport(
        selected_pit_index=best_move,
        value=best_value,
        nodes_visited=runtime.nodes_visited,
        alpha_beta_cutoffs=runtime.alpha_beta_cutoffs,
        deepest_completed_depth=runtime.deepest_completed_depth,
        elapsed_seconds=perf_counter() - start,
        timed_out=timed_out,
        node_budget_exhausted=budget_exhausted,
    )


def strategy(
    name: str,
    *,
    heuristic: HeuristicFunction = heuristic_4,
    heuristic_name: str = "H4",
    weights: HeuristicWeights = BALANCED_WEIGHTS,
    weights_name: str = "balanced",
    depth: int = 4,
    ordering: MoveOrderingFunction = natural_ordering,
    ordering_name: str = "natural",
    algorithm: ReportAlgorithm = choose_best_move_with_report,
    algorithm_name: str = "fixed",
    time_limit: float | None = None,
    node_budget: int | None = None,
    preferred_root_enabled: bool = True,
) -> Strategy:
    return Strategy(
        name=name,
        algorithm_name=algorithm_name,
        algorithm=algorithm,
        settings=SearchSettings(
            max_depth=depth,
            heuristic=heuristic,
            weights=weights,
            move_ordering=ordering,
            time_limit_seconds=time_limit,
            node_budget=node_budget,
        ),
        heuristic_name=heuristic_name,
        ordering_name=ordering_name,
        weights_name=weights_name,
        preferred_root_enabled=preferred_root_enabled,
        repeat_trials=ordering is random_ordering or time_limit is not None,
    )


def play_game(
    experiment: str,
    matchup: str,
    game_id: int,
    seed: int,
    player_0: Strategy,
    player_1: Strategy,
    starting_player: int,
) -> tuple[GameRow, list[SearchRow]]:
    random.seed(seed)
    state = GameState(starting_player)
    players = (player_0, player_1)
    searches: list[SearchRow] = []
    move_count = 0
    started = perf_counter()

    while not state.is_game_over():
        moving_player = state.current_player
        selected = players[moving_player]
        report = selected.algorithm(state, selected.settings)
        if not state.is_valid_pit(report.selected_pit_index):
            raise RuntimeError(f"{selected.name} returned invalid pit {report.selected_pit_index}.")
        move_count += 1
        searches.append(SearchRow(
            experiment=experiment, matchup=matchup, game_id=game_id,
            move_number=move_count, player=moving_player, strategy=selected.name,
            selected_pit_index=report.selected_pit_index, value=report.value,
            nodes_visited=report.nodes_visited,
            alpha_beta_cutoffs=report.alpha_beta_cutoffs,
            cutoff_rate=(report.alpha_beta_cutoffs / report.nodes_visited
                         if report.nodes_visited else 0.0),
            deepest_completed_depth=report.deepest_completed_depth,
            elapsed_seconds=report.elapsed_seconds, timed_out=report.timed_out,
            node_budget_exhausted=report.node_budget_exhausted,
        ))
        state.apply_move(report.selected_pit_index)

    winner = state.get_winner()
    winner_strategy = None if winner is None else players[winner].name
    return GameRow(
        experiment=experiment, matchup=matchup, game_id=game_id, seed=seed,
        player_0_strategy=player_0.name, player_1_strategy=player_1.name,
        starting_player=starting_player, winner_player=winner,
        winner_strategy=winner_strategy,
        starter_strategy=players[starting_player].name,
        starter_won=winner == starting_player,
        player_0_store=state.stores[0], player_1_store=state.stores[1],
        score_difference_p0=state.stores[0] - state.stores[1],
        move_count=move_count, elapsed_seconds=perf_counter() - started,
    ), searches


def schedule_pair(
    experiment: str,
    a: Strategy,
    b: Strategy,
    seeds: tuple[int, ...],
    first_game_id: int,
) -> tuple[list[GameRow], list[SearchRow], int]:
    games: list[GameRow] = []
    searches: list[SearchRow] = []
    matchup = f"{a.name}__vs__{b.name}"
    used_seeds = seeds if (a.repeat_trials or b.repeat_trials) else seeds[:1]
    game_id = first_game_id
    for seed in used_seeds:
        for p0, p1 in ((a, b), (b, a)):
            for starter in (0, 1):
                game, move_rows = play_game(
                    experiment, matchup, game_id, seed, p0, p1, starter
                )
                games.append(game)
                searches.extend(move_rows)
                game_id += 1
    return games, searches, game_id


def weight_candidates(profile: str) -> list[tuple[str, HeuristicWeights]]:
    base = [
        ("reference", REFERENCE_WEIGHTS), ("balanced", BALANCED_WEIGHTS),
        ("store_heavy", STORE_HEAVY_WEIGHTS), ("tactical", TACTICAL_WEIGHTS),
        ("positional", POSITIONAL_WEIGHTS),
    ]
    if profile == "full":
        for side in (-1.0, 0.0, 0.5, 1.0):
            for extra in (0.0, 1.0, 3.0):
                for captured in (0.0, 1.0, 3.0):
                    name = f"grid_s{side:g}_e{extra:g}_c{captured:g}"
                    base.append((name, replace(
                        BALANCED_WEIGHTS, side_stones_weight=side,
                        preceding_extra_turn_weight=extra,
                        preceding_captured_stones_weight=captured,
                    )))
    return base


def experiment_pairs(profile: str) -> list[tuple[str, Strategy, Strategy]]:
    pairs: list[tuple[str, Strategy, Strategy]] = []
    heuristics = [strategy(f"heuristic_{name}", heuristic=h, heuristic_name=name)
                  for name, h in HEURISTICS]
    chosen = list(combinations(heuristics, 2)) if profile == "full" else [
        (heuristics[0], heuristics[i]) for i in range(1, len(heuristics))
    ]
    pairs.extend(("heuristic_comparison", a, b) for a, b in chosen)

    weights = [strategy(f"weights_{name}", weights=w, weights_name=name)
               for name, w in weight_candidates(profile)]
    baseline = weights[1]
    pairs.extend(("weight_tuning", baseline, candidate)
                 for candidate in weights if candidate is not baseline)

    orderings = [
        ("natural", natural_ordering), ("random", random_ordering),
        ("extra_turn_first", extra_turn_first_ordering),
        ("capture_first", capture_first_ordering),
        ("heuristic_based", heuristic_based_ordering),
    ]
    ordering_strategies = [strategy(
        f"ordering_{name}", ordering=fn, ordering_name=name
    ) for name, fn in orderings]
    pairs.extend(("move_ordering", ordering_strategies[0], candidate)
                 for candidate in ordering_strategies[1:])
    for weight_name, weight in weight_candidates(profile)[:5]:
        pairs.append(("heuristic_ordering_weights", ordering_strategies[0], strategy(
            f"heuristic_order_{weight_name}", ordering=heuristic_based_ordering,
            ordering_name="heuristic_based", weights=weight, weights_name=weight_name,
        )))

    depths = (1, 2, 3, 4, 5, 6) if profile == "full" else (2, 4, 6)
    depth_strategies = [strategy(f"depth_{depth}", depth=depth) for depth in depths]
    pairs.extend(("fixed_depth", a, b)
                 for a, b in zip(depth_strategies, depth_strategies[1:]))

    budgets = (100, 500, 2_000, 10_000, 50_000) if profile == "full" else (200, 2_000, 10_000)
    budget_strategies = [strategy(
        f"ids_nodes_{budget}", depth=20, ordering=heuristic_based_ordering,
        ordering_name="heuristic_based", algorithm=iterative_deepening_search_with_report,
        algorithm_name="ids", node_budget=budget,
    ) for budget in budgets]
    pairs.extend(("ids_node_budget", a, b)
                 for a, b in zip(budget_strategies, budget_strategies[1:]))

    limits = (0.002, 0.01, 0.05, 0.2) if profile == "full" else (0.005, 0.05)
    time_strategies = [strategy(
        f"ids_time_{limit:g}s", depth=20, ordering=heuristic_based_ordering,
        ordering_name="heuristic_based", algorithm=iterative_deepening_search_with_report,
        algorithm_name="ids", time_limit=limit,
    ) for limit in limits]
    pairs.extend(("ids_time_limit", a, b)
                 for a, b in zip(time_strategies, time_strategies[1:]))

    for budget in ((2_000, 10_000) if profile == "full" else (2_000,)):
        common = dict(
            depth=20, ordering=heuristic_based_ordering,
            ordering_name="heuristic_based", algorithm_name="ids",
            node_budget=budget,
        )
        pairs.append(("preferred_root", strategy(
            f"ids_no_preferred_{budget}", algorithm=ids_without_preferred_root_with_report,
            preferred_root_enabled=False, **common,
        ), strategy(
            f"ids_preferred_{budget}", algorithm=iterative_deepening_search_with_report,
            preferred_root_enabled=True, **common,
        )))

    representatives = [
        strategy("rep_simple", heuristic=heuristic_1, heuristic_name="H1", depth=3),
        strategy("rep_tactical", weights=TACTICAL_WEIGHTS, weights_name="tactical",
                 ordering=extra_turn_first_ordering, ordering_name="extra_turn_first", depth=4),
        strategy("rep_positional", heuristic=heuristic_6, heuristic_name="H6",
                 weights=POSITIONAL_WEIGHTS, weights_name="positional",
                 ordering=heuristic_based_ordering, ordering_name="heuristic_based", depth=5),
        strategy("rep_ids", heuristic=heuristic_5, heuristic_name="H5",
                 ordering=heuristic_based_ordering, ordering_name="heuristic_based", depth=20,
                 algorithm=iterative_deepening_search_with_report,
                 algorithm_name="ids", node_budget=10_000),
    ]
    representative_pairs = (list(combinations(representatives, 2)) if profile == "full"
                            else list(zip(representatives, representatives[1:])))
    pairs.extend(("representative_combinations", a, b)
                 for a, b in representative_pairs)
    return pairs


def mean(values: Iterable[float | int]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summarize(games: list[GameRow], searches: list[SearchRow]) -> list[SummaryRow]:
    grouped: dict[tuple[str, str], list[GameRow]] = defaultdict(list)
    for game in games:
        grouped[(game.experiment, game.matchup)].append(game)
    search_by_matchup: dict[tuple[str, str], list[SearchRow]] = defaultdict(list)
    for row in searches:
        search_by_matchup[(row.experiment, row.matchup)].append(row)

    rows: list[SummaryRow] = []
    for key, group in grouped.items():
        experiment, matchup = key
        a, b = matchup.split("__vs__", 1)
        a_wins = sum(g.winner_strategy == a for g in group)
        b_wins = sum(g.winner_strategy == b for g in group)
        draws = sum(g.winner_strategy is None for g in group)
        margins = []
        for game in group:
            a_is_p0 = game.player_0_strategy == a
            margins.append(game.score_difference_p0 if a_is_p0 else -game.score_difference_p0)
        by_strategy: dict[str, list[SearchRow]] = defaultdict(list)
        for row in search_by_matchup[key]:
            by_strategy[row.strategy].append(row)
        sa, sb = by_strategy[a], by_strategy[b]
        interrupted = lambda r: r.timed_out or r.node_budget_exhausted
        total = len(group)
        rows.append(SummaryRow(
            experiment=experiment, strategy_a=a, strategy_b=b, games=total,
            strategy_a_wins=a_wins, strategy_b_wins=b_wins, draws=draws,
            strategy_a_win_rate=a_wins / total, strategy_b_win_rate=b_wins / total,
            draw_rate=draws / total, average_margin_for_a=mean(margins),
            average_moves=mean(g.move_count for g in group),
            average_game_seconds=mean(g.elapsed_seconds for g in group),
            strategy_a_nodes_per_move=mean(r.nodes_visited for r in sa),
            strategy_b_nodes_per_move=mean(r.nodes_visited for r in sb),
            strategy_a_cutoffs_per_move=mean(r.alpha_beta_cutoffs for r in sa),
            strategy_b_cutoffs_per_move=mean(r.alpha_beta_cutoffs for r in sb),
            strategy_a_completed_depth=mean(r.deepest_completed_depth for r in sa),
            strategy_b_completed_depth=mean(r.deepest_completed_depth for r in sb),
            strategy_a_interruption_rate=mean(interrupted(r) for r in sa),
            strategy_b_interruption_rate=mean(interrupted(r) for r in sb),
        ))
    return rows


def rank(games: list[GameRow]) -> list[RankingRow]:
    by_experiment: dict[str, list[GameRow]] = defaultdict(list)
    for game in games:
        by_experiment[game.experiment].append(game)
    output: list[RankingRow] = []
    for experiment, group in by_experiment.items():
        names = sorted({g.player_0_strategy for g in group} | {g.player_1_strategy for g in group})
        scored = []
        for name in names:
            relevant = [g for g in group if name in (g.player_0_strategy, g.player_1_strategy)]
            wins = sum(g.winner_strategy == name for g in relevant)
            draws = sum(g.winner_strategy is None for g in relevant)
            losses = len(relevant) - wins - draws
            margins = [g.score_difference_p0 if g.player_0_strategy == name
                       else -g.score_difference_p0 for g in relevant]
            scored.append((name, relevant, wins, draws, losses,
                           (wins + 0.5 * draws) / len(relevant), mean(margins)))
        scored.sort(key=lambda item: (item[5], item[6]), reverse=True)
        for position, item in enumerate(scored, 1):
            name, relevant, wins, draws, losses, points, margin = item
            output.append(RankingRow(
                experiment=experiment, rank=position, strategy=name,
                games=len(relevant), wins=wins, draws=draws, losses=losses,
                points_rate=points, average_score_margin=margin,
                approximate_best_tested=position == 1,
            ))
    return output


def advantage(games: list[GameRow]) -> list[AdvantageRow]:
    grouped: dict[str, list[GameRow]] = defaultdict(list)
    for game in games:
        grouped[game.experiment].append(game)
    rows = []
    for experiment, group in sorted(grouped.items()):
        starter_wins = sum(g.winner_player == g.starting_player for g in group)
        nonstarter_wins = sum(g.winner_player is not None and g.winner_player != g.starting_player for g in group)
        draws = sum(g.winner_player is None for g in group)
        p0_wins = sum(g.winner_player == 0 for g in group)
        p1_wins = sum(g.winner_player == 1 for g in group)
        rows.append(AdvantageRow(
            experiment=experiment, games=len(group), starter_wins=starter_wins,
            nonstarter_wins=nonstarter_wins, draws=draws,
            starter_win_rate=starter_wins / len(group), player_0_wins=p0_wins,
            player_1_wins=p1_wins, player_0_win_rate=p0_wins / len(group),
        ))
    return rows


def strategy_row(value: Strategy) -> StrategyRow:
    w = value.settings.weights
    return StrategyRow(
        strategy=value.name, algorithm=value.algorithm_name,
        heuristic=value.heuristic_name, ordering=value.ordering_name,
        weights=value.weights_name, max_depth=value.settings.max_depth,
        time_limit_seconds=value.settings.time_limit_seconds,
        node_budget=value.settings.node_budget,
        preferred_root_enabled=value.preferred_root_enabled,
        **asdict(w),
    )


def write_csv(path: Path, rows: Iterable[object], row_type: type) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in fields(row_type)])
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def save(output: Output, directory: Path) -> None:
    write_csv(directory / "strategy_configurations.csv", output.strategies, StrategyRow)
    write_csv(directory / "all_games.csv", output.games, GameRow)
    write_csv(directory / "all_searches.csv", output.searches, SearchRow)
    write_csv(directory / "all_matchup_summaries.csv", output.summaries, SummaryRow)
    write_csv(directory / "all_rankings.csv", output.rankings, RankingRow)
    write_csv(directory / "starting_and_seat_advantage.csv", output.advantages, AdvantageRow)
    experiments = sorted({g.experiment for g in output.games})
    for experiment in experiments:
        write_csv(directory / f"{experiment}_games.csv",
                  (g for g in output.games if g.experiment == experiment), GameRow)
        write_csv(directory / f"{experiment}_searches.csv",
                  (r for r in output.searches if r.experiment == experiment), SearchRow)
        write_csv(directory / f"{experiment}_summary.csv",
                  (r for r in output.summaries if r.experiment == experiment), SummaryRow)
        write_csv(directory / f"{experiment}_ranking.csv",
                  (r for r in output.rankings if r.experiment == experiment), RankingRow)


def run(profile: str, seeds: tuple[int, ...]) -> Output:
    if profile == "smoke":
        pairs = [("smoke", strategy("H1", heuristic=heuristic_1, heuristic_name="H1", depth=2),
                  strategy("H2", heuristic=heuristic_2, heuristic_name="H2", depth=2))]
    else:
        pairs = experiment_pairs(profile)
    games: list[GameRow] = []
    searches: list[SearchRow] = []
    configurations: dict[str, Strategy] = {}
    game_id = 1
    for experiment, a, b in pairs:
        configurations[a.name] = a
        configurations[b.name] = b
        new_games, new_searches, game_id = schedule_pair(
            experiment, a, b, seeds, game_id
        )
        games.extend(new_games)
        searches.extend(new_searches)
    return Output(
        strategies=tuple(strategy_row(configurations[name]) for name in sorted(configurations)),
        games=tuple(games), searches=tuple(searches),
        summaries=tuple(summarize(games, searches)), rankings=tuple(rank(games)),
        advantages=tuple(advantage(games)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible Mancala AI experiments.")
    parser.add_argument("--profile", choices=("smoke", "quick", "full"), default="quick")
    parser.add_argument("--output-dir", type=Path, default=Path("experiment_results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = perf_counter()
    output = run(args.profile, tuple(args.seeds))
    save(output, args.output_dir)
    print(f"Completed {len(output.games)} games and {len(output.searches)} searches in "
          f"{perf_counter() - started:.2f}s.")
    print(f"CSV files written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
