# CSE318 N-Puzzle Variant Bank — 45 Practice Problems + Modification Guide

Built directly against your codebase (`node.py`, `heuristic.py`, `astar.py`, `main.py`). Each problem tells you exactly what to touch, gives a Python snippet for the fiddly part, flags the specific bug you're likely to introduce under time pressure, and gives the admissibility/consistency reasoning you'd need if asked to justify your heuristic.

**Format of your actual codebase, for reference while reading:**
- `node.py` — `Node(board, goal_board, move_count, heuristic, weight)`, `MOVES`, `get_blank`, `get_swapped_board(r,c,nr,nc)`, `generate_neighbours`, `is_solved`, `priority = move_count + weight*heuristic(...)`
- `heuristic.py` — pure `(board, goal_board) -> int` functions, `build_goal_lookup`, `HEURISTICS` dict
- `astar.py` — heap of `(priority, move_count, counter, node)`, `closed` set keyed by `board_key(board)`
- `main.py` — `read_from_file`, `is_solvable` (classic inversion-parity check), calls `a_star_search`

---

## 0. Universal Mistakes Checklist (applies across most problems below)

1. **Aliased mutable state.** `get_swapped_board` already deep-enough-copies the board (`row[:]` per row). The moment a variant needs *extra* per-node state (a dict of tile move-counts, a frozen-tile set, a "last direction" flag), you must copy *that* too in each child, or every node in the frontier silently shares — and corrupts — the same object.
2. **`board_key()` is board-only.** It hashes the grid, nothing else. If a variant's true cost-to-go depends on more than the grid (fatigue counts, cooldowns, frozen cells, wrap parity, last-move direction), the closed set is under-specified: two paths can reach the "same" board with different future costs, and the first one popped isn't necessarily best. You need to extend the key — e.g. `(board_key(board), frozenset(extra_state.items()))` — or accept the theoretical risk and note it in your report if the assignment doesn't require full correctness.
3. **`is_solved()` does exact cell-by-cell comparison.** Fine for standard/obstacle goals; wrong the moment "solved" means "any of several boards" or "ignore certain tiles" — you must rewrite it, not just reuse it.
4. **Heap tuple ordering.** `(priority, move_count, counter, node)` — `counter` exists *only* so Python never has to compare two `Node` objects (which have no `__lt__`). If you insert a new field before `counter`, ties on the earlier fields will fall through to comparing whatever you inserted — make sure it's comparable (int/float), not another `Node`.
5. **`is_solvable()` in `main.py` is the classic 15-puzzle parity check.** It assumes: single blank, standard adjacency moves, full permutation of `1..k²-1`. It is **wrong** for torus boards, multi-blank boards, obstacle boards, and non-square boards. Reusing it unmodified on those variants will reject solvable boards (or accept unsolvable ones). Either derive a new parity argument or skip the pre-check and let A* itself report failure (with a `time_limit` so you don't hang forever on a truly unsolvable board).
6. **`weight * heuristic(...)` reuses `move_count` as `g`.** If a problem redefines what a "move" costs, `move_count` *is* your cumulative cost now — decide up front whether the assignment wants you to print number-of-moves or total-cost, because once costs aren't uniformly 1 these two numbers diverge and graders check both.
7. **Mutable default arguments.** Don't write `def f(board, cache={})` for any memoization you bolt on — the dict persists across calls and will leak between test cases.
8. **`MOVES` + bounds check are two separate things.** Changing `MOVES` (e.g. adding diagonals) without changing the `0 <= nr < k` guard in `generate_neighbours` (e.g. to modulo, for wraparound) is the single most common copy-paste bug in this family of problems.
9. **Obstacle cells leak into heuristics.** `build_goal_lookup` maps *every* value in `goal_board` to a position — including `-1`. `hamming`/`manhattan`/`euclidean`/`linear_conflict`/`custom_heuristic` only special-case `val == 0`. The moment obstacles exist, you must also skip `val == -1` everywhere, or the heuristic silently counts the obstacle as a "misplaced tile."
10. **`k` derived inconsistently.** Your own `linear_conflict` computes `k` from `len(row)` in one loop and implicitly assumes square boards elsewhere. For non-square variants, always derive `rows = len(board)`, `cols = len(board[0])` once at the top and thread both through — don't recompute per-loop.

---

## Group A — Cost / g(n) Variants (path-dependent, non-uniform cost)

### A1. Tile Fatigue Cap
**Change:** Like C1's fatigue rule, but cost caps at 3× face value after the third move of a tile (`cost = min(times_moved, 3) * value`).
**Touch:** `node.py`, `astar.py`
**Algo:**
- Give `Node` a `tile_moves: dict` field, copied (not aliased) from parent.
- In `generate_neighbours`, the tile that *slides into the blank* is `self.board[nr][nc]` (not the blank itself).
- `times = self.tile_moves.get(moved_val, 0) + 1`; `cost = min(times, 3) * moved_val`; child's `move_count = self.move_count + cost`; child's `tile_moves[moved_val] = times`.
**Snippet:**
```python
moved_val = self.board[nr][nc]
new_moves = dict(self.tile_moves)   # copy, not alias
new_moves[moved_val] = new_moves.get(moved_val, 0) + 1
cost = min(new_moves[moved_val], 3) * moved_val
child = Node(self.get_swapped_board(r, c, nr, nc), self.goal_board,
             self.move_count + cost, self.heuristic, self.weight)
child.tile_moves = new_moves
```
**Watch out:** forgetting `dict(self.tile_moves)` (aliasing bug #1); indexing the wrong cell for "moved tile" (it's the neighbor's value, not the blank's).
**Heuristic:** weighted-Manhattan ignoring fatigue stays admissible — fatigue only ever *adds* cost above the fatigue-free lower bound, so `h ≤ true cost` still holds; it just gets less informative deep into the search.

### A2. Fatigue Reset on Direction Change
**Change:** A tile's fatigue counter resets to 1× if this move is in a different direction than its *last* move; otherwise it increments as usual.
**Touch:** `node.py`
**Algo:** Track `last_direction: dict[tile] -> (dr,dc)` alongside `tile_moves`, same copy discipline as A1.
**Watch out:** direction must be defined relative to the *tile's* motion, which is the opposite of the blank's motion (tile moves `(-dr,-dc)` relative to blank's `(dr,dc)`) — easy sign-flip bug.
**Heuristic:** same as A1 — ignore fatigue in h, remains admissible.

### A3. Move-Index Cost
**Change:** The n-th move overall (not tile-dependent) costs `n`. First move costs 1, second costs 2, etc.
**Touch:** `node.py`
**Algo:** `cost = self.move_count_index + 1` where `move_count_index` is just "how many moves so far," separate from cumulative cost. You need *two* counters now: moves-taken and cumulative-cost.
**Snippet:**
```python
child_g = self.g + (self.moves_taken + 1)
child.moves_taken = self.moves_taken + 1
```
**Watch out:** don't conflate `move_count` (used elsewhere as g) with "moves taken" — you now need both fields, and the tie-break field in the heap should probably stay as `moves_taken`, not cumulative cost, to match your existing convention.
**Heuristic:** admissible baseline is `h(n) = (remaining_moves_lower_bound)`; since exact future move-index costs are unknown at heuristic-time, a safe admissible heuristic is `Manhattan(n)` interpreted as a move-count lower bound, **not** multiplied by anything — multiplying by expected index would overestimate and break admissibility.

### A4. Distance-Weighted Cost
**Change:** Cost of moving tile `t` = `t`'s Manhattan distance to its goal position *before* the move.
**Touch:** `node.py`, needs `goal_pos` lookup (already exists via `build_goal_lookup` in `heuristic.py` — import it).
**Watch out:** compute the distance from the *pre-move* position (i.e. `(nr, nc)`, where the tile currently sits), not post-move — off-by-one-state bug is easy here.
**Heuristic:** Manhattan-distance-of-h is no longer simply "1 per tile out of place" — since real cost per move ≥ 0 and can be 0 (tile already home but forced to move away then back), a safe fallback is `h = 0`-lower-bound style reasoning, or just use unweighted Manhattan distance as a (weaker but still valid) admissible heuristic since it never overestimates true minimum moves, and moves cost ≥0.

### A5. Alternating Parity Cost
**Change:** `cost = 1` if the move index is odd, `3` if even.
**Touch:** `node.py`
**Snippet:** `cost = 1 if (self.moves_taken + 1) % 2 == 1 else 3`
**Watch out:** parity of *which* counter — moves_taken starting at 0 vs 1 changes which moves are "odd." Print a tiny worked example by hand before trusting your indexing.
**Heuristic:** worst case every future move costs 3, best case alternates down to 1 — for admissibility use the *minimum* possible per-move cost (1) times Manhattan distance as your lower bound: `h = manhattan(board, goal)` (not `3 * manhattan`).

### A6. Directional Gravity Cost
**Change:** Vertical moves (blank up/down) cost 2; horizontal moves cost 1.
**Touch:** `node.py`
**Algo:** `MOVES` already stores `(dr, dc)`; `cost = 2 if dr != 0 else 1`.
**Watch out:** this is the easiest one in the set — the bug people introduce is applying the cost to the *blank's* direction vs. reasoning about it as the tile's direction (they're the same magnitude, just double check sign isn't the issue since we only care about axis, not direction).
**Heuristic:** `h(n) = Σ 1·|Δcol| + 2·|Δrow|` per tile (weight vertical component by 2) — this is a *consistent* generalization of Manhattan distance and stays admissible/consistent because it exactly mirrors the true minimum per-axis cost.

### A7. Pair-Sum Cost
**Change:** Cost of a move = (value of the tile that moves) + (count of tiles currently in their correct position).
**Touch:** `node.py`, needs a quick "how many correct" scan — you already have `is_solved`'s comparison logic; factor a `count_correct(board, goal_board)` helper out of it.
**Watch out:** this makes cost *increase* as you approach the goal, which is a great trap for candidates who assume "closer to goal = cheaper" — don't let that assumption leak into heuristic design.
**Heuristic:** since the "count correct" term is bounded by `k²`, a safe (if loose) admissible heuristic is plain Manhattan distance (ignore the count-correct term entirely when estimating remaining cost — it can only add cost, never subtract, so h stays a valid lower bound).

### A8. Cooldown Cost
**Change:** Moving the same tile you moved on the immediately preceding step costs double.
**Touch:** `node.py`
**Algo:** Track `last_moved_tile` per node (simple scalar, no dict needed — cheap to copy).
**Snippet:**
```python
moved_val = self.board[nr][nc]
cost = 2 * moved_val if moved_val == self.last_moved_tile else moved_val
```
**Watch out:** initialize `last_moved_tile = None` on the root node, and make sure `None == moved_val` is never accidentally true (it isn't, since board values are ints, but double check you didn't default it to `0`).
**Heuristic:** ignore cooldown in h (same admissibility argument as A1) — Manhattan distance stays a valid lower bound since cooldown only inflates cost.

### A9. Exponential Fatigue
**Change:** `cost = value * 2^(times_moved - 1)`.
**Touch:** `node.py` (same skeleton as A1, different cost formula).
**Watch out:** costs can blow up fast — if your assignment gives a time limit, exponential fatigue can make even small boards slow because the search keeps preferring never-before-moved tiles, which can push branching in unexpected directions; test with `time_limit` set and confirm your solver reports `timed_out` gracefully instead of hanging.
**Heuristic:** same reasoning as A1; unweighted Manhattan remains a valid (if weak) admissible lower bound.

### A10. Budgeted Cost
**Change:** Find the minimum-*moves* solution such that total cost stays ≤ a given budget `B`; report "impossible" if no such path exists.
**Touch:** `astar.py`, `node.py`
**Algo:** Prune any node with `g > B` before pushing to the heap (`if child.move_count <= B: heapq.heappush(...)`). Among nodes reaching the goal within budget, you want *minimum move count*, not minimum cost — so your priority function for tie-breaking/goal-selection needs a secondary key on `moves_taken`, while pruning is on cumulative cost.
**Watch out:** this is a two-objective problem (cost is a *constraint*, moves is the *objective*) — don't accidentally optimize for cost when the problem asks you to optimize for move-count subject to a cost ceiling. Re-read the problem statement's exact wording before coding.
**Heuristic:** you need *two* heuristics here — one under-estimating remaining move-count (Manhattan) for the objective, and a separate one under-estimating remaining cost (to prune infeasible branches early) — don't conflate them into a single `f`.

---

## Group B — Board Topology / Movement-Rule Variants

### B1x. Cylinder (Horizontal-Wrap-Only) Board
**Change:** Left/right wraps around; up/down does not.
**Touch:** `node.py`
**Snippet:**
```python
for dr, dc in self.MOVES:
    if dc != 0:
        nr, nc = r, (c + dc) % k          # horizontal: wrap
    else:
        nr, nc = r + dr, c                # vertical: normal bound check
    if 0 <= nr < k:
        ...
```
**Watch out:** mixing wrap logic and bound-check logic in the same expression is where people introduce off-by-one errors — split the two axes explicitly like above rather than trying to write one clever formula.
**Heuristic:** `dc(t) = min(|Δc|, k − |Δc|)` (toroidal, from B1) but `dr(t) = |Δr|` (plain, no wrap) — mixed metric, still admissible since each axis's formula is individually a tight lower bound for that axis's movement cost.

### B2x. Cylinder (Vertical-Wrap-Only)
**Change:** Mirror of B1x — rows wrap, columns don't.
**Touch:** `node.py` — same pattern, swap which axis wraps.
**Watch out:** if you copy-paste from B1x, make sure you swap *both* the movement wrap and the heuristic's wrapped axis — a common mistake is wrapping movement on rows but leaving the heuristic wrapping columns, giving an inconsistent (and possibly inadmissible via the "wrong axis is optimistic") heuristic.
**Heuristic:** `dr(t) = min(|Δr|, k − |Δr|)`, `dc(t) = |Δc|`.

### B3x. 8-Directional (Diagonal) Blank Movement
**Change:** Blank can also move to the 4 diagonal neighbors, cost 1 each (or `√2` if you want realism, but integer costs are usually expected).
**Touch:** `node.py`
**Algo:** Extend `MOVES` to 8 entries: `[(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)]`.
**Watch out:** diagonal moves make the classic inversion-parity solvability check completely inapplicable (Group 0, mistake #5) — don't call `is_solvable` on this variant at all.
**Heuristic:** Manhattan distance is no longer admissible-and-tight for diagonal movement — use **Chebyshev distance** instead: `h = Σ max(|Δr|, |Δc|)`, which is the correct admissible/consistent metric when diagonal moves cost the same as orthogonal moves.

### B4x. Knight-Move Puzzle
**Change:** Blank moves in an L-shape (like a chess knight) instead of sliding to an adjacent cell.
**Touch:** `node.py`
**Algo:** `MOVES = [(±1,±2), (±2,±1)]` (8 combinations).
**Watch out:** with knight moves, `generate_neighbours`'s "swap blank with tile" semantics still work mechanically (swap board[r][c] and board[nr][nc]) but conceptually this is a *very* different puzzle — sanity-check with a tiny 3×3 board by hand that a solution even reads as sensible before trusting the solver on bigger inputs.
**Heuristic:** true admissible heuristic for knight-distance is non-trivial (no simple closed form); a safe fallback is `h = ⌈Manhattan(t) / 3⌉` per tile (since a knight move covers at most 3 Manhattan-units of displacement) — still admissible, just weak. State this reasoning explicitly if asked to justify.

### B5x. No-Undo Rule
**Change:** The blank cannot immediately reverse its previous move (no moving right then immediately left).
**Touch:** `node.py`
**Algo:** Store `last_move: (dr,dc)` on each node; in `generate_neighbours`, skip the direction `(-last_dr, -last_dc)`.
**Snippet:**
```python
for dr, dc in self.MOVES:
    if self.last_move is not None and (dr, dc) == (-self.last_move[0], -self.last_move[1]):
        continue
    ...
```
**Watch out:** this changes the state space (the "same board" can now be reached via paths with different `last_move`, which *does* affect what moves are legal next) — per Group 0 mistake #2, your closed-set key technically needs `last_move` included for full correctness. In practice this rule rarely changes the optimal cost (undoing is never useful in an *optimal* solution anyway), so many graders accept board-only closed sets here — but know the caveat.
**Heuristic:** unaffected — Manhattan distance stays admissible since the rule only removes moves, never changes their cost.

### B6x. Sliding-Two Puzzle
**Change:** The blank can slide 1 or 2 cells in a straight line (jumping over one tile, which shifts along with it); cost equals distance moved.
**Touch:** `node.py`
**Algo:** For each direction, also generate the "2-cell" neighbor if both intermediate and destination cells are in-bounds; the tile at distance-1 and the tile at distance-2 both shift by one position toward the blank's origin.
**Watch out:** this is the trickiest board-mutation of the bunch — you're now moving *two* tiles in one operation, not swapping two cells. Write `get_swapped_board` won't directly apply; you need a new helper that shifts a 3-cell run.
**Heuristic:** Manhattan distance divided by 2 per tile is *not* generally admissible (a single tile might still only move 1 cell at a time in the optimal solution) — safest is to keep plain Manhattan distance (admissible because 2-cell moves can only help, never hurt, the lower bound).

### B7x. Multi-Blank Puzzle (Two Blanks)
**Change:** Two `0`-cells exist; either can move each turn.
**Touch:** `node.py`
**Algo:** `get_blank` must return *both* blank positions (rename to `get_blanks() -> list`); `generate_neighbours` loops over both blanks × 4 directions.
**Watch out:** `is_solved` and `build_goal_lookup` in `heuristic.py` use a dict keyed by tile value — with two `0`s, `build_goal_lookup` will silently overwrite one 0's goal position with the other's, since dict keys must be unique. You must special-case value `0` out of the lookup entirely (you likely already skip `val == 0` in the heuristic loops — just confirm the *lookup construction* also doesn't choke on duplicate keys, since it currently does `{val: (r,c) for ...}` which just keeps the last-seen position for `0` and is *not* a crash but *is* silently wrong if you ever query it).
**Heuristic:** compute Manhattan distance summed over all *numbered* tiles only, exactly as before — blanks contribute 0. This remains admissible unchanged.

### B8x. Locked-Direction Puzzle
**Change:** Odd-numbered moves must be horizontal, even-numbered moves must be vertical (forced alternation of axis).
**Touch:** `node.py`
**Algo:** In `generate_neighbours`, filter `MOVES` by axis based on `(self.moves_taken + 1) % 2`.
**Watch out:** classic off-by-one on whether move #1 is "odd" (yes) and whether that maps to horizontal or vertical per the problem statement — write out the first 3 moves by hand before trusting the parity direction.
**Heuristic:** Manhattan distance stays admissible (it's still a lower bound on total displacement) but is far less *informed* here since many "obviously good" moves are illegal at any given step — don't be surprised if search explores more nodes than the unconstrained puzzle.

### B9x. Non-Square (M×N) Puzzle
**Change:** Board is `rows × cols`, not `k × k`.
**Touch:** `node.py`, `heuristic.py`, `main.py`
**Algo:** Replace every `k = len(board)` with `rows = len(board)`, `cols = len(board[0])`, and thread both through bound checks (`0 <= nr < rows and 0 <= nc < cols`).
**Watch out:** this is exactly Group 0 mistake #10 — your `linear_conflict` function currently derives its "row length" from `len(row)` inside the row-loop and implicitly assumes square via `zip(*board)` for the transpose (which *does* work correctly for non-square, actually — but double-check the loop bound in `line_removal_lists`, which does `k = len(board[0])` and uses it for *both* `row_removal` and `col_removal` array sizes — that's wrong for non-square, since row_removal should have `rows` entries and col_removal should have `cols` entries).
**Heuristic:** Manhattan and linear-conflict logic generalize cleanly to non-square boards as long as you fix the row/col count bug above — no conceptual change needed.

### B10x. Wrap-With-Scaling-Penalty
**Change:** Like B1 (torus), but wraparound cost equals `k` (board size) instead of a flat 2.
**Touch:** `node.py`
**Algo:** Same wrap-detection as B1, just change the flat cost constant to `k`.
**Watch out:** since cost now depends on `k`, make sure `k` is captured once from `len(self.board)`, not recomputed inconsistently, and that it's read *before* any board mutation.
**Heuristic:** the toroidal-Manhattan heuristic from B1 (`min(Δ, k−Δ)` per axis) is still a lower bound on *move count*, but not on *cost* now that wraps cost `k` instead of 1 — for true admissibility on cost, either don't credit any benefit from wrapping in h (i.e., fall back to plain non-toroidal Manhattan distance, which safely under-estimates since it assumes the cheapest-possible per-move cost of 1) or scale the toroidal component down conservatively.

---

## Group C — Obstacle & Special-Cell Variants

### C-base note
Multiple static obstacles are actually **free** in your current representation: `-1` is just a board value, and the moment you add `board[nr][nc] != -1` to `generate_neighbours`'s guard, any number of `-1` cells work without further change. Don't overthink "multiple obstacles" — it's a one-line guard, not a new data structure.

### C1x. Multiple Static Obstacles
**Change:** N blocked cells instead of 1.
**Touch:** `node.py` (guard), `heuristic.py` (skip `-1` in all lookups)
**Snippet:**
```python
if 0 <= nr < k and 0 <= nc < k and self.board[nr][nc] != -1:
    ...
```
**Watch out:** exactly Group 0 mistake #9 — every heuristic function's inner loop currently does `if val == 0: continue`; you need `if val == 0 or val == -1: continue` in **all five** heuristic functions if you're expected to support the full `HEURISTICS` dict, not just the one you happen to test.
**Heuristic:** unchanged conceptually from A1 — Manhattan/linear-conflict over numbered tiles only, obstacles excluded entirely (they contribute 0, same as blanks).

### C2x. One-Way Door Cells
**Change:** A marked cell can only be *entered* from one specific direction (e.g., only from above); entering from the side is illegal even if the cell is otherwise open.
**Touch:** `node.py`
**Algo:** Maintain a dict `one_way: {(r,c): allowed_entry_direction}`; in `generate_neighbours`, when the blank is about to move into `(nr,nc)`, check if `(nr,nc)` is a one-way cell and if the move's direction matches the allowed entry direction.
**Watch out:** "entry direction" is about where the *blank* is coming *from*, i.e. the direction of blank travel — easy to accidentally check the tile's direction (opposite sign) instead.
**Heuristic:** Manhattan distance may now *underestimate less tightly* since paths are constrained, but it's still a valid lower bound (constraints only remove moves, they don't reduce true cost below what Manhattan predicts) — no formula change needed, just note in your report that it's weaker/less informed here.

### C3x. Portal Cells
**Change:** Entering one portal cell instantly teleports the blank to its paired portal cell (cost of the whole hop = 1, or some fixed value per problem statement).
**Touch:** `node.py`
**Algo:** Maintain `portal_pairs: dict[(r,c) -> (r,c)]`; after computing a normal neighbor `(nr,nc)`, if it's a portal, redirect the swap target to the paired coordinate instead.
**Watch out:** decide (and state explicitly in your solution) whether teleporting swaps the blank with whatever tile currently occupies the *destination* portal, or is otherwise defined — ambiguous portal semantics is the #1 way to lose marks on this style of problem, so over-specify your assumption in a comment.
**Heuristic:** portals can only *shorten* true distances, so a heuristic that ignores portals entirely (plain Manhattan) remains admissible (it may just significantly overestimate near a portal) — safest choice under time pressure rather than trying to build a portal-aware shortest-path heuristic.

### C4x. Sticky / Freezing Cell
**Change:** Once a numbered tile enters a marked cell, it can never be moved again for the rest of the solution.
**Touch:** `node.py`
**Algo:** Track `frozen: frozenset` of tile values on each node (copy-not-alias, per Group 0 #1); in `generate_neighbours`, skip any move where `self.board[nr][nc] in self.frozen`.
**Watch out:** freeze the tile *after* it lands on the marked cell (i.e. the child node gets the updated frozen set, not the parent) — freezing too early can make the puzzle artificially unsolvable in your simulation even when the real problem is solvable.
**Heuristic:** once a tile is frozen off-goal, the puzzle may become truly unsolvable from that state — h should reflect this: if any frozen tile is not in its goal position, return `float('inf')` (or a very large sentinel) for that node, which A* will treat as dead weight and effectively prune. Confirm this doesn't break your priority-queue tuple comparisons (use a big finite int like `10**9`, not literal `inf`, if you're worried about interactions with `weight` multiplication or JSON output).

### C5x. Timed (Toggling) Obstacle
**Change:** A specific cell is blocked only on even-numbered move steps; open on odd steps.
**Touch:** `node.py`
**Algo:** The blocked/open status depends on `self.moves_taken`, so check it fresh at each `generate_neighbours` call — no extra state needed beyond what you already track.
**Watch out:** this makes the "same board configuration" reachable-or-not depending on *when* you arrive — Group 0 mistake #2 applies directly: two paths reaching an identical board at different move-counts may have different future legality, so board-only closed-set keys are provably incorrect here. If your time budget allows, key the closed set on `(board_key(board), moves_taken % 2)` — the period of the toggle — which is the minimal correct augmentation.
**Heuristic:** Manhattan distance remains admissible (the toggle only ever removes legal moves at specific times, never reduces true cost below the unconstrained lower bound).

### C6x. Ice Cell (Frictionless Sliding)
**Change:** If the blank slides onto a marked "ice" cell, it keeps moving in the same direction until it hits a wall, obstacle, or the edge — it doesn't stop on the ice cell itself. Cost = number of cells actually traversed (or a flat 1, per problem statement — read carefully).
**Touch:** `node.py`
**Algo:** Instead of a single-step swap, simulate a chain: starting from the blank, keep stepping in direction `(dr,dc)` while the next cell is ice or in-bounds-and-open, shifting each tile encountered back by one position, until you hit a non-ice stopping cell.
**Watch out:** this is the most state-mutation-heavy variant here — you're shifting an entire run of tiles, not swapping two cells; write a dedicated `slide_chain(board, r, c, dr, dc)` helper and test it in isolation (print intermediate boards) before wiring it into `generate_neighbours`, or you will spend your whole exam window debugging one function.
**Heuristic:** plain Manhattan distance is still admissible (ice can only ever help a tile travel further per "move," never increase true cost) but very uninformed — mention this trade-off if the problem asks you to discuss heuristic quality.

### C7x. Obstacles + Torus (Compound)
**Change:** Combine A1 (obstacle) and B1 (torus) — board wraps, and some cells are permanently blocked.
**Touch:** `node.py`, `heuristic.py`
**Algo:** Apply the modulo-wrap movement from B1 *and* the `!= -1` guard from A1 together; note that with wraparound, an obstacle "behind" the blank via wrap is just as blocking as one directly adjacent — no special-casing needed if both checks are applied uniformly after computing `(nr, nc) = (r+dr) % k, (c+dc) % k`.
**Watch out:** `is_solvable` (Group 0 #5) is now doubly wrong — neither the parity check nor a hand-derived torus-only variant will account for obstacles; skip the pre-check entirely and rely on `time_limit` + "no goal found" reporting.
**Heuristic:** combine toroidal-Manhattan (`min(Δ, k−Δ)` per axis) with obstacle-skipping (`val not in {0,-1}`) — both modifications are independently admissible-preserving, and admissibility is preserved under composition here since neither modification *adds* cost, only removes/reroutes it.

---

## Group D — Heuristic-Focused Variants (dynamics unchanged, heuristic is the assignment)

### D1x. Walking Distance Heuristic
**Change:** Implement Walking Distance — a heuristic that computes, independently, the minimum number of row-moves to get every tile into its correct *row* and the minimum number of column-moves to get every tile into its correct *column*, then sums them (this is a stronger admissible heuristic than Manhattan for the 15-puzzle).
**Touch:** `heuristic.py` (new function), `main.py` (`SELECTED_HEURISTIC`)
**Algo:** Precompute, for each row, a mini-BFS over "row profiles" (counts of which goal-row each tile in this row belongs to) — this is genuinely involved; if under exam time pressure, a partial-credit fallback is to implement it only for the row component and reuse plain Manhattan for columns (state this simplification explicitly).
**Watch out:** don't confuse Walking Distance with Manhattan-of-rows-only — the real WD heuristic requires solving a mini-puzzle-within-a-puzzle (tracking blank-row movement too), which is easy to under-implement into something that looks plausible but isn't actually admissible.
**Heuristic insight:** WD dominates Manhattan distance (i.e. `WD(n) ≥ Manhattan(n)` always) while remaining admissible, because it captures row/column "traffic jams" that Manhattan ignores — this is exactly the kind of fact graders want you to state and briefly justify.

### D2x. Pattern Database Heuristic (subset of tiles)
**Change:** Precompute, via backward BFS from the goal, exact minimum move-counts to solve just a subset of tiles (e.g. `{1,2,3,4,5,6}`) ignoring the rest, and use that as `h`.
**Touch:** `heuristic.py` (offline precompute step + lookup function)
**Algo:** BFS backward from goal over "abstract states" (positions of only the chosen tiles + blank), store `state -> distance` in a dict; at query time, project the real board onto the abstract state and look up.
**Watch out:** the abstract state space can still be large — for a 4×4 board with 6 tracked tiles the state space is roughly `16!/(16-7)!` which is large but usually fine; the actual bug people hit is forgetting the blank must be part of the abstract state too (since blank position affects reachability/cost within the abstraction).
**Heuristic insight:** PDB heuristics are admissible because they solve a *relaxation* of the true problem (ignoring some tiles is equivalent to allowing them to overlap / pass through each other, which can only make the abstract problem easier, i.e. cheaper) — this relaxation argument is the standard admissibility proof and is worth writing out if asked.

### D3x. Prove/Disprove Admissibility of a Given Heuristic
**Change:** You're handed a specific formula (e.g. `h(n) = 2 * manhattan(n)`, or `h(n) = manhattan(n) + hamming(n)`) and asked to determine whether it's admissible, with justification, not just implement it.
**Touch:** none (theory question, possibly a small script to empirically stress-test on random solvable boards by comparing `h(n)` against a brute-force optimal solver on small `k`).
**Algo for the *check* (recommended even though it's a "theory" question — do this on paper AND validate empirically): generate random small (e.g. 3×3) solvable boards, run your exact A* with `weight=1` and heuristic disabled (`h=0`, i.e. plain Dijkstra/uniform-cost) to get ground truth optimal cost, then compare against the candidate `h(n)` — if `h(n) > true_cost` for any sampled board, it's disproven.
**Watch out:** `2 * manhattan` is a classic **inadmissible** trap — since a single tile move changes Manhattan distance by exactly ±1, and doubling it means `h` can exceed the true remaining move count; students often "prove" admissibility by testing only a few easy boards where it happens to hold.
**Heuristic insight:** a heuristic is admissible iff it never overestimates true cost-to-goal on *any* reachable state — one counterexample is a valid disproof; a full proof generally requires a relaxation argument (show `h` is the exact cost of an easier version of the problem) since you can't exhaustively check all states.

### D4x. Combined Heuristic on Non-Square Board
**Change:** Adapt your existing `custom_heuristic` (Manhattan + linear-conflict + corner bonuses) to work on an M×N board.
**Touch:** `heuristic.py`
**Algo:** Same fix as B9x — separate `rows`/`cols`, and audit `compute_corner_bonus`'s hardcoded corner list `[[0,0],[0,k-1],[k-1,0]]`, which needs `rows-1`/`cols-1` instead of a single `k-1`.
**Watch out:** `compute_last_move_bonus` references `goal_board[br][bc-1]` and `goal_board[br-1][bc]` — if the blank's goal position is in row 0 or column 0, these indices wrap to `-1` in Python (silently valid but semantically wrong!) instead of raising an error. This is a real latent bug in your current code worth being aware of even on the square-board version — Python doesn't error on negative indices, it just gives you the wrong cell.
**Heuristic insight:** corner/last-move bonuses must be proven not to break admissibility — your existing `custom_heuristic` earns bonus points for detecting *forced extra moves* around fixed corners/edges (a standard, provably-admissible refinement technique), but the bonus logic must never fire when it isn't truly forced, or you lose admissibility.

### D5x. Dynamic (Annealed) Weighting
**Change:** Instead of a fixed `weight`, decrease it over the course of the search — e.g. start at `weight=2.0` and linearly anneal toward `1.0` as `num_explored_nodes` grows, trading early speed for later optimality guarantees.
**Touch:** `node.py`, `astar.py`
**Algo:** `priority` can no longer be computed once at node-creation time if it depends on global search progress — either recompute priorities lazily at pop-time, or accept that this variant sacrifices strict A* semantics for a weighted/anytime flavor (typically fine, since most "annealed weight" assignments explicitly want Weighted-A*-style behavior, not textbook-optimal A*).
**Watch out:** if you recompute priority at pop-time based on global search state, you must **not** rely on lazy-deletion-via-closed-set the same way, since a node's priority in the heap may now be stale relative to when it's popped — this can subtly break correctness; if in doubt, keep weight fixed per *node* (captured at creation time) rather than trying to mutate it live, and only vary the weight *passed into new nodes* as time goes on.
**Heuristic insight:** Weighted A* with `weight > 1` is not admissible (it can return suboptimal solutions) but is bounded-suboptimal: the returned solution cost is at most `weight × optimal`. Annealing weight down toward 1.0 over time is a standard technique to get "good fast, then provably-optimal-if-time-allows" behavior — worth stating this bound explicitly if asked to characterize solution quality.

### D6x. Heuristic Design for Path-Dependent Cost (C1-style)
**Change:** Given a fatigue-cost puzzle (like the provided C1), justify why weighted-Manhattan-ignoring-fatigue remains admissible, and discuss what a *tighter* admissible heuristic would need.
**Touch:** none (analysis question), optionally a stronger heuristic implementation.
**Algo/insight:** Since fatigue costs are always `≥` the tile's base face value (first move already costs `1×value`, and every subsequent move only adds more), a heuristic using `Σ value_t × Manhattan(t)` is a valid *lower bound* only if we assume every tile needs to move **at least** its Manhattan-distance-many times and each of those moves costs **at least** its face value — which the C1 problem statement's own `h(n) = Σ t × (Manhattan components)` formula already encodes correctly. A *tighter* heuristic could account for the fact that a tile needing `d` moves will actually cost `value × (1+2+...+d) = value × d(d+1)/2` under full fatigue, not `value × d` — but this requires knowing `d` per tile up front (which Manhattan distance already gives you), so `h_tight(n) = Σ value_t × d_t(d_t+1)/2` where `d_t = Manhattan(t)` is a strictly tighter, still-admissible heuristic (since it exactly captures worst-case fatigue-inflated cost of moving each tile its minimum required number of times, and real cost can only be ≥ this since tiles may need to move even more than `d_t` times due to interference between tiles).
**Watch out:** don't just guess "square the Manhattan distance" without deriving why — the derivation above is what separates a correct write-up from a plausible-sounding but wrong one.

---

## Group E — Goal-State Variants

### E1x. Any-of-K Accepted Goal Boards
**Change:** A list of goal boards is given; solving to *any one* of them counts as success.
**Touch:** `node.py` (`is_solved`), `heuristic.py` (heuristic call site)
**Algo:** `is_solved` becomes `any(board == g for g in goal_boards)`; heuristic becomes `min(heuristic(board, g) for g in goal_boards)`.
**Watch out:** recomputing `min(...)` over all goals at every single node is `O(#goals)` per heuristic call — fine for small goal-lists, but if the assignment implies many goals, precompute per-goal lookups once and reuse.
**Heuristic insight:** `h = min_i h_i` is admissible for the "reach any goal" problem as long as each `h_i` is individually admissible for its own goal — because the true cost to the nearest goal equals `min_i(true cost to goal i)`, and `min_i h_i(n) ≤ min_i (true cost_i(n))` follows directly from each `h_i(n) ≤ true cost_i(n)`. This is a clean, quotable admissibility argument.

### E2x. "Don't Care" Wildcard Tiles
**Change:** Certain tile IDs (given in a list) can be anywhere in the goal — their position is never checked.
**Touch:** `heuristic.py` (`build_goal_lookup`, all five heuristic functions), `node.py` (`is_solved`)
**Algo:** Skip wildcard tile IDs in both `is_solved`'s comparison and every heuristic's inner loop (same pattern as skipping `0`/`-1`).
**Watch out:** `build_goal_lookup` is a dict comprehension over `goal_board` — if a wildcard tile also appears literally somewhere in `goal_board` (it must, for the board to be a valid permutation), the lookup will still map it to *some* position; the fix must be at the *usage* site (skip wildcard IDs in the loops), not by trying to remove them from the lookup dict.
**Heuristic insight:** ignoring wildcard tiles entirely in `h` keeps it admissible (fewer constraints can only reduce or preserve true cost, never increase it — so a heuristic computed as if those tiles don't exist never overestimates).

### E3x. Rotationally-Equivalent Goal
**Change:** The puzzle counts as solved if the board matches the goal *or* any 90°/180°/270° rotation of it.
**Touch:** `node.py` (`is_solved`), `heuristic.py`
**Algo:** Precompute the 3 rotated goal boards once (`goal_90, goal_180, goal_270`) via standard matrix-rotation, then treat this as E1x (any-of-K) with `K=4`.
**Snippet (rotate 90° clockwise):**
```python
def rotate90(board):
    return [list(row) for row in zip(*board[::-1])]
```
**Watch out:** rotating a board with an obstacle or blank changes *which* rotated goal is "solvable" from a given start (parity/reachability arguments differ per rotation) — don't assume all 4 rotated goals are equally reachable; let A* / your solvability logic discover this rather than assuming symmetry.
**Heuristic insight:** same `min` argument as E1x — take the min heuristic over the 4 rotated goals.

### E4x. Mirror-Equivalent Goal
**Change:** Goal or its horizontal mirror both count as solved.
**Touch:** same pattern as E3x, but `mirrored = [row[::-1] for row in goal_board]`.
**Watch out:** identical caveat to E3x re: reachability — a mirrored goal is not automatically reachable from every solvable start under standard adjacency moves (this relates to the classic 15-puzzle parity fact that mirroring swaps solvability classes for even-width boards) — worth a one-line note in your report rather than silently assuming both are always reachable.
**Heuristic insight:** `min` over the two candidate goals, same admissibility argument as E1x.

### E5x. Adjacency-Constraint Goal (no fixed positions)
**Change:** "Solved" means certain tile pairs are adjacent to each other (e.g. tile 1 must be orthogonally adjacent to tile 2), not that tiles sit at fixed coordinates.
**Touch:** `node.py` (`is_solved` — complete rewrite), `heuristic.py` (needs a bespoke heuristic, standard Manhattan-to-fixed-goal doesn't apply)
**Algo:** `is_solved` scans the board for each required pair and checks Chebyshev/Manhattan adjacency (distance == 1) between their positions rather than comparing to a fixed goal grid.
**Watch out:** this variant has no unique goal board, so anything in your code that assumes a single `goal_board` object (heuristic signatures, `build_goal_lookup`) needs restructuring — this is one of the harder variants precisely because it breaks your codebase's core assumption; budget extra time.
**Heuristic insight:** a reasonable admissible heuristic is `Σ over required pairs of max(0, current_distance(pair) - 1)` (each pair needs at least this many moves to become adjacent, and pairs' movements can overlap/help each other, so summing independently is a valid, if loose, lower bound).

### E6x. Farthest-Goal / Hardest-Instance Meta-Search
**Change:** Given a start board and a *list* of candidate goal boards, report which goal requires the maximum optimal cost to reach (and what that cost is).
**Touch:** `main.py` only — this is a wrapper, not a core algorithm change.
**Algo:**
```python
best_goal, best_cost = None, -1
for g in goal_boards:
    num_moves, _, path, _, timed_out = a_star_search(board, g, heuristic, weight=1)
    if not timed_out and num_moves is not None and num_moves > best_cost:
        best_cost, best_goal = num_moves, g
```
**Watch out:** this is `O(#goals)` full A* runs — if the goal list is large and boards are big, you may need a `time_limit` per run and to handle `timed_out` explicitly rather than assuming every run finishes.
**Heuristic insight:** no heuristic redesign needed — this just re-runs your existing exact solver once per candidate goal; the interesting part is careful bookkeeping across runs, not search theory.

---

## Group F — Search-Algorithm Variants

### F1x. IDA* (Iterative Deepening A*)
**Change:** Replace the heap-based approach with IDA* — useful when memory, not time, is the binding constraint.
**Touch:** new function in `astar.py` (or a parallel `ida_star.py`)
**Algo:**
```
threshold = h(start)
loop:
    result, next_threshold = DFS(start, g=0, threshold)
    if result == FOUND: return path
    if next_threshold == infinity: return no solution
    threshold = next_threshold

DFS(node, g, threshold):
    f = g + h(node)
    if f > threshold: return NOT_FOUND, f
    if is_solved(node): return FOUND, f
    min_exceeded = infinity
    for child in generate_neighbours(node):
        if child == parent (avoid trivial backtrack): skip
        result, t = DFS(child, g + cost, threshold)
        if result == FOUND: return FOUND, t
        min_exceeded = min(min_exceeded, t)
    return NOT_FOUND, min_exceeded
```
**Watch out:** IDA* re-explores the same states repeatedly across iterations by design (that's the whole memory/time trade-off) — don't try to bolt a closed-set onto it the way `astar.py` does, or you defeat its purpose; the only pruning you want is the trivial "don't immediately undo the last move" check (compare against `node.prev`), reusing your existing `prev` pointer.
**Heuristic insight:** IDA* uses exactly the same `h` as regular A* and gives the same optimality guarantee (admissible `h` ⟹ optimal solution) — the only thing that changes is the memory/time trade-off, not solution quality.

### F2x. Bidirectional A*
**Change:** Search simultaneously forward from the start and backward from the goal; stop when the two frontiers meet.
**Touch:** `astar.py` (significant restructure), `node.py` (unchanged — moves are already symmetric/invertible for standard sliding puzzles)
**Algo:** Maintain two heaps and two closed sets (`closed_fwd`, `closed_bwd`); after popping from either side, check if the popped board is in the *other* side's closed set — if so, reconstruct by stitching the forward path (start→meeting point) and reversed backward path (meeting point→goal).
**Watch out:** the two searches need a shared, consistent termination condition — a common bug is stopping the instant *either* frontier touches the other's closed set, without checking that the combined cost is actually optimal (you generally need to keep going until the sum of both frontiers' minimum priorities exceeds the best solution found so far — same idea as bidirectional Dijkstra's stopping rule).
**Heuristic insight:** for the backward search, your heuristic must estimate distance *to the start board*, i.e. call `heuristic(board, start_board)` instead of `heuristic(board, goal_board)` — since Manhattan-style heuristics are symmetric (`h(a,b) == h(b,a)`) this is usually a drop-in swap, but confirm this symmetry holds for whatever heuristic you're using (it does for Manhattan/Hamming/Euclidean; verify it for anything custom).

### F3x. Anytime Weighted A*
**Change:** Within a fixed `time_limit`, keep searching and keep improving the incumbent solution, reporting the best one found so far when time runs out (rather than stopping at the very first goal found).
**Touch:** `astar.py`
**Algo:** Your existing `time_limit` machinery already exists — the change is: don't `break` on first `goal_node`; instead, record it as `best_solution` and continue searching with `weight` decreasing (see D5x) or with tightened pruning (`f > best_solution_cost` nodes get skipped), until `time_limit` expires.
**Watch out:** you must prune nodes whose `f ≥ best_solution_cost` once you have an incumbent, or the search wastes all remaining time re-exploring provably-worse branches — this pruning step is the entire point of "anytime" behavior and is easy to forget to add.
**Heuristic insight:** report both the incumbent's cost and (cost / heuristic-based lower bound at time of stopping) as a quality ratio if asked — this is the standard way anytime-search papers characterize "how far from optimal are we allowed to claim we are."

### F4x. Beam Search (Fixed Width)
**Change:** At each "layer" of the search, keep only the best `B` nodes by priority and discard the rest — trades optimality for speed/memory.
**Touch:** `astar.py`
**Algo:** Replace the single global heap with layer-by-layer processing: expand all nodes in the current layer, collect all children, sort by priority, keep only the top `B`, repeat.
**Watch out:** beam search is **not guaranteed to find any solution at all** (the true path might get pruned out of the beam) — always report explicitly when no solution was found within the beam, rather than assuming it's equivalent to "unsolvable."
**Heuristic insight:** beam search quality is highly sensitive to heuristic accuracy — a poor heuristic can prune the true optimal path out of the beam early; if asked to discuss trade-offs, note that a *more informed* (tighter) heuristic matters more for beam search than for standard A*, since standard A* is guaranteed correct regardless of how tight `h` is (as long as it's admissible), while beam search's success probability depends on `h`'s quality.

### F5x. k-Best (k Shortest) Solutions
**Change:** Return the `k` cheapest *distinct* solution paths, not just one.
**Touch:** `astar.py`
**Algo (simple, non-optimal-but-workable approach for exam time constraints):** Don't stop at the first goal pop — keep popping from the heap, and every time you pop a *goal* board (regardless of whether it's been "closed" before, since different paths can reach the goal board with different costs/paths), record it as a candidate solution; stop once you've collected `k` distinct-cost solutions or the heap empties.
**Watch out:** this requires **not** adding the goal board to the closed set the normal way (or the second-best path to the goal would be pruned before you ever see it) — you likely need a small carve-out: don't `continue` on closed-set hits *specifically for goal boards*, only for non-goal boards.
**Heuristic insight:** the k-best-paths problem is a classic extension of Dijkstra/A* (Eppstein's algorithm gives an efficient exact solution); the simplified approach above is correct but potentially slow since it doesn't use Eppstein's shortcut structure — fine for a timed assignment, worth noting as a simplification if asked to discuss complexity.

### F6x. Bounded-Suboptimal (ε-Admissible) Search
**Change:** Return a solution guaranteed to cost at most `(1+ε) × optimal`, computed faster than exact A*.
**Touch:** `astar.py` (or reuse D5x's fixed-weight approach)
**Algo:** This is just Weighted A* with a *fixed* weight `w = 1+ε` for the entire search (simpler than D5x's annealing) — `priority = g + w * h`.
**Watch out:** don't confuse "weight applied to h" with "epsilon applied to final answer" — the standard result is that Weighted A* with weight `w` guarantees solution cost `≤ w × optimal`, so if the problem specifies a target bound `(1+ε)`, set `weight = 1+ε` directly; no separate epsilon bookkeeping needed.
**Heuristic insight:** this is the one variant where you get to explicitly quote a theorem: "Weighted A* with `w ≥ 1` is guaranteed to return a solution of cost at most `w` times optimal, given an admissible base heuristic" — cite this if the problem asks you to justify why your bound holds.

---

## Quick-Reference Cheat Sheet

| Category | Files usually touched | Correctness risk |
|---|---|---|
| Cost/g(n) variants (A) | `node.py`, sometimes `astar.py`'s closed-set key | **High** if cost depends on hidden state beyond the board (fatigue, cooldown, direction) |
| Topology/movement variants (B) | `node.py` (`MOVES` + bound check) | Medium — mostly about correct bounds/modulo, not state-space correctness |
| Obstacle/special-cell (C) | `node.py` (guard), `heuristic.py` (skip values) | Medium-High if cells are dynamic/toggling (state-space correctness) |
| Heuristic-only (D) | `heuristic.py` | Low mechanically, high conceptually (admissibility proofs) |
| Goal-state (E) | `node.py::is_solved`, heuristic call sites | Low — mostly `min`-over-goals pattern |
| Search-algorithm (F) | `astar.py` | High — these are the most structurally different from your base code |

**Exam strategy:** skim the problem statement for which of the six groups it belongs to before writing any code — that immediately tells you which files to open first and which of the ten universal mistakes above is most likely to bite you.
