def default_goal_board(k: int) -> list:
    goal = [[r * k + c + 1 for c in range(k)] for r in range(k)]
    goal[k - 1][k - 1] = 0
    return goal

def build_goal_board(k: int) -> list:
    goal = [[r * k + c + 1 for c in range(k)] for r in range(k)]
    goal[k - 1][k - 2] = 0
    goal[k - 1][k - 1] = 0
    return goal

def goal_pos(goal_board: list, val: int) -> tuple:
    for r, row in enumerate(goal_board):
        for c, cell in enumerate(row):
            if cell == val:
                return r, c
    return (-1, -1)


def build_goal_lookup(goal_board: list) -> dict:
    return {val: (r, c) for r, row in enumerate(goal_board) for c, val in enumerate(row)}


def hamming(board: list, goal_board: list) -> int:
    lookup = build_goal_lookup(goal_board)
    count = 0
    for (ridx, row) in enumerate(board):
        for (cidx, val) in enumerate(row):
            if val == 0:
                continue
            if lookup[val] != (ridx, cidx):
                count += 1

    return count


def manhattan(board: list, goal_board: list) -> int:
    lookup = build_goal_lookup(goal_board)
    sum_ = 0
    for (ridx, row) in enumerate(board):
        for (cidx, val) in enumerate(row):
            if val == 0:
                continue
            goalrow, goalcol = lookup[val]
            sum_ += abs(goalrow - ridx) + abs(goalcol - cidx)
    return sum_


def euclidean(board: list, goal_board: list) -> int:
    lookup = build_goal_lookup(goal_board)
    sum_ = 0
    for (ridx, row) in enumerate(board):
        for (cidx, val) in enumerate(row):
            if(val == 0): continue
            goalrow, goalcol = lookup[val]
            sum_ += (abs(goalrow - ridx)**2 + abs(goalcol - cidx)**2) ** 0.5
    return sum_

def linear_conflict(board: list, goal_board: list) -> int:
    lookup = build_goal_lookup(goal_board)
    conflicts = 0
    for (ridx, row) in enumerate(board):
        for (i, ival) in enumerate(row):
            if(ival == 0): continue
            igoalrow, igoalcol = lookup[ival]
            for j in range(i + 1, len(row)):
                jval = row[j]
                if(jval == 0): continue
                jgoalrow, jgoalcol = lookup[jval]

                if(igoalrow == ridx and jgoalrow == ridx):
                    if jgoalcol < igoalcol:
                        conflicts += 1

    transposed_board = list(map(list, zip(*board)))

    for (cidx, col) in enumerate(transposed_board):
        for (i, ival) in enumerate(col):
            if(ival == 0): continue
            igoalrow, igoalcol = lookup[ival]
            for j in range(i + 1, len(col)):
                jval = col[j]
                if(jval == 0): continue
                jgoalrow, jgoalcol = lookup[jval]

                if(igoalcol == cidx and jgoalcol == cidx):
                    if jgoalrow < igoalrow:
                        conflicts += 1

    return manhattan(board, goal_board) + 2 * (conflicts)


def lis_length(line: list) -> int:
    n = len(line)
    if n == 0:
        return 0
    lis = [1 for i in range(n)]

    for i in range(n):
        for prev in range(i):
            if line[i] > line[prev]:
                lis[i] = max(lis[i], lis[prev] + 1)

    return max(lis)

def line_removal_lists(board: list, goal_board: list) -> tuple:
    k = len(board[0])
    lookup = build_goal_lookup(goal_board)

    row_removal = [0 for _ in range(k)]
    col_removal = [0 for _ in range(k)]
    for r, row in enumerate(board):
        seq = []
        for val in row:
            if (val == 0): continue
            goal_row, _ = lookup[val]
            if goal_row == r:
                seq.append(val)

        row_removal[r] = len(seq) - lis_length(seq)

    transposed_board = list(map(list, zip(*board)))

    for c, col in enumerate(transposed_board):
        seq = []
        for val in col:
            if (val == 0): continue
            _, goal_col = lookup[val]
            if goal_col == c:
                seq.append(val)

        col_removal[c] = len(seq) - lis_length(seq)

    return (row_removal, col_removal)

def custom_heuristic(board: list, goal_board: list) -> int:
    k = len(board[0])

    manhattan_dist = manhattan(board, goal_board)
    if manhattan_dist == 0:
        return 0

    row_removal, col_removal = line_removal_lists(board, goal_board)

    h_base = manhattan_dist + 2 * (sum(row_removal) + sum(col_removal))

    corner_bonus = compute_corner_bonus(board, k, row_removal, col_removal, goal_board)

    last_move_bonus = compute_last_move_bonus(board, k, row_removal, col_removal, goal_board)

    return max(h_base + corner_bonus, h_base + last_move_bonus)


def find_pos(board: list, val: int, k: int) -> tuple | None:
    for r in range(k):
        for c in range(k):
            if board[r][c] == val:
                return r, c
    return None

def compute_last_move_bonus(board: list, k: int, row_removal: list, col_removal: list, goal_board: list) -> int:
    br, bc = goal_pos(goal_board, 0)  
    horiz_neighbour = goal_board[br][bc - 1]  # tile that belongs just left of blank in the goal
    vert_neighbour = goal_board[br - 1][bc]   # tile that belongs just above blank in the goal
    _, c1 = find_pos(board, horiz_neighbour, k)
    r2, _ = find_pos(board, vert_neighbour, k)

    # does at least one of the two candidate tiles have blank's goal cell inside its bounding box??
    if c1 == bc or r2 == br:
        return 0

    # skip if the tile's own-line conflict is already charging for its detour
    if c1 == goal_pos(goal_board, horiz_neighbour)[1] and col_removal[c1] > 0:
        return 0
    if r2 == goal_pos(goal_board, vert_neighbour)[0] and row_removal[r2] > 0:
        return 0

    return 2

def compute_corner_bonus(board: list, k: int, row_removal: list, col_removal: list, goal_board: list) -> int:
    corners = [[0, 0], [0, k - 1], [k - 1, 0]]
    corner_bonus = 0
    for corner in corners:
        r, c = corner
        occupant = board[r][c]
        if ((r, c) != goal_pos(goal_board, occupant)):
            neighbour_row = r + 1 if (r == 0) else (r - 1)
            neighbour_col = c + 1 if (c == 0) else (c - 1)

            vert_neighbour = board[neighbour_row][c]
            horiz_neighbour = board[r][neighbour_col]

            vert_neighbour_goal_row, vert_neighbour_goal_col = goal_pos(goal_board, vert_neighbour)
            horiz_neighbour_goal_row, horiz_neighbour_goal_col = goal_pos(goal_board, horiz_neighbour)

            # checking if neighbour is both (in the correct line) AND (the line has no conflict)
            vert_ok = (vert_neighbour_goal_row == neighbour_row
                      and vert_neighbour_goal_col == c) and (col_removal[c] == 0)

            horiz_ok = (horiz_neighbour_goal_row == r
                        and horiz_neighbour_goal_col == neighbour_col) and (row_removal[r] == 0)

            if vert_ok and horiz_ok:
                corner_bonus += 2

    return corner_bonus


HEURISTICS = {
    "hamming": hamming,
    "manhattan": manhattan,
    "euclidean": euclidean,
    "linear_conflict": linear_conflict,
    "custom": custom_heuristic,
}
