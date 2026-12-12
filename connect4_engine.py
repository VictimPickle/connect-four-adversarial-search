from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import math
import random

ROWS = 6
COLS = 7
WIN_LENGTH = 4

EMPTY = 0
RED = 1
YELLOW = -1

PLAYERS: Dict[int, str] = {RED: "RED", YELLOW: "YELLOW"}
WIN_DIRS: List[Tuple[int, int]] = [(0, 1), (1, 0), (1, 1), (-1, 1)]
TERMINAL_SCORE = 100000.0


@dataclass(frozen=True)
class ConnectFourState:
    board: Tuple[Tuple[int, ...], ...]
    player: int

    @staticmethod
    def from_board(board: List[List[int]], player: int = RED) -> "ConnectFourState":
        return ConnectFourState(tuple(tuple(row) for row in board), player)

    def to_board(self) -> List[List[int]]:
        return [list(row) for row in self.board]


def opponent(player: int) -> int:
    return -player


def initial_board() -> List[List[int]]:
    return [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]


def copy_board(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> List[List[int]]:
    return [list(row) for row in board]


def legal_moves(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> List[int]:
    return [c for c in range(COLS) if board[0][c] == EMPTY]


def get_drop_row(board: List[List[int]] | Tuple[Tuple[int, ...], ...], column: int) -> Optional[int]:
    if not (0 <= column < COLS):
        return None
    for r in range(ROWS - 1, -1, -1):
        if board[r][column] == EMPTY:
            return r
    return None


def apply_move(board: List[List[int]] | Tuple[Tuple[int, ...], ...], column: int, player: int) -> List[List[int]]:
    row = get_drop_row(board, column)
    if row is None:
        raise ValueError(f"Illegal column {column}.")
    new_board = copy_board(board)
    new_board[row][column] = player
    return new_board


def get_winning_cells(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> Optional[Tuple[int, List[Tuple[int, int]]]]:
    for r in range(ROWS):
        for c in range(COLS):
            p = board[r][c]
            if p == EMPTY:
                continue
            for dr, dc in WIN_DIRS:
                end_r = r + (WIN_LENGTH - 1) * dr
                end_c = c + (WIN_LENGTH - 1) * dc
                if 0 <= end_r < ROWS and 0 <= end_c < COLS:
                    if all(board[r + k * dr][c + k * dc] == p for k in range(1, WIN_LENGTH)):
                        cells = [(r + k * dr, c + k * dc) for k in range(WIN_LENGTH)]
                        return p, cells
    return None


def get_winner(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> Optional[int]:
    res = get_winning_cells(board)
    return res[0] if res is not None else None


def is_full(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> bool:
    return all(board[0][c] != EMPTY for c in range(COLS))


def is_terminal(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> bool:
    return get_winner(board) is not None or is_full(board)


def utility(board: List[List[int]] | Tuple[Tuple[int, ...], ...], perspective: int, depth: int = 0) -> float:
    winner = get_winner(board)
    if winner is None:
        return 0.0
    if winner == perspective:
        return TERMINAL_SCORE + float(depth)
    return -(TERMINAL_SCORE + float(depth))


def count_discs(board: List[List[int]] | Tuple[Tuple[int, ...], ...]) -> Tuple[int, int, int]:
    r_cnt = sum(cell == RED for row in board for cell in row)
    y_cnt = sum(cell == YELLOW for row in board for cell in row)
    e_cnt = ROWS * COLS - r_cnt - y_cnt
    return r_cnt, y_cnt, e_cnt


def print_board(board: List[List[int]] | Tuple[Tuple[int, ...], ...], last_col: Optional[int] = None) -> None:
    print("  Cols:  " + "  ".join(str(c) for c in range(COLS)))
    print("       +" + "---" * COLS + "+")
    for r in range(ROWS):
        symbols = ["R" if board[r][c] == RED else "Y" if board[r][c] == YELLOW else "." for c in range(COLS)]
        print(f"  Row {r}| " + "  ".join(symbols) + " |")
    print("       +" + "---" * COLS + "+")
    r_cnt, y_cnt, e_cnt = count_discs(board)
    last_str = f" | Last Col: {last_col}" if last_col is not None else ""
    print(f"  [R: {r_cnt} | Y: {y_cnt} | Empty: {e_cnt}{last_str}]\n")


class Agent:
    name: str = "Agent"

    def __init__(self) -> None:
        self.nodes: int = 0
        self.total_nodes: int = 0

    def reset_stats(self) -> None:
        self.nodes = 0
        self.total_nodes = 0

    def action(self, state: ConnectFourState) -> int:
        raise NotImplementedError


class RandomAgent(Agent):
    def __init__(self, seed: Optional[int] = None) -> None:
        super().__init__()
        self.name = "Random"
        self._rng = random.Random(seed)

    def action(self, state: ConnectFourState) -> int:
        self.nodes = 1
        self.total_nodes += 1
        return self._rng.choice(legal_moves(state.board))


class GreedyAgent(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.name = "Greedy"

    def _local_score(self, board: List[List[int]], col: int, player: int) -> float:
        next_b = apply_move(board, col, player)
        opp = opponent(player)
        for opp_col in legal_moves(next_b):
            if get_winner(apply_move(next_b, opp_col, opp)) == opp:
                return -5000.0

        center_bonus = (3 - abs(3 - col)) * 4.0
        r = get_drop_row(board, col)
        assert r is not None
        alignment_bonus = 0.0
        for dr, dc in WIN_DIRS:
            count = 1
            for sign in (1, -1):
                step = 1
                while step < WIN_LENGTH:
                    nr, nc = r + sign * step * dr, col + sign * step * dc
                    if 0 <= nr < ROWS and 0 <= nc < COLS and next_b[nr][nc] == player:
                        count += 1
                        step += 1
                    else:
                        break
            if count >= 3:
                alignment_bonus += 25.0
            elif count == 2:
                alignment_bonus += 6.0
        return center_bonus + alignment_bonus

    def action(self, state: ConnectFourState) -> int:
        board = state.to_board()
        player = state.player
        opp = opponent(player)
        moves = legal_moves(board)

        self.nodes = 0
        for col in moves:
            self.nodes += 1
            if get_winner(apply_move(board, col, player)) == player:
                self.total_nodes += self.nodes
                return col
        for col in moves:
            self.nodes += 1
            if get_winner(apply_move(board, col, opp)) == opp:
                self.total_nodes += self.nodes
                return col

        best_col = moves[0]
        best_score = -math.inf
        for col in moves:
            self.nodes += 1
            score = self._local_score(board, col, player)
            if score > best_score:
                best_score = score
                best_col = col
        self.total_nodes += self.nodes
        return best_col


class NoisyGreedyAgent(Agent):
    def __init__(self, blunder_prob: float = 0.25, seed: int = 99) -> None:
        super().__init__()
        self.blunder_prob = blunder_prob
        self.greedy = GreedyAgent()
        self.rng = random.Random(seed)
        self.name = f"NoisyGreedy(p={blunder_prob:.2f})"

    def action(self, state: ConnectFourState) -> int:
        if self.rng.random() < self.blunder_prob:
            move = self.rng.choice(legal_moves(state.board))
            self.nodes = 1
        else:
            move = self.greedy.action(state)
            self.nodes = self.greedy.nodes
        self.total_nodes += self.nodes
        return move


def play_game(
    red_agent: Agent,
    yellow_agent: Agent,
    seed: Optional[int] = None,
    verbose: bool = False
) -> Tuple[int, List[Tuple[int, int]]]:
    if seed is not None:
        random.seed(seed)
    red_agent.reset_stats()
    yellow_agent.reset_stats()

    board = initial_board()
    state = ConnectFourState.from_board(board, RED)
    history: List[Tuple[int, int]] = []

    if verbose:
        print_board(board)

    while not is_terminal(state.board):
        current_agent = red_agent if state.player == RED else yellow_agent
        move = current_agent.action(state)
        next_board = apply_move(state.board, move, state.player)
        history.append((state.player, move))
        if verbose:
            print(f"{PLAYERS[state.player]} ({current_agent.name}) -> Column {move}")
            print_board(next_board, last_col=move)
        state = ConnectFourState.from_board(next_board, opponent(state.player))

    winner = get_winner(state.board)
    result = winner if winner is not None else 0
    if verbose:
        print("Draw." if result == 0 else f"Winner: {PLAYERS[result]}")
    return result, history
