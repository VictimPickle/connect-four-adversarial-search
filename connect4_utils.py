from typing import List, Tuple, Optional, Callable, Dict, Any, Type
import math
import random
import time

from connect4_engine import (
    ROWS, COLS, EMPTY, RED, YELLOW, PLAYERS, TERMINAL_SCORE,
    ConnectFourState, Agent, RandomAgent, GreedyAgent, NoisyGreedyAgent,
    initial_board, legal_moves, get_drop_row, apply_move,
    get_winning_cells, get_winner, is_terminal,
    opponent, count_discs, play_game
)


def run_verification_suite(
    evaluate_fn: Callable[[List[List[int]], int], float],
    minimax_cls: Type[Agent],
    alphabeta_cls: Type[Agent],
    expectimax_cls: Type[Agent]
) -> None:
    b0 = initial_board()
    assert len(b0) == 6 and all(len(row) == 7 for row in b0)
    assert get_winner(b0) is None and not is_terminal(b0)
    assert legal_moves(b0) == [0, 1, 2, 3, 4, 5, 6]
    print("[PASS] 1. Initial board state and legal moves.")

    b1 = apply_move(b0, 3, RED)
    b2 = apply_move(b1, 3, YELLOW)
    assert b0[5][3] == EMPTY
    assert b1[5][3] == RED and b2[4][3] == YELLOW
    print("[PASS] 2. Gravity transition and board immutability.")

    b_col = initial_board()
    for i in range(ROWS):
        b_col = apply_move(b_col, 2, RED if i % 2 == 0 else YELLOW)
    assert 2 not in legal_moves(b_col)
    print("[PASS] 3. Full column rejection.")

    b_h = initial_board()
    for c in (1, 2, 3, 4):
        b_h = apply_move(b_h, c, RED)
    assert get_winner(b_h) == RED and is_terminal(b_h)
    print("[PASS] 4. Win detection and terminal states.")

    b_win3 = initial_board()
    for c in (0, 1, 2):
        b_win3 = apply_move(b_win3, c, RED)

    try:
        s_red = evaluate_fn(b_win3, RED)
        s_yel = evaluate_fn(b_win3, YELLOW)
        assert s_red > s_yel, "evaluate(b_win3, RED) must exceed evaluate(b_win3, YELLOW)"
        assert evaluate_fn(b_h, RED) >= TERMINAL_SCORE and evaluate_fn(b_h, YELLOW) <= -TERMINAL_SCORE
        print("[PASS] 5. Heuristic evaluation symmetry and terminal dominance.")

        mm = minimax_cls(depth=3)
        ab = alphabeta_cls(depth=3)
        ex = expectimax_cls(depth=3, epsilon=0.2)
        for agent in (mm, ab, ex):
            assert agent.action(ConnectFourState.from_board(b_win3, RED)) == 3
        print("[PASS] 6. Tactical 1-ply win selection across all agents.")

        b_mid = initial_board()
        for col, p in [(3, RED), (3, YELLOW), (2, RED), (4, YELLOW), (2, RED), (1, YELLOW)]:
            b_mid = apply_move(b_mid, col, p)
        st_mid = ConnectFourState.from_board(b_mid, RED)
        for d in (2, 3, 4):
            mm_d = minimax_cls(depth=d)
            ab_d = alphabeta_cls(depth=d)
            _, val_mm = mm_d.evaluate_root(st_mid)
            _, val_ab = ab_d.evaluate_root(st_mid)
            assert math.isclose(val_mm, val_ab, rel_tol=1e-9), f"Depth {d}: {val_mm} != {val_ab}"
            assert ab_d.nodes < mm_d.nodes, f"Expected AlphaBeta ({ab_d.nodes}) < Minimax ({mm_d.nodes})"
        print("[PASS] 7. Minimax and Alpha-Beta value equivalence and node pruning.")

        ex_zero = expectimax_cls(depth=3, epsilon=0.0)
        mm_three = minimax_cls(depth=3)
        assert math.isclose(ex_zero.evaluate_root(st_mid)[1], mm_three.evaluate_root(st_mid)[1], rel_tol=1e-9)
        winner_res, hist = play_game(alphabeta_cls(depth=2), GreedyAgent(), seed=7, verbose=False)
        assert winner_res in (RED, YELLOW, 0) and 7 <= len(hist) <= 42
        print("[PASS] 8. Expectimax(epsilon=0) equivalence and full game loop.")
        print("-" * 55)
        print("All verification checks passed.")
    except NotImplementedError as todo_err:
        print(f"[PENDING] {todo_err}")


def run_match_series(
    agent_a_factory: Callable[[], Agent],
    agent_b_factory: Callable[[], Agent],
    num_games: int = 6,
    base_seed: int = 100
) -> Dict[str, Any]:
    a_wins, b_wins, draws = 0, 0, 0
    a_move_nodes: List[int] = []
    b_move_nodes: List[int] = []
    a_game_nodes: List[int] = []
    b_game_nodes: List[int] = []
    a_move_times_ms: List[float] = []
    b_move_times_ms: List[float] = []

    series_t0 = time.perf_counter()
    sample_a = agent_a_factory()
    sample_b = agent_b_factory()

    for g in range(num_games):
        random.seed(base_seed + g)
        agent_a = agent_a_factory()
        agent_b = agent_b_factory()
        a_is_red = (g % 2 == 0)

        board = initial_board()
        state = ConnectFourState.from_board(board, RED)
        a_nodes_this_game = 0
        b_nodes_this_game = 0

        while not is_terminal(state.board):
            is_a_turn = (state.player == RED and a_is_red) or (state.player == YELLOW and not a_is_red)
            active_agent = agent_a if is_a_turn else agent_b

            t0 = time.perf_counter()
            col = active_agent.action(state)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if is_a_turn:
                a_move_nodes.append(active_agent.nodes)
                a_nodes_this_game += active_agent.nodes
                a_move_times_ms.append(dt_ms)
            else:
                b_move_nodes.append(active_agent.nodes)
                b_nodes_this_game += active_agent.nodes
                b_move_times_ms.append(dt_ms)

            board = apply_move(state.board, col, state.player)
            state = ConnectFourState.from_board(board, opponent(state.player))

        a_game_nodes.append(a_nodes_this_game)
        b_game_nodes.append(b_nodes_this_game)

        winner = get_winner(state.board)
        if winner is None:
            draws += 1
        elif (winner == RED and a_is_red) or (winner == YELLOW and not a_is_red):
            a_wins += 1
        else:
            b_wins += 1

    total_time_s = time.perf_counter() - series_t0
    return {
        "matchup": f"{sample_a.name} vs {sample_b.name}",
        "games": num_games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_rate": 100.0 * a_wins / max(1, num_games),
        "a_nodes_per_move": sum(a_move_nodes) / max(1, len(a_move_nodes)),
        "b_nodes_per_move": sum(b_move_nodes) / max(1, len(b_move_nodes)),
        "a_nodes_per_game": sum(a_game_nodes) / max(1, len(a_game_nodes)),
        "b_nodes_per_game": sum(b_game_nodes) / max(1, len(b_game_nodes)),
        "a_move_ms": sum(a_move_times_ms) / max(1, len(a_move_times_ms)),
        "b_move_ms": sum(b_move_times_ms) / max(1, len(b_move_times_ms)),
        "total_time_s": total_time_s,
    }


def print_series_table(results: List[Dict[str, Any]], title: str) -> None:
    print(f"=== {title} ===")
    header = (
        f"{'Matchup':<42} | {'Games':>5} | {'A Wins':>6} | {'B Wins':>6} | "
        f"{'Draws':>5} | {'A Win %':>7} | {'A Nodes/Move':>12} | {'A Nodes/Game':>12} | {'A Move (ms)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['matchup']:<42} | {r['games']:>5d} | {r['a_wins']:>6d} | {r['b_wins']:>6d} | "
            f"{r['draws']:>5d} | {r['a_win_rate']:>6.1f}% | {r['a_nodes_per_move']:>12.1f} | "
            f"{r['a_nodes_per_game']:>12.1f} | {r['a_move_ms']:>11.2f}"
        )
    print()


def run_all_benchmarks(
    minimax_cls: Type[Agent],
    alphabeta_cls: Type[Agent],
    expectimax_cls: Type[Agent]
) -> None:
    def noisy_greedy() -> NoisyGreedyAgent:
        return NoisyGreedyAgent(0.25, seed=random.getrandbits(64))

    baseline_exp = [
        run_match_series(GreedyAgent, lambda: RandomAgent(seed=random.getrandbits(64)), num_games=20, base_seed=10)
    ]
    print_series_table(baseline_exp, "Baseline Matchup: Greedy vs Random")

    try:
        search_experiments = [
            run_match_series(lambda: minimax_cls(depth=2), lambda: GreedyAgent(), num_games=6, base_seed=20),
            run_match_series(lambda: minimax_cls(depth=3), lambda: GreedyAgent(), num_games=6, base_seed=30),
            run_match_series(lambda: minimax_cls(depth=4), lambda: GreedyAgent(), num_games=6, base_seed=40),
            run_match_series(lambda: alphabeta_cls(depth=2), lambda: GreedyAgent(), num_games=6, base_seed=20),
            run_match_series(lambda: alphabeta_cls(depth=3), lambda: GreedyAgent(), num_games=6, base_seed=30),
            run_match_series(lambda: alphabeta_cls(depth=4), lambda: GreedyAgent(), num_games=6, base_seed=40),
            run_match_series(lambda: alphabeta_cls(depth=4), lambda: minimax_cls(depth=3), num_games=4, base_seed=50),
            run_match_series(lambda: expectimax_cls(depth=3, epsilon=0.00), noisy_greedy, num_games=8, base_seed=70),
            run_match_series(lambda: expectimax_cls(depth=3, epsilon=0.20), noisy_greedy, num_games=8, base_seed=70),
            run_match_series(lambda: expectimax_cls(depth=3, epsilon=0.45), noisy_greedy, num_games=8, base_seed=70),
        ]
        print_series_table(search_experiments, "Search Agent Benchmark Results")
    except NotImplementedError as err:
        print(f"Benchmark paused until TODOs are completed: {err}")


def launch_gui(
    minimax_cls: Optional[Type[Agent]] = None,
    alphabeta_cls: Optional[Type[Agent]] = None,
    expectimax_cls: Optional[Type[Agent]] = None
) -> None:
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError:
        print("ipywidgets is not installed. Run `pip install ipywidgets` to use the interactive board.")
        return

    class ConnectFourGUI:
        def __init__(self) -> None:
            self.board: List[List[int]] = initial_board()
            self.current_player: int = RED
            self.human_color: int = RED
            self.game_active: bool = True
            self.is_processing: bool = False
            self.last_move: Optional[Tuple[int, int]] = None
            self.winning_cells: List[Tuple[int, int]] = []
            self.status_message: str = "Select a column (1-7) to drop a disc."
            self.last_ai_time_ms: float = 0.0
            self.last_ai_nodes: int = 0
            self.game_ai_nodes: int = 0
            self.stats: Dict[str, int] = {"human_wins": 0, "ai_wins": 0, "draws": 0}
            self._build_widgets()
            self.start_new_game()

        def _build_widgets(self) -> None:
            agent_options = [("Greedy Baseline", "greedy"), ("Random Baseline", "random")]
            for label, kind, agent_cls in (
                ("Minimax", "minimax", minimax_cls),
                ("Alpha-Beta Pruning", "alphabeta", alphabeta_cls),
                ("Expectimax", "expectimax", expectimax_cls),
            ):
                if agent_cls is not None:
                    agent_options.append((label, kind))
            self.agent_dropdown = widgets.Dropdown(
                options=agent_options,
                value="greedy",
                description="AI Agent:",
                style={"description_width": "80px"},
                layout=widgets.Layout(width="260px")
            )
            self.color_dropdown = widgets.Dropdown(
                options=[("Red (1st)", RED), ("Yellow (2nd)", YELLOW)],
                value=RED,
                description="Player:",
                style={"description_width": "60px"},
                layout=widgets.Layout(width="200px")
            )
            self.depth_slider = widgets.IntSlider(
                value=4, min=1, max=6, step=1, description="Depth:",
                style={"description_width": "60px"}, layout=widgets.Layout(width="210px")
            )
            self.eps_slider = widgets.FloatSlider(
                value=0.20, min=0.0, max=0.50, step=0.05, readout_format=".2f",
                description="Epsilon:", style={"description_width": "65px"},
                layout=widgets.Layout(width="220px")
            )
            self.new_game_btn = widgets.Button(
                description="New Game", button_style="primary",
                layout=widgets.Layout(width="110px", height="34px")
            )
            self.new_game_btn.on_click(lambda _: self.start_new_game())

            # Automatically start a new game when settings change
            self.color_dropdown.observe(lambda _: self.start_new_game(), names="value")
            self.agent_dropdown.observe(lambda _: self.start_new_game(), names="value")
            self.depth_slider.observe(lambda _: self.start_new_game(), names="value")
            self.eps_slider.observe(lambda _: self.start_new_game(), names="value")

            self.col_buttons: List[widgets.Button] = []
            for c in range(COLS):
                btn = widgets.Button(
                    description=f"Col {c + 1}", button_style="info",
                    layout=widgets.Layout(width="60px", height="34px", margin="0 3px")
                )
                btn.on_click(lambda _, col=c: self.on_column_clicked(col))
                self.col_buttons.append(btn)

            self.status_html = widgets.HTML()
            self.board_html = widgets.HTML()
            self.telemetry_html = widgets.HTML()

            row1 = widgets.HBox([self.agent_dropdown, self.color_dropdown, self.new_game_btn])
            row2 = widgets.HBox([self.depth_slider, self.eps_slider])
            col_bar = widgets.HBox(self.col_buttons, layout=widgets.Layout(margin="8px 0 2px 10px"))
            self.container = widgets.VBox([row1, row2, self.status_html, col_bar, self.board_html, self.telemetry_html])

        def _instantiate_agent(self) -> Agent:
            kind = self.agent_dropdown.value
            d = int(self.depth_slider.value)
            eps = float(self.eps_slider.value)
            if kind == "random":
                return RandomAgent()
            if kind == "greedy":
                return GreedyAgent()
            if kind == "minimax" and minimax_cls is not None:
                return minimax_cls(depth=d)
            if kind == "alphabeta" and alphabeta_cls is not None:
                return alphabeta_cls(depth=d)
            if kind == "expectimax" and expectimax_cls is not None:
                return expectimax_cls(depth=d, epsilon=eps)
            raise NotImplementedError(f"Agent '{kind}' is not provided.")

        def start_new_game(self) -> None:
            self.board = initial_board()
            self.current_player = RED
            self.human_color = int(self.color_dropdown.value)
            self.game_active = True
            self.is_processing = False
            self.last_move = None
            self.winning_cells = []
            self.last_ai_time_ms = 0.0
            self.last_ai_nodes = 0
            self.game_ai_nodes = 0
            self.agent = self._instantiate_agent()
            self.status_message = f"Playing against {self.agent.name}."
            if self.current_player != self.human_color:
                self._trigger_ai_move()
            self._refresh_ui()

        def on_column_clicked(self, col: int) -> None:
            if not self.game_active or self.is_processing or self.current_player != self.human_color:
                return
            if col not in legal_moves(self.board):
                return
            self.is_processing = True
            try:
                row = get_drop_row(self.board, col)
                assert row is not None
                self.board = apply_move(self.board, col, self.human_color)
                self.last_move = (row, col)
                self.current_player = opponent(self.current_player)
                if is_terminal(self.board):
                    self._handle_game_over()
                    return
                self._refresh_ui()
                self._trigger_ai_move()
            finally:
                self.is_processing = False
                self._refresh_ui()

        def _trigger_ai_move(self) -> None:
            if not self.game_active:
                return
            state = ConnectFourState.from_board(self.board, self.current_player)
            t0 = time.perf_counter()
            try:
                ai_col = self.agent.action(state)
            except NotImplementedError as exc:
                self.game_active = False
                self.status_message = f"Agent not implemented: {exc}"
                self._refresh_ui()
                return
            dt_ms = (time.perf_counter() - t0) * 1000.0
            row = get_drop_row(self.board, ai_col)
            assert row is not None
            self.board = apply_move(self.board, ai_col, self.current_player)
            self.last_move = (row, ai_col)
            self.last_ai_time_ms = dt_ms
            self.last_ai_nodes = getattr(self.agent, "nodes", 0)
            self.game_ai_nodes += self.last_ai_nodes
            self.current_player = opponent(self.current_player)
            self.status_message = f"AI ({self.agent.name}) played Col {ai_col + 1} ({dt_ms:.1f} ms, {self.last_ai_nodes:,} nodes)."
            if is_terminal(self.board):
                self._handle_game_over()
            else:
                self._refresh_ui()

        def _handle_game_over(self) -> None:
            self.game_active = False
            win_info = get_winning_cells(self.board)
            if win_info is not None:
                winner, cells = win_info
                self.winning_cells = cells
                if winner == self.human_color:
                    self.stats["human_wins"] += 1
                    self.status_message = f"Game Over: You ({PLAYERS[winner]}) won."
                else:
                    self.stats["ai_wins"] += 1
                    self.status_message = f"Game Over: {self.agent.name} ({PLAYERS[winner]}) won."
            else:
                self.winning_cells = []
                self.stats["draws"] += 1
                self.status_message = "Game Over: Draw."
            self._refresh_ui()

        def _refresh_ui(self) -> None:
            legal = set(legal_moves(self.board)) if self.game_active else set()
            human_turn = self.game_active and (self.current_player == self.human_color) and not self.is_processing
            for c, btn in enumerate(self.col_buttons):
                btn.disabled = not (human_turn and c in legal)

            r_cnt, y_cnt, e_cnt = count_discs(self.board)
            self.status_html.value = (
                f"<div style='font-family:sans-serif;padding:8px 12px;background:#f8fafc;border:1px solid #cbd5e1;"
                f"border-radius:4px;max-width:480px;font-size:13px;'>"
                f"<b>Status:</b> {self.status_message} (Red: {r_cnt}, Yellow: {y_cnt}, Empty: {e_cnt})</div>"
            )

            win_set = set(self.winning_cells)
            rows_html = []
            for r in range(ROWS):
                cells_html = []
                for c in range(COLS):
                    val = self.board[r][c]
                    bg = "#d32f2f" if val == RED else "#fbc02d" if val == YELLOW else "#1e293b"
                    border = "3px solid #00e676" if (r, c) in win_set else "2px solid #0d47a1"
                    cells_html.append(
                        f'<div style="width:48px;height:48px;border-radius:50%;margin:4px;'
                        f'background:{bg};border:{border};box-sizing:border-box;"></div>'
                    )
                rows_html.append('<div style="display:flex;flex-direction:row;">' + "".join(cells_html) + '</div>')

            self.board_html.value = (
                '<div style="display:inline-block;background:#1565c0;padding:10px;border-radius:8px;">'
                + "".join(rows_html) + '</div>'
            )
            self.telemetry_html.value = (
                f"<div style='font-family:sans-serif;font-size:12px;margin-top:6px;color:#334155;'>"
                f"Last Move: {self.last_ai_time_ms:.1f} ms ({self.last_ai_nodes:,} nodes) | "
                f"Score: You {self.stats['human_wins']} - AI {self.stats['ai_wins']} - Draw {self.stats['draws']}</div>"
            )

    gui = ConnectFourGUI()
    display(gui.container)
