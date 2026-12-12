# Connect Four Adversarial Search

A Python teaching project for implementing and comparing several adversarial search algorithms on the same game engine. The student notebook covers heuristic evaluation, depth-limited minimax, alpha-beta pruning, and expectimax against an imperfect opponent.

## Run the assignment

Use Python 3.10 or later. From the repository directory, run:

```sh
python -m pip install notebook ipywidgets
python -m notebook connect4_student.ipynb
```

Work through Parts 1–4 in `connect4_student.ipynb`. Run the verification cell as you go. The starter passes the four engine checks and reports pending work when it reaches an unfinished stub. Once the implementations are complete, the notebook can launch an interactive board and benchmark the agents.

Open [`connect4_solution.ipynb`](connect4_solution.ipynb) for the worked answers to all four parts. Run its verification cell to check the reference implementation.

## Minimax and alpha-beta benchmark

The table uses the instructor solution on a fixed midgame position. Red moves first, the zero-indexed columns are `3, 3, 2, 4, 2, 5`, and Red is next to play. Each time is the median of 10 runs after one warm-up, measured with Python 3.10.1 on Windows. Times vary by machine. The two agents returned the same score at each depth.

| Search depth | Minimax nodes | Alpha-beta nodes | Minimax median (ms) | Alpha-beta median (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 56 | 35 | 10.592 | 6.599 |
| 3 | 399 | 158 | 69.960 | 21.071 |
| 4 | 2,674 | 445 | 468.291 | 62.166 |

<details>
<summary>Reproduce the benchmark</summary>

Run Parts 1–3 of the instructor notebook, then paste this code into a new notebook cell. You can also use your completed student notebook. Counts depend on the implementation and move ordering.

```python
from statistics import median
from time import perf_counter

board = initial_board()
player = RED
for column in (3, 3, 2, 4, 2, 5):
    board = apply_move(board, column, player)
    player = opponent(player)
state = ConnectFourState.from_board(board, player)

rows = []
for depth in (2, 3, 4):
    for agent_type in (MinimaxAgent, AlphaBetaAgent):
        timings = []
        for _ in range(11):
            agent = agent_type(depth=depth)
            start = perf_counter()
            _, value = agent.evaluate_root(state)
            timings.append((perf_counter() - start) * 1000)
        rows.append((depth, agent_type.__name__, value, agent.nodes, median(timings[1:])))

for depth, agent, score, nodes, median_ms in rows:
    print(f"{depth} {agent}: score={score}, nodes={nodes}, median={median_ms:.3f} ms")
```

</details>

## Course materials

- `connect4_engine.py` supplies the board rules, terminal checks, and baseline agents.
- `connect4_utils.py` supplies the verification suite, match benchmarks, and optional notebook GUI.
- `connect4_student.ipynb` provides the assignment and marks student implementation work in Parts 1–4.
- `connect4_solution.ipynb` provides the instructor implementations and uses the same verification suite.

If you share your completed work, identify the sections you implemented and credit the supplied course materials.
