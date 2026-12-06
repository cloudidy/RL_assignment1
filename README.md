# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Run commands from the repository root, where all three Python files are located. No market data, notebook or previous task output is needed. The scripts generate their figures in the current directory. Tested with CPython 3.14.7, NumPy 2.5.3 and Matplotlib 3.11.2.

## Set up

On macOS or Linux with Python 3.14 installed:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.3 matplotlib==3.11.2
```

On Windows use `py -3.14 -m venv .venv` and activate with `.venv\Scripts\activate.bat` in Command Prompt. Then run the same pip and task commands.

## Reproduce each task independently

Keep `task1.py`, `task2.py` and `task3.py` together: Tasks 2 and 3 import shared functions from the other files. You can run any task first; importing a file does not execute its training, print its results or generate its figure. No pre-generated PDFs are required.

| Command | Output | Check against the report |
|---|---|---|
| `python task1.py` | Figure 1, `value_iteration.pdf` | 251 synchronous sweeps, value 7.2937978709 at wealth 14, portfolio A |
| `python task2.py` | Figure 2, `policy_iteration.pdf`, and Table 1 data on stdout | Values 5.998954, 6.661411, 7.293798. The three printed action strings are AAAAAAA, BBAAAAA, BAAAAAA, ordered by wealth 10 through 16. |
| `python task3.py` | Figure 3, `exploration_sensitivity.pdf`, checkpoint values and Table 2 data on stdout | Final gaps 0.000000, 0.866203, 2.377440 (ES, epsilon 0.10, epsilon 0.35). |

Task 1 defines the shared reward and transition law. The ten independent stocks have up probabilities 0.41, 0.44, ..., 0.68. Stocks 1–9 move ±10%, stock 10 moves ±21%. Both portfolios invest $10, A in stock 1 and B in stock 10. As each holds one stock, marginalizing the other nine leaves two outcomes per action. Reward uses unrounded wealth, then interior wealth rounds down. Terminal continuation values are zero.

Task 2 evaluates policies by linear solve, improves all states together, retains the current action within a tie tolerance of 1e-12, and checks the converged solution against Task 1.

Task 3 trains three first-visit MC controllers from scratch. It samples the held stock once per trade and runs until exit. Training seeds are 101, 102 and 103. The six fixed checkpoints use exact evaluation of the frozen policy. The test output tuple is (low fraction, high fraction, mean weeks, longest episode). The report uses its first three entries.

| Final policy | Test seed | Episodes | Low | High | Mean weeks |
|---|---:|---:|---:|---:|---:|
| Exploring starts, greedy | 1101 | 10000 | 0.6003 | 0.3997 | 23.1565 |
| Epsilon-greedy, epsilon 0.35 | 1103 | 10000 | 0.4039 | 0.5961 | 10.9843 |
