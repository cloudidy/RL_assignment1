"""Common market and synchronous value iteration. State indices correspond to $10..$16."""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID = np.arange(10, 17)
START = 4
GAMMA = 0.95
ETA = 1e-11
# Each action invests $10 in one stock. The other nine returns marginalize out.
UP = (0.41, 0.68)
MOVE = (1.0, 2.1)
REWARD = np.zeros((7, 2))
TRANS = np.zeros((7, 2, 7))
OUTCOMES = {}
for s, wealth in enumerate(GRID):
    for a in range(2):
        for up, prob in ((True, UP[a]), (False, 1 - UP[a])):
            y = wealth + (MOVE[a] if up else -MOVE[a])
            nxt = math.floor(y) - 10
            reward = -math.expm1(-0.08 * y)
            OUTCOMES[s, a, up] = (nxt, reward)
            REWARD[s, a] += prob * reward
            if 0 <= nxt < len(GRID):
                TRANS[s, a, nxt] += prob


def action_values(value):
    return REWARD + GAMMA * (TRANS @ value)


def solve():
    value = np.zeros(len(GRID))
    history = [value[START]]
    while True:
        updated = action_values(value).max(axis=1)
        history.append(updated[START])
        if np.max(abs(updated - value)) <= ETA:
            return updated, action_values(updated).argmax(axis=1), history
        value = updated


def chart(x, y, xlabel, ylabel, filename):
    fig, ax = plt.subplots(figsize=(5.8, 1.9), layout="constrained")
    ax.plot(x, y, color="#174778", marker="o" if len(x) < 10 else None)
    if len(x) < 10:
        ax.set_xticks(x)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)
    fig.savefig(filename)
    plt.close(fig)


if __name__ == "__main__":
    v, policy, history = solve()
    print("sweeps, value at 14, portfolio:", len(history)-1, v[START], "AB"[policy[START]])
    chart(range(len(history)), history, "Sweep k", "Value at $14", "value_iteration.pdf")
