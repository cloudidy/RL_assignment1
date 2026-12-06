"""Exact policy evaluation and tie-preserving policy improvement."""
import numpy as np
from task1 import GRID, START, GAMMA, REWARD, TRANS, action_values, chart, solve


def evaluate(weights):
    reward = (weights * REWARD).sum(axis=1)
    transition = (weights[:, :, None] * TRANS).sum(axis=1)
    return np.linalg.solve(np.eye(len(GRID)) - GAMMA * transition, reward)


def policy_iteration():
    policy = np.zeros(len(GRID), dtype=int)
    history = []
    while True:
        value = evaluate(np.eye(2)[policy])
        history.append((policy.copy(), value))
        q = action_values(value)
        retain = q.max(axis=1) - q[np.arange(len(GRID)), policy] <= 1e-12
        improved = np.where(retain, policy, q.argmax(axis=1))
        if np.array_equal(improved, policy):
            return history
        policy = improved


if __name__ == "__main__":
    rounds = policy_iteration()
    for j, (p, v) in enumerate(rounds):
        print(j, v[START], "".join("AB"[a] for a in p))
    vi, pi, _ = solve()
    print("max value difference:", max(abs(vi-v)))
    print("differing choices:", GRID[pi != p])
    chart(range(len(rounds)), [v[START] for _, v in rounds], "Policy round j",
          "Value at $14", "policy_iteration.pdf")
