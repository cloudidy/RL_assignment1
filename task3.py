"""First-visit MC control with independent training and test streams."""
import random
import numpy as np
from task1 import GRID, START, UP, OUTCOMES, GAMMA, plt
from task2 import evaluate, policy_iteration

CHECKS = (10, 50, 200, 1000, 5000, 20000)


def episode(rng, greedy, eps, exploring=False):
    s = rng.randrange(len(GRID)) if exploring else START
    path = []
    while 0 <= s < len(GRID):
        if (exploring and not path) or (eps and rng.random() < eps):
            a = rng.randrange(2)
        else:
            a = greedy[s]
        nxt, r = OUTCOMES[s, a, rng.random() < UP[a]]
        path.append((s, a, r))
        s = nxt
    return path, s


def train(eps, seed, benchmark):
    rng = random.Random(seed)
    q = np.zeros((len(GRID), 2))
    counts = np.zeros_like(q, dtype=int)
    greedy = np.zeros(len(GRID), dtype=int)
    gaps = []
    for n in range(1, CHECKS[-1] + 1):
        path, _ = episode(rng, greedy, eps, exploring=(eps == 0))
        returns = {}
        total = 0
        for s, a, r in reversed(path):
            total = r + GAMMA * total
            returns[s, a] = total  # Earlier visits overwrite later ones.
        for (s, a), target in returns.items():
            counts[s, a] += 1
            q[s, a] += (target - q[s, a]) / counts[s, a]
        for s in {s for s, a in returns}:
            greedy[s] = q[s].argmax()
        if n in CHECKS:
            weights = (1-eps) * np.eye(2)[greedy] + eps/2
            gaps.append(benchmark - evaluate(weights)[START])
            print(eps, n, "AB"[greedy[START]], f"{gaps[-1]:.6f}")
    return greedy, gaps


def test(policy, eps, seed, n):
    rng = random.Random(seed)
    high = weeks = longest = 0
    for _ in range(n):
        path, terminal = episode(rng, policy, eps)
        high += terminal >= len(GRID)
        weeks += len(path)
        longest = max(longest, len(path))
    return (n-high)/n, high/n, weeks/n, longest


if __name__ == "__main__":
    print("Pilot (all A):", test([0]*len(GRID), 0, 100, 500))
    benchmark = policy_iteration()[-1][1][START]
    fig, ax = plt.subplots(figsize=(6.3, 2.5), layout="constrained")
    for eps, seed, label, marker in [(0, 101, "Exploring starts", "o"),
                                      (.1, 102, "epsilon = 0.10", "s"),
                                      (.35, 103, "epsilon = 0.35", "^")]:
        greedy, gaps = train(eps, seed, benchmark)
        ax.plot(CHECKS, gaps, marker=marker, label=label)
        if eps in (0, .35):
            print("Test", eps, "".join("AB"[a] for a in greedy),
                  test(greedy, eps, seed+1000, 10000))
    ax.set(xscale="log", xlabel="Training episodes (log scale)", ylabel="Optimality gap at $14")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig("exploration_sensitivity.pdf")
