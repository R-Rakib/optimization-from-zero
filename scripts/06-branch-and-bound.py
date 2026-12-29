# Chapter 6: Branch and Bound, Cuts, and How to Read a Solver
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import heapq
import numpy as np
from scipy.optimize import linprog

def branch_and_bound(c, A, b, show=False):
    """Maximise c x with A x <= b and x in {0, 1}."""
    n = len(c)
    best, plan, visited = -np.inf, None, 0
    heap = [(-np.inf, 0, (0,) * n, (1,) * n)]
    count = 0  # (minus bound, tie-breaker, lower, upper)
    while heap:
        bound, _, lo, hi = heapq.heappop(heap)
        if -bound <= best + 1e-9:
            continue  # cannot beat the incumbent
        r = linprog(-np.array(c), A_ub=A, b_ub=b, bounds=list(zip(lo, hi)))
        visited += 1
        if r.status != 0 or -r.fun <= best + 1e-9:
            continue  # empty, or not good enough
        frac = np.abs(r.x - r.x.round())
        if frac.max() < 1e-6:
            best, plan = -r.fun, r.x.round().astype(int)
            if show:
                print(f"  after {visited:3} parts: new best plan {best:.0f}")
            continue
        k = int(
            np.argmax(np.minimum(r.x, 1 - r.x))
        )  # the least decided variable
        for v in (0, 1):
            l2, h2 = list(lo), list(hi)
            l2[k] = h2[k] = v
            count += 1
            heapq.heappush(heap, (r.fun, count, tuple(l2), tuple(h2)))
    return best, plan, visited

rng = np.random.default_rng(4)
n = 25
value, weight = rng.integers(20, 100, n), rng.integers(10, 60, (2, n))
best, plan, visited = branch_and_bound(
    value, weight, weight.sum(axis=1) // 3, show=True
)
print(
    "best value",
    best,
    "after",
    visited,
    "small LPs, out of",
    f"{2**n:,}",
    "possible plans",
)

import highspy
import matplotlib.pyplot as plt

rng = np.random.default_rng(12)
n, m = 60, 12
v = rng.integers(20, 100, n).astype(float)
w = rng.integers(5, 60, (m, n)).astype(float)

h = highspy.Highs()
h.silent()
x = h.addBinaries(n)
for i in range(m):
    h.addConstr(h.qsum(w[i, j] * x[j] for j in range(n)) <= w[i].sum() / 4)
h.setOptionValue("mip_rel_gap", 1e-6)
trace = []
for limit in (20, 100, 300, 1000, 3000, 10_000, 40_000):
    h.setOptionValue("mip_max_nodes", limit)
    h.clearSolver()
    h.maximize(h.qsum(v[j] * x[j] for j in range(n)))
    info = h.getInfo()
    trace.append(
        (
            max(1, info.mip_node_count),
            h.getObjectiveValue(),
            info.mip_dual_bound,
        )
    )
    if info.mip_gap < 1e-5:
        break
T = np.array(trace)
plt.semilogx(T[:, 0], T[:, 2], "o-", label="upper bound")
plt.semilogx(T[:, 0], T[:, 1], "o-", label="best plan")
plt.xlabel("Parts of the tree visited")
plt.ylabel("Value")
plt.legend()
plt.show()
for a, b, c in trace:
    print(
        f"nodes {a:7.0f}   plan {b:6.0f}   bound {c:8.1f}   gap {(c - b) / b:6.2%}"
    )

w3, v3 = [6, 5, 4], [10, 9, 5]
base = linprog([-q for q in v3], A_ub=[w3], b_ub=[10], bounds=[(0, 1)] * 3)
cut = linprog(
    [-q for q in v3], A_ub=[w3, [1, 1, 0]], b_ub=[10, 1], bounds=[(0, 1)] * 3
)
print("relaxation:         ", base.x.round(2), round(-base.fun, 2))
print("with one cover cut: ", cut.x.round(2), round(-cut.fun, 2))

def lots(strong, T=16, items=4, seed=2, relax=False):
    """Plan production: starting a product costs money, storing it too, and time is limited."""
    r = np.random.default_rng(seed)
    d = r.integers(5, 40, (items, T)).astype(float)
    cap = 1.06 * (d.sum(0).cumsum() / np.arange(1, T + 1)).max()
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 25.0)
    h.setOptionValue("solve_relaxation", relax)
    x, s = h.addVariables(items, T, lb=0), h.addVariables(items, T, lb=0)
    y = h.addBinaries(items, T)
    I, W = range(items), range(T)
    for i in I:
        for t in W:
            h.addConstr(
                (s[i, t - 1] if t else 0) + x[i, t] - s[i, t] == d[i, t]
            )
            h.addConstr(x[i, t] <= d[i, t:].sum() * y[i, t])
            if (
                strong
            ):  # what is made in week t for week t cannot come without a start
                for k in range(t, min(T, t + 6)):
                    h.addConstr(
                        h.qsum(x[i, u] for u in range(t, k + 1))
                        <= h.qsum(
                            d[i, u : k + 1].sum() * y[i, u]
                            for u in range(t, k + 1)
                        )
                        + s[i, k]
                    )
    for t in W:
        h.addConstr(h.qsum(x[i, t] for i in I) <= cap)
    h.minimize(h.qsum(200 * y[i, t] + 1.5 * s[i, t] for i in I for t in W))
    return h.getObjectiveValue()

for name, s in [("plain model", False), ("with (l,S) inequalities", True)]:
    lp, top = lots(s, relax=True), lots(s)
    print(
        f"{name:26} relaxation {lp:7.0f}   optimum {top:7.0f}   left for the search: {(top - lp) / top:.1%}"
    )

from fractions import Fraction as Fr

def gomory(A, b, c, rounds=12):
    """Pure integer problem, all data whole: max c x, A x <= b. Exact arithmetic."""
    m, n = len(A), len(c)
    T = [
        [Fr(v) for v in A[i]]
        + [Fr(int(i == j)) for j in range(m)]
        + [Fr(b[i])]
        for i in range(m)
    ]
    z = [Fr(v) for v in c] + [Fr(0)] * (m + 1)
    basis = list(range(n, n + m))

    def pivot(r, k):
        p = T[r][k]
        T[r] = [v / p for v in T[r]]
        for i in range(len(T)):
            if i != r and T[i][k] != 0:
                q = T[i][k]
                T[i] = [a - q * e for a, e in zip(T[i], T[r])]
        q = z[k]
        z[:] = [a - q * e for a, e in zip(z, T[r])]
        basis[r] = k

    while max(z[:-1]) > 0:
        k = next(j for j, v in enumerate(z[:-1]) if v > 0)
        r = min(
            (T[i][-1] / T[i][k], basis[i], i)
            for i in range(len(T))
            if T[i][k] > 0
        )[2]
        pivot(r, k)
    for cut in range(rounds + 1):
        x = [
            next((T[i][-1] for i in range(len(T)) if basis[i] == j), Fr(0))
            for j in range(n)
        ]
        print(
            f"after {cut} cuts: x = ({', '.join(str(v) for v in x)}), value {-z[-1]} = {float(-z[-1]):.3f}"
        )
        rows = [i for i in range(len(T)) if T[i][-1].denominator != 1]
        if not rows:
            return x
        src = max(rows, key=lambda i: T[i][-1] % 1)
        new = [-(v % 1) for v in T[src][:-1]] + [Fr(1), -(T[src][-1] % 1)]
        for row in T:
            row.insert(-1, Fr(0))
        z.insert(-1, Fr(0))
        T.append(new)
        basis.append(len(new) - 2)
        while min(row[-1] for row in T) < 0:  # dual simplex repairs the plan
            r = min(range(len(T)), key=lambda i: T[i][-1])
            k = min(
                (z[j] / T[r][j], j) for j in range(len(z) - 1) if T[r][j] < 0
            )[1]
            pivot(r, k)

corner = gomory([[3, 2], [-3, 2]], [6, 0], [0, 1])

def depth_first(c, A, b):
    n = len(c)
    best, visited, stack = -np.inf, 0, [((0,) * n, (1,) * n)]
    while stack:
        lo, hi = stack.pop()
        r = linprog(-np.array(c), A_ub=A, b_ub=b, bounds=list(zip(lo, hi)))
        visited += 1
        if r.status != 0 or -r.fun <= best + 1e-9:
            continue
        if np.abs(r.x - r.x.round()).max() < 1e-6:
            best = -r.fun
            continue
        k = int(np.argmax(np.minimum(r.x, 1 - r.x)))
        for v in (0, 1):
            l2, h2 = list(lo), list(hi)
            l2[k] = h2[k] = v
            stack.append((tuple(l2), tuple(h2)))
    return best, visited

print(
    "depth first: ",
    depth_first(value, weight, weight.sum(axis=1) // 3),
    "  best bound:",
    (best, visited),
)
