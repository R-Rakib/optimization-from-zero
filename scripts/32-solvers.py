# Chapter 32: Solvers, Speed, GPUs and Quantum Computers
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np

def accepted(x, y, M, tol=1e-6):
    """The checks of a solver: is y nearly whole, and is x <= M * y nearly true?"""
    return abs(y - round(y)) <= tol and x - M * y <= tol

for M in (1e2, 1e5, 1e7):
    y = 1e-6
    x = M * y
    print(
        f"M = {M:7.0e}: switch y = {y} (rounds to 'off'), flow x = {x:8.4f}, accepted: {accepted(x, y, M)}"
    )

import time
import highspy

def cfl(n=70, m=40, seed=0):
    r = np.random.default_rng(seed)
    A, B = r.uniform(0, 100, (n, 2)), r.uniform(0, 100, (m, 2))
    return (
        np.linalg.norm(A[:, None] - B[None], axis=2),
        r.integers(5, 35, n).astype(float),
        r.integers(90, 200, m).astype(float),
        r.uniform(700, 1500, m).round(),
    )

def build(I, near=None, strong=True, seconds=60.0, gap=1e-3):
    c, d, cap, f = I
    n, m = c.shape
    h = highspy.Highs()
    h.silent()
    [
        h.setOptionValue(k, v)
        for k, v in (("time_limit", seconds), ("mip_rel_gap", gap))
    ]
    J = [np.argsort(c[i])[: near or m] for i in range(n)]
    y = h.addBinaries(m)
    x = {
        (i, int(j)): h.addVariable(lb=0, ub=1) for i in range(n) for j in J[i]
    }
    for i in range(n):
        h.addConstr(h.qsum(x[i, int(j)] for j in J[i]) == 1)
    for j in range(m):
        h.addConstr(
            h.qsum(d[i] * v for (i, k), v in x.items() if k == j)
            <= cap[j] * y[j]
        )
    if strong:
        [h.addConstr(1 * v <= y[j]) for (i, j), v in x.items()]
    t = time.perf_counter()
    h.minimize(
        h.qsum(f[j] * y[j] for j in range(m))
        + h.qsum(d[i] * c[i, j] * v for (i, j), v in x.items())
    )
    return (
        h.getObjectiveValue(),
        time.perf_counter() - t,
        h.getInfo().mip_node_count,
        len(x),
    )

res = {
    k: [build(cfl(seed=s), **kw) for s in range(4)]
    for k, kw in {
        "weak link": {"strong": False},
        "strong link": {},
        "strong link, 12 nearest sites": {"near": 12},
    }.items()
}
ref = np.array([min(r[s][0] for r in res.values()) for s in range(4)])
for k, r in res.items():
    r = np.array(r)
    print(
        f"{k:32} {r[0, 3]:5.0f} flow variables   nodes {r[:, 2].mean():6.0f}   cost against the best {np.mean(r[:, 0] / ref - 1):+.2%}"
    )
t = {k: np.exp(np.mean(np.log([q[1] for q in r]))) for k, r in res.items()}
slow = max(t.values())
print(
    "relative speed (this computer):",
    {k: f"{slow / v:.1f}x" for k, v in t.items()},
)

import matplotlib.pyplot as plt

def pdlp(c, A, b, mode="restart", iters=20_000, tol=1e-7):
    m, n = A.shape
    v = np.random.default_rng(0).standard_normal(n)
    for _ in range(50):
        v = A.T @ (A @ v)
        v /= np.linalg.norm(v)  # power method: the largest stretch of A
    step, w = 0.95 / np.linalg.norm(A @ v), np.linalg.norm(
        c
    ) / np.linalg.norm(b)
    x, y = np.zeros(n), np.zeros(m)
    x0, y0, xs, ys, count, last, hist = x, y, 0 * x, 0 * y, 0, np.inf, []

    def error(x, y):
        return max(
            np.linalg.norm(np.maximum(b - A @ x, 0))
            / (1 + np.linalg.norm(b)),
            np.linalg.norm(np.maximum(A.T @ y - c, 0))
            / (1 + np.linalg.norm(c)),
            abs(c @ x - b @ y) / (1 + abs(c @ x) + abs(b @ y)),
        )

    for k in range(1, iters + 1):
        new = np.maximum(0, x - step / w * (c - A.T @ y))
        y = np.maximum(0, y + step * w * (b - A @ (2 * new - x)))
        x = new
        xs += x
        ys += y
        count += 1
        if k % 50:
            continue
        avg, cur = error(xs / count, ys / count), error(x, y)
        e = {"average": avg, "last": cur, "restart": min(avg, cur)}[mode]
        hist.append(e)
        if mode == "restart" and (
            e < 0.36 * last or count > 0.36 * k
        ):  # good progress, or waiting too long: begin again from the better point
            if avg < cur:
                x, y = xs / count, ys / count
            dx, dy = np.linalg.norm(x - x0), np.linalg.norm(y - y0)
            w = (
                np.sqrt(w * dy / dx) if min(dx, dy) > 1e-9 else w
            )  # balance plan and prices
            x0, y0, xs, ys, count, last = x, y, 0 * x, 0 * y, 0, e
        if e < tol:
            break
    return x, hist

r = np.random.default_rng(1)
r.uniform(0, 1, (120, 200))
n, m = 15, 25
C, d, s_ = (
    r.uniform(1, 10, (n, m)),
    r.uniform(1, 5, m),
    r.uniform(0.8, 1.6, n),
)
s_ = s_ / s_.sum() * d.sum() * 1.15  # a transport problem
A, b, c = (
    np.vstack(
        [np.kron(np.ones(n), np.eye(m)), -np.kron(np.eye(n), np.ones(m))]
    ),
    np.r_[d, -s_],
    C.ravel(),
)
from scipy.optimize import linprog

exact = linprog(c, A_ub=-A, b_ub=-b).fun
for mode, name in (
    ("average", "average of all steps"),
    ("last", "last step"),
    ("restart", "average with restarts"),
):
    x, h_ = pdlp(c, A, b, mode)
    plt.semilogy(50 * np.arange(1, len(h_) + 1), h_, label=name)
    print(
        f"{name:22}: {50 * len(h_):6} steps, error {h_[-1]:.0e}, cost {c @ x:.6f}  (HiGHS {exact:.6f})"
    )
plt.xlabel("Steps")
plt.ylabel("Largest relative error")
plt.legend()
plt.show()

r = np.random.default_rng(2)
n = 7
C = r.integers(10, 60, (n, n)).astype(float)
from scipy.optimize import linear_sum_assignment

def qubo(C, pen):
    n = len(C)
    Q = np.zeros((n * n, n * n))
    idx = lambda i, j: i * n + j
    for i in range(n):
        for j in range(n):
            Q[idx(i, j), idx(i, j)] += C[i, j] - 2 * pen
            for k in range(n):
                if k != j:
                    Q[idx(i, j), idx(i, k)] += pen
                if k != i:
                    Q[idx(i, j), idx(k, j)] += pen
    return Q

def anneal(Q, sweeps, seed, T0, T1=1.0):
    r = np.random.default_rng(seed)
    N = len(Q)
    x = r.integers(0, 2, N)
    g = 2 * Q @ x - 2 * np.diag(Q) * x + np.diag(Q)
    for s in range(sweeps):
        T = T0 * (T1 / T0) ** (s / sweeps)
        u = r.random(N)
        for i in r.permutation(N):
            d = (1 - 2 * x[i]) * g[i]
            if d < 0 or u[i] < np.exp(-d / T):
                x[i] ^= 1
                g += 2 * Q[i] * (2 * x[i] - 1)
                g[i] -= 2 * Q[i, i] * (2 * x[i] - 1)
    return x.reshape(n, n)

i, j = linear_sum_assignment(C)
opt = C[i, j].sum()
print(
    f"49 binary variables, exact optimum {opt:.0f} (found in microseconds by the Hungarian method)"
)
for pen in (15, 60, 400):
    X = [anneal(qubo(C, pen), 150, s, pen) for s in range(30)]
    ok = [x for x in X if (x.sum(0) == 1).all() and (x.sum(1) == 1).all()]
    print(
        f"penalty {pen:3}: valid plans {len(ok) / 30:4.0%}, mean cost of the valid ones {np.mean([(C * x).sum() for x in ok]) if ok else float('nan'):.0f}"
    )

for sites in (4, 8, 16, 40):
    r_ = [build(cfl(seed=s), near=sites) for s in range(4)]
    print(
        f"{sites:2} nearest sites: cost {np.mean([a[0] / b for a, b in zip(r_, ref)]) - 1:+.2%} against the best known, {r_[0][3]} flow variables"
    )
