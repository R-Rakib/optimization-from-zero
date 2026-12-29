# Chapter 3: Linear Programming and the Simplex Method
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import itertools
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2, 3], [1, 2], [-1, 0], [0, -1.0]])
b = np.array([120, 70, 0, 0.0])
p = np.array([450, 700])
corners = []
for i, j in itertools.combinations(
    range(4), 2
):  # two borders meet in one point
    if abs(np.linalg.det(A[[i, j]])) > 1e-9:
        q = np.linalg.solve(A[[i, j]], b[[i, j]])
        if (A @ q <= b + 1e-9).all():  # is it allowed?
            corners.append(q)
hull = np.array(
    sorted(corners, key=lambda q: np.arctan2(q[1] - 10, q[0] - 20))
)
plt.fill(*hull.T, alpha=0.2)
plt.scatter(*hull.T, zorder=3)
for q in hull:
    plt.annotate(
        f"{p @ q:,.0f}", q, xytext=(6, 6), textcoords="offset points"
    )
plt.xlabel("chairs")
plt.ylabel("tables")
plt.xlim(-3, 70)
plt.ylim(-3, 42)
plt.show()
print("best corner:", max(corners, key=lambda q: p @ q))

def simplex(A, b, c, show=True):
    """Maximise c x with A x <= b, x >= 0, and b >= 0."""
    m, n = A.shape
    T = np.hstack([A, np.eye(m), b[:, None]]).astype(float)  # the tableau
    z = np.concatenate([c, np.zeros(m + 1)]).astype(float)  # reduced costs
    basis = list(range(n, n + m))  # start: all slack, x = 0
    for step in range(1, 1000):
        enter = int(np.argmax(z[:-1]))
        if z[enter] <= 1e-9:
            x = np.zeros(n + m)
            x[basis] = T[:, -1]
            return x[:n], -z[-1]
        col = T[:, enter]
        if (col <= 1e-9).all():
            raise ValueError("unbounded")
        ratio = np.where(
            col > 1e-9, T[:, -1] / np.where(col > 1e-9, col, 1), np.inf
        )
        leave = int(np.argmin(ratio))
        T[leave] /= T[leave, enter]
        for r in range(m):
            if r != leave:
                T[r] -= T[r, enter] * T[leave]
        z -= z[enter] * T[leave]
        basis[leave] = enter
        if show:
            x = np.zeros(n + m)
            x[basis] = T[:, -1]
            print(
                f"step {step}: variable {enter + 1} enters, x = {x[:n].round(2)}, profit = {-z[-1]:.0f}"
            )

x, best = simplex(
    np.array([[2, 3], [1, 2]]), np.array([120, 70]), np.array([450, 700])
)
print("solution", x, " profit", best)

from scipy.optimize import linprog

rng = np.random.default_rng(0)
ok = 0
for _ in range(200):
    m, n = rng.integers(2, 12), rng.integers(2, 12)
    A, b, c = (
        rng.uniform(0.1, 5, (m, n)),
        rng.uniform(5, 50, m),
        rng.uniform(-1, 10, n),
    )
    ok += abs(simplex(A, b, c, show=False)[1] + linprog(-c, A, b).fun) < 1e-6
print("same result in", ok, "of 200 random problems")

import highspy

h = highspy.Highs()
h.silent()
a, b_ = h.addVariable(lb=0), h.addVariable(lb=0)
rule = h.addConstr(a + b_ <= 10)
h.maximize(3 * a + 3 * b_)
v = h.getObjectiveValue()
h.addConstr(3 * a + 3 * b_ >= v)  # keep the optimum, then look at the range
h.minimize(a + 0 * b_)
low = h.val(a)
h.maximize(a + 0 * b_)
print("a can be anything from", low, "to", h.val(a), "at the same profit")

# Share 60 hours of work among three people. Minimise the longest day.
speed = [1.0, 1.4, 0.8]
h = highspy.Highs()
h.silent()
work = h.addVariables(3, lb=0)
longest = h.addVariable(lb=0)
h.addConstr(h.qsum(work[i] for i in range(3)) == 60)
for i in range(3):
    h.addConstr(longest >= work[i] * (1 / speed[i]))
h.minimize(longest)
print(
    "longest:",
    round(h.val(longest), 2),
    " shares:",
    [round(h.val(work[i]), 2) for i in range(3)],
)

def interior(A, b, c, tol=1e-9):
    m, n = A.shape
    x, s, y = np.ones(n) * 10, np.ones(n) * 10, np.zeros(m)
    gaps = []
    for _ in range(100):
        gap = x @ s / n
        gaps.append(gap)
        if gap < tol and np.abs(A @ x - b).max() < 1e-7:
            break
        mu = 0.1 * gap
        rp, rd, rc = b - A @ x, c - A.T @ y - s, mu - x * s
        d = x / s
        dy = np.linalg.solve((A * d) @ A.T, rp + A @ (d * rd - rc / s))
        ds = rd - A.T @ dy
        dx = rc / s - d * ds
        step = lambda v, dv: min(1, 0.99 / max(1e-12, (-dv / v).max()))
        a_p, a_d = step(x, dx), step(s, ds)
        x += a_p * dx
        y += a_d * dy
        s += a_d * ds
    return x, y, gaps

m, n = 40, 80
A = rng.uniform(0, 1, (m, n))
b = A @ rng.uniform(1, 2, n)
c = rng.uniform(1, 3, n)
x, y, gaps = interior(A, b, c)
print(
    "our value",
    round(c @ x, 6),
    "  HiGHS",
    round(linprog(c, A_eq=A, b_eq=b).fun, 6),
    "  steps",
    len(gaps),
)
plt.semilogy(gaps, "o-")
plt.xlabel("Step")
plt.ylabel("Gap")
plt.show()

simplex(
    np.array([[2, 3, 1], [1, 2, 1.5]]),
    np.array([120, 70]),
    np.array([450, 700, 300]),
)
X, Y = [1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 15.0]

def fit(kind):
    h = highspy.Highs()
    h.silent()
    a, b = (h.addVariable(lb=-1e6) for _ in range(2))
    e = h.addVariables(5, lb=0)
    z = h.addVariable(lb=0)
    for i in range(5):
        h.addConstr(e[i] >= Y[i] - (a + X[i] * b))
        h.addConstr(e[i] >= (a + X[i] * b) - Y[i])
        h.addConstr(z >= e[i])
    h.minimize(h.qsum(e[i] for i in range(5)) if kind == "sum" else 1 * z)
    return round(h.val(a), 2), round(h.val(b), 2)

print(
    "smallest sum of errors:",
    fit("sum"),
    "  smallest largest error:",
    fit("max"),
)
