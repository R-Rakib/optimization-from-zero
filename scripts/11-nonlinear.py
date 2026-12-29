# Chapter 11: Nonlinear and Convex Optimisation
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

bowl = lambda x: (x - 2) ** 2 + 1
hills = lambda x: 0.1 * (x - 2) ** 2 + 2 * np.sin(2.2 * x) + 3
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
g = np.linspace(-6, 9, 400)
for a, f, name in zip(ax, (bowl, hills), ("convex", "not convex")):
    ends = [
        minimize(lambda v: f(v[0]), [s]).x[0] for s in np.linspace(-5, 8, 8)
    ]
    a.plot(g, f(g))
    a.plot(ends, [f(e) for e in ends], "o", color="C1")
    a.set_title(name)
    print(
        f"{name:11} different end points: {sorted({round(float(e), 2) for e in ends})}"
    )
plt.show()

K, d, hh, a, A = (
    np.array([500.0, 800, 300]),
    np.array([2000.0, 900, 4000]),
    np.array([4.0, 9, 2]),
    np.array([1.0, 2, 0.5]),
    1300.0,
)
Q = lambda lam: np.sqrt(2 * K * d / (hh + 2 * lam * a))
lo, hi = 0.0, 1000.0
if a @ Q(0) > A:
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if a @ Q(mid) > A else (lo, mid)
print("without limit:", Q(0).round(1), " space", round(float(a @ Q(0))))
print(
    "with limit:   ",
    Q(hi).round(1),
    " space",
    round(float(a @ Q(hi))),
    "  price of one unit of space:",
    round(hi, 3),
)
check = minimize(
    lambda q: (K * d / q + hh * q / 2).sum(),
    Q(0) / 2,
    bounds=[(1, None)] * 3,
    constraints={"type": "ineq", "fun": lambda q: A - a @ q},
)
print("general solver:", check.x.round(1))

import cvxpy as cp

price = np.array([10.0, 11, 12.5, 14])
sd = np.array([0.30, 0.26, 0.15, 0.08])
R = np.array(
    [[1, 0.8, 0.1, 0], [0.8, 1, 0.1, 0], [0.1, 0.1, 1, 0.2], [0, 0, 0.2, 1]]
)
S = np.outer(sd, sd) * R
x = cp.Variable(4, nonneg=True)
w = cp.Parameter(nonneg=True)
prob = cp.Problem(
    cp.Minimize(price @ x + w * cp.quad_form(x, cp.psd_wrap(S))),
    [cp.sum(x) == 1, x <= 0.7],
)
pts = []
for v in np.r_[0, np.geomspace(1, 400, 30)]:
    w.value = v
    prob.solve()
    pts.append(
        (
            float(np.sqrt(x.value @ S @ x.value)),
            float(price @ x.value),
            x.value.round(2),
        )
    )
plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-")
plt.xlabel("Risk (standard deviation of the late share)")
plt.ylabel("Average price")
plt.show()
for p in (pts[0], pts[15], pts[-1]):
    print(f"price {p[1]:5.2f}  risk {p[0]:.3f}  shares {p[2]}")

def envelope(x, y, xl, xu, yl, yu):
    return max(xl * y + yl * x - xl * yl, xu * y + yu * x - xu * yu), min(
        xu * y + yl * x - xu * yl, xl * y + yu * x - xl * yu
    )

print("true product at (3.3, 5):", 16.5)
for k in (1, 2, 4, 8):  # cut the range of x into k pieces
    e = 10 / k
    i = min(int(3.3 // e), k - 1)
    lo, hi = envelope(3.3, 5, i * e, (i + 1) * e, 0, 10)
    print(f"  {k} piece(s): between {lo:.1f} and {hi:.1f}")
r_ = np.random.default_rng(0)
P = r_.uniform(0, 10, (20_000, 2))
L = [envelope(*p, 0, 10, 0, 10) for p in P]
pr = P.prod(1)
print(
    "envelope always contains the product:",
    all(l - 1e-9 <= v <= u + 1e-9 for (l, u), v in zip(L, pr)),
)
L4 = []
for p in P:
    i = min(int(p[0] // 2.5), 3)
    L4.append(envelope(*p, 2.5 * i, 2.5 * (i + 1), 0, 10))
print(
    "average width of the envelope: 1 piece",
    round(float(np.mean([u - l for l, u in L])), 2),
    "  4 pieces",
    round(float(np.mean([u - l for l, u in L4])), 2),
)

import highspy

curve = (
    lambda q: 60 * q**0.6
)  # economies of scale: each further tonne is cheaper

def plan(pieces, demand=100.0, fixed=(0.0, 40.0), extra=(0.0, 0.4)):
    """Two plants with the same concave curve; plant 2 has a start-up and a freight cost."""
    b = np.linspace(0, demand, pieces + 1)
    h = highspy.Highs()
    h.silent()
    obj, total = 0, 0
    for p in range(2):
        y = h.addBinaries(pieces)
        lam = h.addVariables(
            pieces, 2, lb=0
        )  # inside piece k: a mix of its two ends
        for k in range(pieces):
            h.addConstr(lam[k, 0] + lam[k, 1] == y[k])
        h.addConstr(h.qsum(y[k] for k in range(pieces)) <= 1)
        q = h.qsum(
            float(b[k]) * lam[k, 0] + float(b[k + 1]) * lam[k, 1]
            for k in range(pieces)
        )
        h.addConstr(q <= 80)
        obj = (
            obj
            + h.qsum(
                float(curve(b[k])) * lam[k, 0]
                + float(curve(b[k + 1])) * lam[k, 1]
                for k in range(pieces)
            )
            + extra[p] * q
            + h.qsum(fixed[p] * y[k] for k in range(pieces))
        )
        total = total + q
    h.addConstr(total == demand)
    h.minimize(obj)
    return h.getObjectiveValue()

fine = min(
    curve(q) + curve(100 - q) + (40 + 0.4 * (100 - q) if q < 100 else 0)
    for q in np.linspace(20, 80, 6001)
)
for n in (2, 4, 8, 16):
    v = plan(n)
    print(f"{n:2} pieces: cost {v:8.2f}   error {abs(v - fine) / fine:.2%}")

rng = np.random.default_rng(5)
n, m = 14, 6
pos, sit = rng.uniform(0, 100, (n, 2)), rng.uniform(0, 100, (m, 2))
D = np.linalg.norm(pos[:, None] - sit[None], axis=2)
mu = rng.uniform(20, 90, n)
var = (rng.uniform(0.3, 0.6, n) * mu) ** 2
f = rng.uniform(2500, 4000, m)

def joint(pool, KK=60.0, hz=25.0):
    h = highspy.Highs()
    h.silent()
    y, x, t = (
        h.addBinaries(m),
        h.addBinaries(n, m),
        h.addVariables(m, 2, lb=0),
    )
    V = [KK * np.sqrt(mu), hz * np.sqrt(var)]
    for i in range(n):
        h.addConstr(h.qsum(x[i, j] for j in range(m)) == 1)
        [h.addConstr(1 * x[i, j] <= y[j]) for j in range(m)]
    rounds = 0
    while True:
        h.minimize(
            h.qsum(
                f[j] * y[j] + (t[j, 0] + t[j, 1] if pool else 0)
                for j in range(m)
            )
            + h.qsum(
                1.0 * D[i, j] * mu[i] * x[i, j]
                for i in range(n)
                for j in range(m)
            )
        )
        X = np.array(
            [[round(h.val(x[i, j])) for j in range(m)] for i in range(n)],
            float,
        )
        real = [np.linalg.norm(V[k][:, None] * X, axis=0) for k in (0, 1)]
        add = 0
        rounds += 1
        if pool:
            for j in range(m):
                for k in (0, 1):
                    if real[k][j] > h.val(t[j, k]) + 1e-3 * (1 + real[k][j]):
                        g = V[k] ** 2 * X[:, j] / real[k][j]
                        for jj in range(m):
                            h.addConstr(
                                1 * t[jj, k]
                                >= h.qsum(
                                    float(g[i]) * x[i, jj] for i in range(n)
                                )
                            )  # valid for every site
                        add += 1
        if not add:
            o = X.any(0)
            c = f[o].sum() + (D * mu[:, None] * X).sum()
            return int(o.sum()), c, sum(r.sum() for r in real), rounds

for name, p in [
    ("location first, stock later", False),
    ("both together", True),
]:
    k, c, s, r = joint(p)
    print(
        f"{name:28} sites {k}   location+transport {c:8.0f}   stock {s:7.0f}   total {c + s:8.0f}   (rounds {r})"
    )

cost = lambda v: 2400 / v * (600 * 0.0004 * v**3 + 900)
best = (900 / (2 * 600 * 0.0004)) ** (1 / 3)
print(
    "formula:",
    round(best, 2),
    "knots;  code:",
    round(
        float(minimize(lambda v: cost(v[0]), [10], bounds=[(1, 40)]).x[0]), 2
    ),
    "knots",
)
print(f"at 20 knots the trip costs {cost(20) / cost(best) - 1:.0%} more")
