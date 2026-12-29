# Chapter 16: Column Generation and Lagrangian Relaxation
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np

W = 100
width = np.array([45, 36, 31, 14])
demand = np.array([97.0, 610, 395, 211])

def master(patterns, demand, whole=False):
    h = highspy.Highs()
    h.silent()
    T = highspy.HighsVarType
    x = [
        h.addVariable(lb=0, type=T.kInteger if whole else T.kContinuous)
        for _ in patterns
    ]
    rows = [
        h.addConstr(
            h.qsum(int(p[i]) * v for p, v in zip(patterns, x))
            >= float(demand[i])
        )
        for i in range(len(demand))
    ]
    h.minimize(h.qsum(x))
    return (
        h.getObjectiveValue(),
        [h.val(v) for v in x],
        None if whole else np.array([h.constrDual(r) for r in rows]),
    )

def best_pattern(price, width, W):
    """Knapsack by dynamic programming: the most valuable way to cut one roll."""
    value, choice = np.zeros(W + 1), np.full(W + 1, -1)
    for s in range(1, W + 1):
        value[s] = value[s - 1]
        for i, w in enumerate(width):
            if w <= s and value[s - w] + price[i] > value[s] + 1e-12:
                value[s], choice[s] = value[s - w] + price[i], i
    p, s = np.zeros(len(width), int), W
    while s > 0:
        if choice[s] < 0:
            s -= 1
        else:
            p[choice[s]] += 1
            s -= width[choice[s]]
    return value[W], p

def column_generation(width, demand, W, show=False):
    patterns = [
        np.eye(len(width), dtype=int)[i] * (W // width[i])
        for i in range(len(width))
    ]
    while True:
        v, x, price = master(patterns, demand)
        worth, new = best_pattern(price, width, W)
        if show:
            print(
                f"LP value {v:8.2f}   prices {price.round(3)}   best new pattern {new} is worth {worth:.3f}"
            )
        if worth <= 1 + 1e-7:
            return v, patterns
        patterns.append(new)

lp, pats = column_generation(width, demand, W, show=True)
whole = master(pats, demand, whole=True)[0]
print(
    "LP bound",
    round(lp, 2),
    "-> at least",
    int(np.ceil(lp - 1e-6)),
    "rolls;  whole-number plan:",
    int(whole),
)

g = np.random.default_rng(1)
w2 = np.sort(g.choice(np.arange(60, 420), 30, replace=False))
d2 = g.integers(5, 90, 30).astype(float)
lp2, p2 = column_generation(w2, d2, 1000)
print(
    "30 widths:",
    len(p2),
    "patterns were created.  LP bound",
    round(lp2, 2),
    "  plan",
    int(master(p2, d2, True)[0]),
)
ways = np.zeros(1001)
ways[0] = 1
for w in w2:
    for s in range(w, 1001):
        ways[s] += ways[s - w]
print(f"possible patterns: {ways.sum():.1e}")

r = np.random.default_rng(11)
n, Q = 14, 45
P = np.vstack([[50, 50], r.uniform(0, 100, (n, 2))])
q = np.r_[0, r.integers(4, 16, n)]
D = np.linalg.norm(P[:, None] - P[None], axis=2)

def price_routes(pi, many=15):
    """Labels: (customers visited, last customer) -> cheapest reduced cost. Capacity keeps the number small."""
    layer = {
        (1 << (i - 1), i): (D[0, i] - pi[i - 1], (i,))
        for i in range(1, n + 1)
    }
    out = []
    while layer:
        nxt = {}
        for (S, i), (c, way) in layer.items():
            out.append((c + D[i, 0], way))
            load = q[list(way)].sum()
            for j in range(1, n + 1):
                if not S >> (j - 1) & 1 and load + q[j] <= Q:
                    k = (S | 1 << (j - 1), j)
                    v = c + D[i, j] - pi[j - 1]
                    if v < nxt.get(k, (1e18,))[0]:
                        nxt[k] = (v, way + (j,))
        layer = nxt
    seen, best = set(), []
    for c, w in sorted(out):
        if c > -1e-6 or len(best) == many:
            break
        if frozenset(w) not in seen:
            seen.add(frozenset(w))
            best.append(w)
    return best, len(out)

cost = lambda w: float(sum(D[a, b] for a, b in zip((0,) + w, w + (0,))))
routes = [(i,) for i in range(1, n + 1)]
rounds = 0

def partition(routes, whole):
    h = highspy.Highs()
    h.silent()
    T = highspy.HighsVarType
    x = [
        h.addVariable(lb=0, type=T.kInteger if whole else T.kContinuous)
        for _ in routes
    ]
    rows = [
        h.addConstr(h.qsum(v for w, v in zip(routes, x) if i in w) == 1)
        for i in range(1, n + 1)
    ]
    h.minimize(h.qsum(cost(w) * v for w, v in zip(routes, x)))
    return (
        h.getObjectiveValue(),
        [w for w, v in zip(routes, x) if h.val(v) > 0.5],
        None if whole else [h.constrDual(k) for k in rows],
    )

while True:
    v, _, pi = partition(routes, False)
    new, labels = price_routes(pi)
    rounds += 1
    if not new:
        break
    routes += new
z, chosen, _ = partition(routes, True)
print(
    f"LP bound {v:.1f} after {rounds} rounds with {len(routes)} routes;  best whole plan with them {z:.1f}"
)
print("routes:", chosen)

import matplotlib.pyplot as plt

g = np.random.default_rng(4)
nj, mm = 30, 4
a = g.integers(5, 26, (nj, mm))
cst = (110 - 3 * a + g.integers(-10, 11, (nj, mm))).astype(float)
capm = (0.8 * a.sum(0) / mm).astype(int)

def gap_model(relax):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 30.0)
    h.setOptionValue("solve_relaxation", relax)
    x = h.addBinaries(nj, mm)
    [h.addConstr(h.qsum(x[i, j] for j in range(mm)) == 1) for i in range(nj)]
    for j in range(mm):
        h.addConstr(
            h.qsum(int(a[i, j]) * x[i, j] for i in range(nj)) <= int(capm[j])
        )
    h.minimize(
        h.qsum(cst[i, j] * x[i, j] for i in range(nj) for j in range(mm))
    )
    return h.getObjectiveValue()

def knap(val, wt, C):
    best = np.zeros(C + 1)
    take = np.zeros((len(val), C + 1), bool)
    for i in range(len(val)):
        if val[i] > 0:
            alt = np.r_[np.full(wt[i], -1.0), best[: C + 1 - wt[i]] + val[i]]
            take[i] = alt > best
            best = np.maximum(best, alt)
    x, s = np.zeros(len(val), bool), C
    for i in range(len(val) - 1, -1, -1):
        if take[i, s]:
            x[i] = True
            s -= wt[i]
    return best[C], x

opt, lpb = gap_model(False), gap_model(True)
lam = np.sort(cst, 1)[:, 1].copy()
top, track, th, stall = -1e9, [], 1.0, 0
for k in range(400):
    sol = [knap(lam - cst[:, j], a[:, j], int(capm[j])) for j in range(mm)]
    L = lam.sum() - sum(s[0] for s in sol)
    grad = 1 - sum(s[1].astype(int) for s in sol)
    stall = 0 if L > top + 1e-6 else stall + 1
    top = max(top, L)
    track.append(top)
    if stall >= 15:
        th, stall = th * 0.6, 0
    if not grad.any():
        break
    lam = lam + th * (opt * 1.002 - L) / (grad**2).sum() * grad
plt.plot(track, label="Lagrangian bound")
plt.axhline(lpb, ls="--", color="C2", label="LP bound")
plt.axhline(opt, color="C1", label="optimum")
plt.ylim(lpb - 30, opt + 8)
plt.xlabel("Step")
plt.legend()
plt.show()
print(f"LP bound {lpb:.1f}   Lagrangian bound {top:.1f}   optimum {opt:.0f}")

def smooth(width, demand, W, alpha):
    pats = [
        np.eye(len(width), dtype=int)[i] * (W // width[i])
        for i in range(len(width))
    ]
    center, bound, k = None, 0.0, 0
    while True:
        v, _, pi = master(pats, demand)
        k += 1
        ask = pi if center is None else alpha * center + (1 - alpha) * pi
        worth, new = best_pattern(ask, width, W)
        far = (ask @ demand) / max(
            worth, 1e-9
        )  # scaled prices are dual feasible: a valid bound
        if far > bound:
            bound, center = far, ask / max(worth, 1e-9)
        if np.ceil(bound - 1e-6) >= np.ceil(v - 1e-6):
            return k, bound, v
        if (
            pi @ new <= 1 + 1e-9
        ):  # mis-pricing: ask once more with the true prices
            worth, new = best_pattern(pi, width, W)
            if worth <= 1 + 1e-7:
                return k, v, v
        pats.append(new)

print("rounds until the end:", len(p2) - len(w2) + 1)
for al in (0, 0.3, 0.6, 0.8):
    k, b, v = smooth(w2, d2, 1000, al)
    print(f"smoothing {al}: rounds {k:3}   bound {b:.2f}   LP value {v:.2f}")

def two_sizes():
    size, prc = [100, 120], [1.0, 1.25]
    cols = [
        (np.eye(4, dtype=int)[i] * (100 // width[i]), 1.0) for i in range(4)
    ]
    while True:
        h = highspy.Highs()
        h.silent()
        x = [h.addVariable(lb=0) for _ in cols]
        rows = [
            h.addConstr(
                h.qsum(int(p[i]) * v for (p, _), v in zip(cols, x))
                >= float(demand[i])
            )
            for i in range(4)
        ]
        h.minimize(h.qsum(c * v for (_, c), v in zip(cols, x)))
        pi = np.array([h.constrDual(k) for k in rows])
        add = 0
        for S, c in zip(size, prc):
            worth, new = best_pattern(pi, width, S)
            if worth > c + 1e-7:
                cols.append((new, c))
                add = 1
        if not add:
            return h.getObjectiveValue(), [
                (p.tolist(), c, round(h.val(v), 1))
                for (p, c), v in zip(cols, x)
                if h.val(v) > 1e-6
            ]

v, used = two_sizes()
print("only 100 cm:", round(lp, 2), "  with both sizes:", round(v, 2))
print(used)
