# Chapter 20: Queues, Simulation, and Optimising a Simulation
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np
from math import factorial

def mmc(lam, mu, c):
    """Erlang C: probability of waiting, and mean wait, with c servers."""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return 1.0, float("inf")
    top = a**c / factorial(c) / (1 - rho)
    pw = top / (sum(a**k / factorial(k) for k in range(c)) + top)
    return pw, pw / (c * mu - lam)

print("one server, 10 per hour:")
[
    print(
        f"  {lam:4} arrivals/h: load {lam / 10:.0%}, mean wait {60 * mmc(lam, 10, 1)[1]:6.1f} min"
    )
    for lam in (5, 8, 9, 9.5, 9.9)
]
print("pooling at 90% load:")
[
    print(
        f"  {c:2} servers together: mean wait {60 * mmc(9 * c, 10, c)[1]:5.1f} min"
    )
    for c in (1, 2, 4, 10)
]

import random
import simpy

def warehouse(docks, forklifts, hours=200, warm=20, seed=0, rate=5.0):
    r = random.Random(seed)
    env = simpy.Environment()
    D, F = simpy.Resource(env, docks), simpy.Resource(env, forklifts)
    stay = []

    def truck(papers, unload):
        t0 = env.now
        with D.request() as d:
            yield d  # wait for a free dock
            yield env.timeout(papers)  # docking and papers
            with F.request() as f:
                yield f  # wait for a forklift
                yield env.timeout(unload)
        if t0 > warm:
            stay.append(env.now - t0)

    def arrivals():
        while True:
            busy = (
                1.5 if 8 <= env.now % 24 < 18 else 0.5
            )  # daytime is busy, the night is quiet
            yield env.timeout(r.expovariate(rate * busy))
            env.process(
                truck(r.uniform(0.05, 0.15), r.gammavariate(4, 0.3 / 4))
            )  # 6 minutes for papers, 18 for unloading, on average

    env.process(arrivals())
    env.run(until=hours)
    return float(np.mean(stay))

for d, f in ((3, 3), (4, 3), (6, 3), (4, 4)):
    print(
        f"{d} docks, {f} forklifts: mean stay {60 * np.mean([warehouse(d, f, seed=s) for s in range(20)]):5.1f} min"
    )

def ci(x):
    x = np.asarray(x)
    return x.mean(), 1.96 * x.std(ddof=1) / len(x) ** 0.5

a = np.array([60 * warehouse(4, 3, seed=s) for s in range(40)])
same = np.array([60 * warehouse(5, 3, seed=s) for s in range(40)])
other = np.array([60 * warehouse(5, 3, seed=1000 + s) for s in range(40)])
print("4 docks: %.1f ± %.1f min" % ci(a))
print(
    "effect of a 5th dock, different luck: %.2f ± %.2f"
    % (
        a.mean() - other.mean(),
        1.96 * (a.var(ddof=1) / 40 + other.var(ddof=1) / 40) ** 0.5,
    )
)
print("effect of a 5th dock, same seeds:     %.2f ± %.2f" % ci(a - same))

def mm_c(c, lam, mu, n=200_000, seed=0):
    r = np.random.default_rng(seed)
    t = r.exponential(1 / lam, n).cumsum()
    s = r.exponential(1 / mu, n)
    free = [0.0] * c
    w = 0.0
    import heapq

    for a_, b_ in zip(t, s):
        f = heapq.heappop(free)
        st = max(a_, f)
        w += st - a_
        heapq.heappush(free, st + b_)
    return w / n

print(
    "verification, 3 servers: formula %.4f, simulation %.4f"
    % (mmc(25, 10, 3)[1], mm_c(3, 25, 10))
)

designs = [(d, f) for d in range(2, 8) for f in range(2, 6)]
fixed = np.array([8 * d + 30 * f for d, f in designs])
pool = np.array(
    [
        [fixed[i] + 60 * 5 * warehouse(d, f, 24, 4, s) for s in range(500)]
        for i, (d, f) in enumerate(designs)
    ]
)  # Little's law: trucks present = rate x stay
truth = pool.mean(1)
star = int(truth.argmin())
print(
    "best design (from 500 days each): docks, forklifts =",
    designs[star],
    " cost per hour",
    truth[star].round(1),
    " second best",
    np.sort(truth)[1].round(1),
)

def equal(X, budget):
    return int(X[:, : budget // len(X)].mean(1).argmin())

def ocba(X, budget, first=5):
    """Give more runs to designs that are good or uncertain."""
    k = np.full(len(X), first)
    while k.sum() < budget:
        m, s = np.array(
            [X[i, : k[i]].mean() for i in range(len(X))]
        ), np.array([X[i, : k[i]].std(ddof=1) for i in range(len(X))])
        b = m.argmin()
        gap = np.maximum(m - m[b], 1e-9)
        w = (s / gap) ** 2
        w[b] = 0
        w[b] = s[b] * np.sqrt((w**2 / s**2).sum())
        k[np.argmax(w / w.sum() * (k.sum() + 12) - k)] += 4
    return int(np.argmin([X[i, : k[i]].mean() for i in range(len(X))]))

g = np.random.default_rng(0)
hits = np.zeros(3)
for _ in range(300):
    own = np.array([row[g.permutation(500)] for row in pool])
    same = pool[
        :, g.permutation(500)
    ]  # each design its own days, or the same days for all
    hits += [
        equal(own, 240) == star,
        ocba(own, 240) == star,
        equal(same, 240) == star,
    ]
for name, v in zip(
    (
        "equal runs, different days",
        "OCBA, different days",
        "equal runs, the same days for all",
    ),
    hits / 300,
):
    print(f"{name:36} finds the best design in {v:.0%} of 300 studies")

import warnings
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import (
    RBF,
    WhiteKernel,
    ConstantKernel as CK,
)

warnings.filterwarnings("ignore")

def shop(s, S, seed, days=400):
    r = np.random.default_rng(seed)
    stock, pipe, c = S, [], 0.0
    for t in range(days):
        stock += sum(q for a_, q in pipe if a_ == t)
        pipe = [(a_, q) for a_, q in pipe if a_ > t]
        d = r.poisson(10)
        c += 1.0 * max(stock - d, 0) + 12 * max(d - stock, 0)
        stock = max(stock - d, 0)
        pos = stock + sum(q for _, q in pipe)
        lead = r.integers(2, 6)
        if pos <= s:
            pipe.append((t + lead, S - pos))
            c += 80
    return c / days

g = np.random.default_rng(0)
box = np.array([[10, 90], [40, 180]])
X = np.c_[g.uniform(*box[0], 12), g.uniform(*box[1], 12)]
X[:, 1] = np.maximum(X[:, 1], X[:, 0] + 5)
f = lambda x, k: shop(int(x[0]), int(x[1]), k)
Y = np.array([f(x, k) for k, x in enumerate(X)])
sc = lambda X: (X - box[:, 0]) / (box[:, 1] - box[:, 0])
grid = np.array(
    [
        (a_, b_)
        for a_ in range(10, 91, 2)
        for b_ in range(40, 181, 4)
        if b_ >= a_ + 5
    ]
)
for it in range(30):
    gp = GP(
        CK(1.0) * RBF([0.3, 0.3]) + WhiteKernel(0.05),
        normalize_y=True,
        random_state=0,
    ).fit(sc(X), Y)
    m, sd = gp.predict(sc(grid), return_std=True)
    z = (gp.predict(sc(X)).min() - m) / sd
    x = grid[int(np.argmax(sd * (z * norm.cdf(z) + norm.pdf(z))))]
    X = np.vstack([X, x])
    Y = np.r_[Y, f(x, 100 + it)]
bo = grid[int(gp.predict(sc(grid)).argmin())]
plt.tricontourf(*grid.T, gp.predict(sc(grid)), 18, cmap="YlOrRd")
plt.colorbar(label="Predicted cost")
plt.scatter(*X.T, s=16, color="black")
plt.scatter(*bo, marker="*", s=220, color="white", edgecolor="black")
plt.xlabel("s")
plt.ylabel("S")
plt.show()
check = lambda x: np.mean([f(x, 9000 + k) for k in range(60)])
rnd = grid[g.integers(len(grid), size=42)]
rb = rnd[int(np.argmin([f(x, 500 + k) for k, x in enumerate(rnd)]))]
print(
    "Bayesian optimisation:",
    bo,
    "true cost %.1f" % check(bo),
    "  best of 42 random runs:",
    rb,
    "true cost %.1f" % check(rb),
)

c = next(c for c in range(9, 40) if 3600 * mmc(100, 12, c)[1] < 20)
print(
    "people needed:",
    c,
    " mean wait",
    round(3600 * mmc(100, 12, c)[1], 1),
    "s  load",
    f"{100 / 12 / c:.0%}",
)
