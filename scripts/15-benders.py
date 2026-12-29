# Chapter 15: Benders Decomposition
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

rng = np.random.default_rng(7)
n, m = 25, 8
A_, B_ = rng.uniform(0, 100, (n, 2)), rng.uniform(0, 100, (m, 2))
c = np.linalg.norm(A_[:, None] - B_[None], axis=2).round(1)
d = rng.integers(5, 25, n).astype(float)
cap = rng.integers(90, 200, m).astype(float)
f = rng.uniform(1200, 2600, m).round()

def transport(y):
    """The expert: cheapest transport for given open sites, and the dual prices."""
    dem = np.hstack([np.kron(np.eye(n), np.ones(m))])
    sup = np.kron(
        np.ones(n), np.eye(m)
    )  # rows: customers get d, sites give at most cap * y
    r = linprog(c.ravel(), A_eq=dem, b_eq=d, A_ub=sup, b_ub=cap * y)
    return r.fun, r.eqlin.marginals, r.ineqlin.marginals

def benders(show=True):
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(m)
    eta = h.addVariable(lb=0)
    h.addConstr(h.qsum(cap[j] * y[j] for j in range(m)) >= float(d.sum()))
    ub, hist = np.inf, []
    while True:
        h.minimize(h.qsum(f[j] * y[j] for j in range(m)) + eta)
        lb = h.getObjectiveValue()
        yb = np.array([round(h.val(y[j])) for j in range(m)], float)
        v, u, w = transport(yb)
        ub = min(ub, f @ yb + v)
        hist.append((lb, ub))
        if ub - lb < 1e-4 * ub:
            return ub, yb, hist
        h.addConstr(
            eta
            >= float(u @ d)
            + h.qsum(float(w[j] * cap[j]) * y[j] for j in range(m))
        )  # the note of the expert

best, yb, hist = benders()
H = np.array(hist)
plt.plot(H[:, 1], "o-", label="best plan")
plt.plot(H[:, 0], "o-", label="bound of the master")
plt.xlabel("Round")
plt.ylabel("Cost")
plt.legend()
plt.show()
print(
    f"optimum {best:.1f}, open {np.where(yb)[0].tolist()}, rounds {len(hist)} of {2**m} possible designs"
)

def uncapacitated(multi, n=70, m=25, seed=1):
    g = np.random.default_rng(seed)
    cc = np.linalg.norm(
        g.uniform(0, 100, (n, 1, 2)) - g.uniform(0, 100, (1, m, 2)), axis=2
    ) * g.integers(1, 6, (n, 1))
    ff = g.uniform(500, 900, m)
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(m)
    k = n if multi else 1
    eta = h.addVariables(k, lb=0)
    h.addConstr(h.qsum(y[j] for j in range(m)) >= 1)
    ub = np.inf
    for rounds in range(1, 400):
        h.minimize(
            h.qsum(float(ff[j]) * y[j] for j in range(m))
            + h.qsum(eta[i] for i in range(k))
        )
        lb = h.getObjectiveValue()
        o = np.array([h.val(y[j]) > 0.5 for j in range(m)])
        v = cc[:, o].min(1)
        ub = min(ub, ff[o].sum() + v.sum())
        if ub - lb < 1e-4 * ub:
            break
        G = np.maximum(0, v[:, None] - cc)
        if multi:
            [
                h.addConstr(
                    eta[i] + h.qsum(float(G[i, j]) * y[j] for j in range(m))
                    >= float(v[i])
                )
                for i in range(n)
            ]
        else:
            h.addConstr(
                eta[0] + h.qsum(float(G[:, j].sum()) * y[j] for j in range(m))
                >= float(v.sum())
            )
        if not multi and rounds >= 60:
            break
    return rounds, lb, ub

for name, q in [("one cut per round", False), ("one cut per customer", True)]:
    r, lb, ub = uncapacitated(q)
    print(f"{name:22} rounds {r:3}   gap {(ub - lb) / ub:.2%}")

def benders2(mix):
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(m)
    eta = h.addVariable(lb=0)
    h.addConstr(h.qsum(cap[j] * y[j] for j in range(m)) >= float(d.sum()))
    ub = np.inf
    core = np.full(m, 0.8)
    for k in range(1, 300):
        h.minimize(h.qsum(f[j] * y[j] for j in range(m)) + eta)
        lb = h.getObjectiveValue()
        yb = np.array([round(h.val(y[j])) for j in range(m)], float)
        v, u, w = transport(yb)
        ub = min(ub, f @ yb + v)
        if ub - lb < 1e-4 * ub:
            return k, ub
        h.addConstr(
            eta
            >= float(u @ d)
            + h.qsum(float(w[j] * cap[j]) * y[j] for j in range(m))
        )
        if mix:
            _, u, w = transport((1 - mix) * yb + mix * core)
            h.addConstr(
                eta
                >= float(u @ d)
                + h.qsum(float(w[j] * cap[j]) * y[j] for j in range(m))
            )

for q in (0, 0.05, 0.3):
    k, v = benders2(q)
    print(f"share of the core point {q:4.0%}: rounds {k:3}, optimum {v:.1f}")

from itertools import permutations

g = np.random.default_rng(5)
jobs, mach = 14, 3
p = g.integers(2, 7, (jobs, mach))
rel = g.integers(0, 16, jobs)
due = rel + p.max(1) + g.integers(3, 9, jobs)
cost = g.integers(5, 30, (jobs, mach)).astype(float)

def fits(S, k):
    """Can machine k do the jobs in S within their time windows? Dynamic programming over subsets."""
    S = list(S)
    T = {0: 0}
    for _ in S:
        N = {}
        for mask, t in T.items():
            for a, j in enumerate(S):
                if not mask >> a & 1:
                    e = max(t, rel[j]) + p[j, k]
                    if e <= due[j] and e < N.get(mask | 1 << a, 1e9):
                        N[mask | 1 << a] = e
        T = N
        if not T:
            return False
    return True

h = highspy.Highs()
h.silent()
x = h.addBinaries(jobs, mach)
cuts = 0
for j in range(jobs):
    h.addConstr(h.qsum(x[j, k] for k in range(mach)) == 1)
for rounds in range(1, 200):
    h.minimize(
        h.qsum(cost[j, k] * x[j, k] for j in range(jobs) for k in range(mach))
    )
    new = 0
    for k in range(mach):
        S = [j for j in range(jobs) if h.val(x[j, k]) > 0.5]
        if fits(S, k):
            continue
        for j in list(S):
            if not fits([i for i in S if i != j], k):
                S.remove(j)  # still impossible without j: j is not to blame
        for kk in range(mach):
            if not fits(S, kk):
                h.addConstr(h.qsum(x[j, kk] for j in S) <= len(S) - 1)
                new += 1  # the same group may fail on other machines too
    cuts += new
    if not new:
        break
print(
    f"optimal cost {h.getObjectiveValue():.0f} after {rounds} rounds and {cuts} logic cuts;  jobs per machine:",
    [[j for j in range(jobs) if h.val(x[j, k]) > 0.5] for k in range(mach)],
)

g1 = np.linspace(0, 1, 41)
base = np.ones(m)
k = int(np.argmin(c.mean(0)))
val = lambda t: transport(np.where(np.arange(m) == k, t, base))
plt.plot(g1, [val(t)[0] for t in g1], lw=2.5, label="true cost")
for t in (0.05, 0.6):
    v, u, w = val(t)
    plt.plot(g1, v + w[k] * cap[k] * (g1 - t), "--", label=f"cut at {t}")
plt.xlabel("How far is the site open?")
plt.ylabel("Transport cost")
plt.legend()
plt.show()
