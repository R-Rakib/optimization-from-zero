# Chapter 12: Many Goals at Once
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(12)
n, m = 16, 6
C_, S_ = rng.uniform(0, 100, (n, 2)), rng.uniform(5, 95, (m, 2))
D = np.linalg.norm(C_[:, None] - S_[None], axis=2)
dem = rng.integers(5, 25, n).astype(float)
fix = rng.uniform(1500, 4500, m).round()
price, dirt = np.array([0.9, 1.7]), np.array(
    [1.0, 0.25]
)  # diesel, electric: per tonne and km

class Net:
    def __init__(self, seconds=30):
        h = self.h = highspy.Highs()
        h.silent()
        h.setOptionValue("time_limit", float(seconds))
        h.setOptionValue("mip_rel_gap", 1e-7)
        y, x = h.addBinaries(m), h.addBinaries(
            [(i, j, k) for i in range(n) for j in range(m) for k in range(2)]
        )
        for i in range(n):
            h.addConstr(
                h.qsum(x[i, j, k] for j in range(m) for k in range(2)) == 1
            )
            [h.addConstr(x[i, j, 0] + x[i, j, 1] <= y[j]) for j in range(m)]
        self.cost = h.qsum(fix[j] * y[j] for j in range(m)) + h.qsum(
            price[k] * dem[i] * D[i, j] * v for (i, j, k), v in x.items()
        )
        self.co2 = h.qsum(0.2 * fix[j] * y[j] for j in range(m)) + h.qsum(
            dirt[k] * dem[i] * D[i, j] * v for (i, j, k), v in x.items()
        )
        self.y, self.x = y, x

    def value(self, e):
        return float(self.h.val(e))

    def solve(self, objective):
        self.h.minimize(objective)
        return self.value(self.cost), self.value(self.co2)

a, b = Net(), Net()
cheap, clean = a.solve(1 * a.cost), b.solve(1 * b.co2)
print("cheapest plan:  cost %.0f, emissions %.0f" % cheap)
print("cleanest plan:  cost %.0f, emissions %.0f" % clean)

def weighted(k=41):
    out = set()
    s = (clean[0] - cheap[0]), (cheap[1] - clean[1])
    for w in np.linspace(0.001, 0.999, k):
        N = Net()
        c, e = N.solve((w / s[0]) * N.cost + ((1 - w) / s[1]) * N.co2)
        out.add((round(c, 1), round(e, 1)))
    return sorted(out)

W = weighted()
print(len(W), "different points from 41 weights")

def epsilon_front(points=40):
    out, seen = [], set()
    rng_ = cheap[1] - clean[1]
    for eps in np.linspace(cheap[1], clean[1], points):
        N = Net()
        s = N.h.addVariable(lb=0)
        N.h.addConstr(N.co2 + s == float(eps) + 1e-6)
        c, e = N.solve(N.cost - (0.5 / rng_) * s)
        if (round(c, 1), round(e, 1)) not in seen:
            seen.add((round(c, 1), round(e, 1)))
            out.append((c, e))
    return np.array(out)

F = epsilon_front()
Wn = np.array(W)
plt.plot(F[:, 0], F[:, 1], "o", ms=5, label=f"epsilon-constraint ({len(F)})")
plt.plot(
    Wn[:, 0], Wn[:, 1], "x", ms=9, mew=2, label=f"weighted sum ({len(W)})"
)
plt.xlabel("Cost")
plt.ylabel("Emissions")
plt.legend()
plt.show()
k = np.argmax(
    [
        (F[0, 1] - e) / (F[0, 1] - F[-1, 1])
        - (c - F[0, 0]) / (F[-1, 0] - F[0, 0])
        for c, e in F
    ]
)
print(
    f"a good compromise: +{F[k, 0] / F[0, 0] - 1:.0%} cost for {1 - F[k, 1] / F[0, 1]:.0%} less emissions"
)

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize as evolve

class Design(
    Problem
):  # genes: which sites are open, and one switch per customer: diesel or electric
    def __init__(self):
        super().__init__(n_var=m + n, n_obj=2, xl=0, xu=1, vtype=bool)

    def _evaluate(self, X, out, *a, **k):
        F_ = []
        for g in X.astype(bool):
            o = np.where(g[:m])[0]
            if len(o) == 0:
                F_.append([1e6, 1e6])
                continue
            t = dem * D[:, o].min(1)
            e = g[m:].astype(int)
            F_.append(
                [
                    fix[o].sum() + (price[e] * t).sum(),
                    0.2 * fix[o].sum() + (dirt[e] * t).sum(),
                ]
            )
        out["F"] = np.array(F_)

res = evolve(
    Design(),
    NSGA2(
        pop_size=80,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        eliminate_duplicates=True,
    ),
    ("n_gen", 120),
    seed=1,
)
G = res.F[np.argsort(res.F[:, 0])]
plt.plot(F[:, 0], F[:, 1], "o", ms=5, label="exact")
plt.plot(G[:, 0], G[:, 1], ".", ms=6, label="NSGA-II")
plt.xlabel("Cost")
plt.ylabel("Emissions")
plt.legend()
plt.show()
print(
    "best cost   exact %.0f   NSGA-II %.0f" % (F[:, 0].min(), G[:, 0].min())
)
print(
    "best CO2    exact %.0f   NSGA-II %.0f" % (F[:, 1].min(), G[:, 1].min()),
    "   points found:",
    len(G),
)

def hypervolume(P, ref):
    P = np.array(
        sorted(p for p in map(tuple, P) if p[0] < ref[0] and p[1] < ref[1])
    )
    v, y = 0.0, ref[1]
    for c, e in P:
        if e < y:
            v += (ref[0] - c) * (y - e)
            y = e
    return v

lo, hi = F.min(0), F.max(0)
norm = lambda P: (np.asarray(P) - lo) / (hi - lo)
for name, P in [
    ("epsilon-constraint", F),
    ("weighted sum", Wn),
    ("NSGA-II", G),
]:
    print(
        f"{name:20} hypervolume {hypervolume(norm(P), (1.1, 1.1)):.4f}   points {len(P)}"
    )

from itertools import product as cross

r = np.random.default_rng(2)
items = 16
v1, wt = r.integers(10, 60, items), r.integers(10, 60, items)
v2 = 70 - v1 + r.integers(-8, 9, items)
X = np.array(list(cross((0, 1), repeat=items)))
X = X[X @ wt <= wt.sum() // 2]
O = np.unique(np.c_[X @ v1, X @ v2], axis=0)[::-1]
front, top = [], -1
for (
    p
) in (
    O
):  # falling first goal: keep a point when the second goal reaches a new record
    if p[1] > top:
        front.append(tuple(int(t) for t in p))
        top = p[1]
sup = {
    max(front, key=lambda p: w * p[0] + (1 - w) * p[1])
    for w in np.linspace(0, 1, 20_001)
}
print(
    "Pareto points:",
    len(front),
    "   found by 20,001 weights:",
    len(sup),
    "   missed:",
    len(front) - len(sup),
)

hv = []
for s in range(5):
    q = evolve(
        Design(),
        NSGA2(
            pop_size=80,
            sampling=BinaryRandomSampling(),
            crossover=TwoPointCrossover(),
            mutation=BitflipMutation(),
            eliminate_duplicates=True,
        ),
        ("n_gen", 60),
        seed=s,
    )
    hv.append(hypervolume(norm(q.F), (1.1, 1.1)))
print(f"hypervolume {np.mean(hv):.4f} +/- {np.std(hv):.4f}")
N = Net()
u1, u2 = N.h.addVariable(lb=0), N.h.addVariable(lb=0)
N.h.addConstr(N.cost - u1 <= 12000)
N.h.addConstr(N.co2 - u2 <= 5000)
print(
    "goal programme: cost %.0f, emissions %.0f"
    % N.solve(u1 / 12000 + u2 / 5000)
)
