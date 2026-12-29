# Chapter 21: Game Theory and Bilevel Optimisation
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np
import itertools

A = np.array([[50, 10], [70, 25]])
B = A.T  # rows: carrier 1 (high, low price), columns: carrier 2
names = ["high price", "low price"]

def pure_nash(A, B):
    return [
        (i, j)
        for i, j in itertools.product(*map(range, A.shape))
        if A[i, j] >= A[:, j].max() and B[i, j] >= B[i].max()
    ]

for i, j in pure_nash(A, B):
    print(
        "equilibrium:",
        names[i],
        "/",
        names[j],
        " profits",
        A[i, j],
        B[i, j],
        "   but both high would give",
        A[0, 0],
        B[0, 0],
    )

import highspy

goods = np.array(
    [90.0, 60, 40, 25]
)  # value of the goods at four border roads
catch = np.where(
    np.eye(4) > 0, 0.1 * goods[:, None], goods[:, None]
)  # columns: checked road; rows: smuggler's road. A check lets only 10% through
h = highspy.Highs()
h.silent()
p = h.addVariables(4, lb=0)
v = h.addVariable(lb=0)
h.addConstr(h.qsum(p[j] for j in range(4)) == 1)
rows = [
    h.addConstr(v - h.qsum(float(catch[i, j]) * p[j] for j in range(4)) >= 0)
    for i in range(4)
]
h.minimize(1 * v)
print(
    "check with probability:",
    [round(h.val(p[j]), 2) for j in range(4)],
    "  expected loss",
    round(h.val(v), 1),
)
print("smuggler's best mixture:", [round(h.constrDual(r), 2) for r in rows])
print("always checking the most valuable road: loss", catch[:, 0].max())

nodes = 6
roads = {
    (0, 1): (4, 1),
    (1, 3): (3, 1),
    (3, 5): (4, 1),
    (0, 2): (6, 0),
    (2, 4): (8, 0),
    (4, 5): (7, 0),
    (1, 4): (6, 0),
    (2, 3): (5, 0),
    (0, 5): (24, 0),
}  # (time, toll allowed?)
trips = [(0, 5, 10.0), (1, 5, 6.0), (0, 3, 5.0)]  # from, to, cars

def toll_model(M=40.0):
    h = highspy.Highs()
    h.silent()
    T = {
        a: h.addVariable(lb=0, ub=M if t else 0)
        for a, (_, t) in roads.items()
    }
    income = 0
    flows = []
    for s, d, cars in trips:
        x = {a: h.addBinary() for a in roads}
        pi = h.addVariables(nodes, lb=-M * 3, ub=M * 3)
        w = {a: h.addVariable(lb=0) for a in roads}
        for n in range(nodes):
            h.addConstr(
                h.qsum(v for (i, j), v in x.items() if i == n)
                - h.qsum(v for (i, j), v in x.items() if j == n)
                == int(n == s) - int(n == d)
            )
        for (i, j), (c, t) in roads.items():
            h.addConstr(
                pi[i] - pi[j] <= c + T[i, j]
            )  # no shorter way exists (dual feasible)
            h.addConstr(1 * w[i, j] <= M * x[i, j])
            h.addConstr(1 * w[i, j] <= T[i, j])
            h.addConstr(
                1 * w[i, j] >= T[i, j] - M * (1 - x[i, j])
            )  # w = toll paid
        h.addConstr(
            h.qsum(c * x[a] for a, (c, _) in roads.items())
            + h.qsum(w[a] for a in roads)
            == pi[s] - pi[d]
        )  # primal value = dual value: the way is shortest
        income = income + h.qsum(cars * w[a] for a in roads)
        flows.append(x)
    h.maximize(income)
    return (
        h.getObjectiveValue(),
        {a: round(h.val(v), 2) for a, v in T.items() if roads[a][1]},
        [[a for a in roads if h.val(x[a]) > 0.5] for x in flows],
    )

inc, tolls, ways = toll_model()
print("income", round(inc, 1), " tolls", tolls)
[print("  trip", t[:2], "uses", w) for t, w in zip(trips, ways)]

P = np.array([[0, 0], [10, 2], [11, 3], [2, 9], [-8, 5]])
D = np.linalg.norm(P[:, None] - P[None], axis=2)
firms = [1, 2, 3, 4]
tour = lambda S: float(
    min(
        (
            sum(D[a, b] for a, b in zip((0,) + o, o + (0,)))
            for o in itertools.permutations(S)
        ),
        default=0.0,
    )
)
cost = {
    frozenset(S): tour(S)
    for k in range(5)
    for S in itertools.combinations(firms, k)
}
total = cost[frozenset(firms)]
shap = {
    f: np.mean(
        [
            cost[frozenset(o[: o.index(f) + 1])]
            - cost[frozenset(o[: o.index(f)])]
            for o in itertools.permutations(firms)
        ]
    )
    for f in firms
}
print(
    "alone:  ",
    {f: round(tour((f,)), 1) for f in firms},
    " sum",
    round(sum(tour((f,)) for f in firms), 1),
)
print(
    "Shapley:",
    {f: round(float(s), 1) for f, s in shap.items()},
    " sum",
    round(total, 1),
)
print(
    "no group would leave (core):",
    all(sum(shap[f] for f in S) <= c + 1e-9 for S, c in cost.items()),
)

from scipy.optimize import minimize

def equilibrium(bridge, cars=6.0, social=False):
    """Three ways: S-A-T, S-B-T, and S-A-B-T over the bridge. Times: 10x, x+50, x+10."""
    use = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]])
    a_, b_ = np.array([10, 1, 1, 10, 1.0]), np.array([0, 50, 50, 0, 10.0])
    k = 1.0 if social else 0.5
    r = minimize(
        lambda f: (k * a_ * (use @ f) ** 2 + b_ * (use @ f)).sum(),
        [cars / 2, cars / 2, 0],
        bounds=[(0, None), (0, None), (0, None if bridge else 0)],
        constraints={"type": "eq", "fun": lambda f: f.sum() - cars},
        options={"ftol": 1e-12},
    )
    q = use @ r.x
    return ((a_ * q + b_) * q).sum() / cars, r.x

print("without the bridge: %.1f min per driver" % equilibrium(False)[0])
print(
    "with the bridge:    %.1f min per driver, cars per way"
    % equilibrium(True)[0],
    equilibrium(True)[1].round(1),
)
print(
    "a clever dispatcher, with the bridge: %.1f min"
    % equilibrium(True, social=True)[0]
)

q = [0.0, 0.0]
for k in range(40):
    q[k % 2] = max(0, (90 - q[1 - k % 2]) / 2)
print(
    "each produces",
    round(q[0], 2),
    " price",
    round(100 - sum(q), 2),
    " profit each",
    round((90 - sum(q)) * q[0], 1),
    "  a monopoly would earn",
    45 * 45,
)
print(
    "two cafes:",
    pure_nash(np.array([[3, 0], [0, 2]]), np.array([[2, 0], [0, 3]])),
)
