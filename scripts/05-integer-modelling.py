# Chapter 5: Integer Programming and the Art of Modelling
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np

def new_model(seconds=60):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", float(seconds))
    return h

value = {"A": 9, "B": 5, "C": 7, "D": 4, "E": 8}
money = {"A": 5, "B": 2, "C": 4, "D": 1, "E": 5}
h = new_model()
y = h.addBinaries(list(value))
h.addConstr(h.qsum(money[i] * y[i] for i in value) <= 11)  # budget
h.addConstr(y["A"] + y["E"] <= 1)  # not both
h.addConstr(1 * y["C"] <= y["B"])  # C needs B
h.maximize(h.qsum(value[i] * y[i] for i in value))
print(
    "choose",
    [i for i in value if h.val(y[i]) > 0.5],
    "value",
    h.getObjectiveValue(),
)

machines = {
    "old": (100, 21, 60),
    "medium": (500, 14, 80),
    "new": (1400, 8, 150),
}  # start cost, unit cost, capacity

def produce(demand):
    h = new_model()
    x = h.addVariables(list(machines), lb=0)
    y = h.addBinaries(list(machines))
    for k, (f, c, cap) in machines.items():
        h.addConstr(x[k] <= cap * y[k])
    h.addConstr(h.qsum(x[k] for k in machines) >= demand)
    h.minimize(
        h.qsum(f * y[k] + c * x[k] for k, (f, c, _) in machines.items())
    )
    return {
        k: round(h.val(x[k])) for k in machines if h.val(y[k]) > 0.5
    }, h.getObjectiveValue()

for d in (40, 80, 120, 200):
    print(f"demand {d:3}:", *produce(d))

def factories(M_kind):
    rng = np.random.default_rng(1)
    I, J = range(12), range(30)
    f, c, d = (
        rng.integers(400, 900, 12),
        rng.uniform(1, 20, (12, 30)),
        rng.integers(5, 20, 30),
    )
    h = new_model()
    x = h.addVariables(12, 30, lb=0)
    y = h.addBinaries(12)
    for j in J:
        h.addConstr(h.qsum(x[i, j] for i in I) == int(d[j]))
    for i in I:
        if M_kind == "one big M":
            h.addConstr(h.qsum(x[i, j] for j in J) <= 100_000 * y[i])
        elif M_kind == "smallest M":
            h.addConstr(h.qsum(x[i, j] for j in J) <= int(d.sum()) * y[i])
        else:
            [h.addConstr(x[i, j] <= int(d[j]) * y[i]) for j in J]
    obj = h.qsum(int(f[i]) * y[i] for i in I) + h.qsum(
        c[i, j] * x[i, j] for i in I for j in J
    )
    h.setOptionValue("solve_relaxation", True)
    h.minimize(obj)
    lp = h.getObjectiveValue()
    h.setOptionValue("solve_relaxation", False)
    h.minimize(obj)
    return lp, h.getObjectiveValue()

for kind in ("one big M", "smallest M", "one rule per customer"):
    lp, ip = factories(kind)
    print(
        f"{kind:22} relaxation {lp:7.1f}   true optimum {ip:7.1f}   gap {(ip - lp) / ip:.1%}"
    )

points = [0, 50, 120, 200]
price = [0, 500, 1010, 1450]  # total price with discounts: it bends down

def pay(amount):
    h = new_model()
    lam = h.addVariables(4, lb=0)
    z = h.addBinaries(3)
    h.addConstr(h.qsum(lam[k] for k in range(4)) == 1)
    h.addConstr(h.qsum(z[k] for k in range(3)) == 1)
    for k in range(4):
        h.addConstr(
            1 * lam[k] <= h.qsum(z[p] for p in (k - 1, k) if 0 <= p < 3)
        )  # only neighbours
    h.addConstr(h.qsum(points[k] * lam[k] for k in range(4)) == amount)
    h.minimize(h.qsum(price[k] * lam[k] for k in range(4)))
    return round(h.getObjectiveValue(), 1)

print(
    "price for 25, 50, 85 and 160 units:", [pay(q) for q in (25, 50, 85, 160)]
)

def bins(items, cap, break_symmetry):
    n = len(items)
    h = new_model(20)
    y = h.addBinaries(n)
    x = h.addBinaries(n, n)
    for i in range(n):
        h.addConstr(h.qsum(x[i, b] for b in range(n)) == 1)
    for b in range(n):
        h.addConstr(
            h.qsum(int(items[i]) * x[i, b] for i in range(n)) <= cap * y[b]
        )
    if break_symmetry:
        for b in range(n - 1):
            h.addConstr(1 * y[b] >= y[b + 1])
        for i in range(n):
            for b in range(i + 1, n):
                h.addConstr(
                    1 * x[i, b] <= 0
                )  # item i goes into one of the first i+1 bins
    h.minimize(h.qsum(y[b] for b in range(n)))
    i = h.getInfo()
    return (
        round(h.getObjectiveValue()),
        i.mip_node_count,
        i.simplex_iteration_count,
    )

items = np.random.default_rng(5).integers(20, 60, 16)
for s in (False, True):
    b, nodes, it = bins(items, 100, s)
    print(f"symmetry broken: {str(s):5}  boxes {b}   simplex steps {it}")

from itertools import combinations

def worst_determinant(A, k):
    m, n = A.shape
    return max(
        abs(round(np.linalg.det(A[np.ix_(r, c)])))
        for r in combinations(range(m), k)
        for c in combinations(range(n), k)
    )

T = np.array(
    [
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
        [1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 1],
    ]
)  # transport, 2 x 3
odd = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]])  # a triangle of conflicts
print(
    "transport matrix:",
    [worst_determinant(T, k) for k in (1, 2, 3, 4, 5)],
    "  triangle:",
    [worst_determinant(odd, k) for k in (1, 2, 3)],
)

for a in (0, 1):
    for b in (0, 1):
        r = []
        for sense in ("min", "max"):
            h = new_model()
            w = h.addVariable(lb=0, ub=1)
            h.addConstr(w <= a)
            h.addConstr(w <= b)
            h.addConstr(w >= a + b - 1)
            h.minimize(1 * w) if sense == "min" else h.maximize(1 * w)
            r.append(round(h.val(w)))
        print(a, b, "-> w can only be", set(r))
