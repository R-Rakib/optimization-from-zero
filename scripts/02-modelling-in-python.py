# Chapter 2: Building Models in Python
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import pandas as pd

supply = pd.Series(
    {"Bogura": 120, "Dinajpur": 150, "Rajshahi": 100}, dtype=float
)
demand = pd.Series(
    {"Dhaka": 110, "Khulna": 60, "Sylhet": 55, "Barishal": 40, "Cumilla": 70},
    dtype=float,
)
cost = pd.DataFrame(
    [[8, 9, 14, 13, 11], [12, 13, 16, 17, 15], [9, 7, 17, 11, 13]],
    index=supply.index,
    columns=demand.index,
)

def transport(supply, demand, cost):
    h = highspy.Highs()
    h.silent()
    I, J = list(supply.index), list(demand.index)
    x = h.addVariables(I, J, lb=0)
    for i in I:
        h.addConstr(
            h.qsum(x[i, j] for j in J) <= supply[i], name=f"supply_{i}"
        )
    for j in J:
        h.addConstr(
            h.qsum(x[i, j] for i in I) >= demand[j], name=f"demand_{j}"
        )
    h.minimize(h.qsum(cost.loc[i, j] * x[i, j] for i in I for j in J))
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    plan = pd.DataFrame({j: {i: h.val(x[i, j]) for i in I} for j in J})
    return h.getObjectiveValue(), plan

total, plan = transport(supply, demand, cost)
print("cost:", total)
print(plan.round(1).to_string())

# 1. A case that you can solve in your head
s = pd.Series({"A": 10.0})
d = pd.Series({"X": 4.0, "Y": 6.0})
c = pd.DataFrame([[2, 5]], index=["A"], columns=["X", "Y"])
assert transport(s, d, c)[0] == 4 * 2 + 6 * 5

# 2. Moving in one direction must change the result in the expected direction
more = supply.copy()
more["Bogura"] += 20
assert (
    transport(more, demand, cost)[0] <= total + 1e-6
)  # more supply never hurts

# 3. Recompute everything from the plan, without the solver
assert abs((plan * cost).to_numpy().sum() - total) < 1e-6
assert (plan.sum(axis=0) >= demand - 1e-6).all() and (
    plan.sum(axis=1) <= supply + 1e-6
).all()
print("all tests passed")

def soft_transport(supply, demand, cost, penalty=1000):
    h = highspy.Highs()
    h.silent()
    I, J = list(supply.index), list(demand.index)
    x = h.addVariables(I, J, lb=0)
    short = h.addVariables(J, lb=0)
    for i in I:
        h.addConstr(h.qsum(x[i, j] for j in J) <= supply[i])
    for j in J:
        h.addConstr(h.qsum(x[i, j] for i in I) + short[j] >= demand[j])
    h.minimize(
        h.qsum(cost.loc[i, j] * x[i, j] for i in I for j in J)
        + penalty * h.qsum(short[j] for j in J)
    )
    return {j: round(h.val(short[j]), 1) for j in J if h.val(short[j]) > 1e-6}

flood = supply.copy()
flood["Dinajpur"] = 60
print("missing tonnes after a flood:", soft_transport(flood, demand, cost))

import cvxpy as cp
import numpy as np

x = cp.Variable(2, nonneg=True)
A, b, p = (
    np.array([[2, 3], [1, 2]]),
    np.array([120, 70]),
    np.array([450, 700]),
)
problem = cp.Problem(cp.Maximize(p @ x), [A @ x <= b])
print("profit", round(problem.solve(), 2), " plan", x.value.round(2))

# --- optional: Needs the gurobipy package. The free version solves small models. Students can ask for a full academic licence.
# import gurobipy as gp
# 
# m = gp.Model("transport")
# x = m.addVars(supply.index, demand.index, name="x")
# m.addConstrs((x.sum(i, "*") <= supply[i] for i in supply.index), "supply")
# m.addConstrs((x.sum("*", j) >= demand[j] for j in demand.index), "demand")
# m.setObjective(
#     gp.quicksum(
#         cost.loc[i, j] * x[i, j] for i in supply.index for j in demand.index
#     )
# )
# m.optimize()

rng = np.random.default_rng(0)
F, C = rng.uniform(0, 100, (40, 2)), rng.uniform(0, 100, (300, 2))
dist = np.linalg.norm(F[:, None] - C[None], axis=2)
need = rng.integers(5, 20, 300).astype(float)
cap = 1.3 * need.sum() / 40

def solve_pairs(pairs):
    h = highspy.Highs()
    h.silent()
    x = {p: h.addVariable(lb=0, ub=need[p[1]]) for p in pairs}
    by_f, by_c = {}, {}
    for (i, j), v in x.items():
        by_f.setdefault(i, []).append(v)
        by_c.setdefault(j, []).append(v)
    for i, v in by_f.items():
        h.addConstr(h.qsum(v) <= cap)
    for j, v in by_c.items():
        h.addConstr(h.qsum(v) == need[j])
    h.minimize(h.qsum(dist[p] * v for p, v in x.items()))
    return len(pairs), h.getObjectiveValue()

every = [(i, j) for i in range(40) for j in range(300)]
near = [(i, j) for j in range(300) for i in np.argsort(dist[:, j])[:8]]
print("all pairs:    variables %6d, cost %.2f" % solve_pairs(every))
print("8 nearest:    variables %6d, cost %.2f" % solve_pairs(near))

def safe_transport(share):
    h = highspy.Highs()
    h.silent()
    I, J = supply.index, demand.index
    x = h.addVariables(list(I), list(J), lb=0)
    for i in I:
        h.addConstr(h.qsum(x[i, j] for j in J) <= supply[i])
    for j in J:
        h.addConstr(h.qsum(x[i, j] for i in I) >= demand[j])
        for i in I:
            h.addConstr(x[i, j] <= share * demand[j])
    h.minimize(h.qsum(cost.loc[i, j] * x[i, j] for i in I for j in J))
    return h.getObjectiveValue()

for s in (1.0, 0.7, 0.5):
    print(f"at most {s:.0%} from one mill: cost {safe_transport(s):.1f}")
