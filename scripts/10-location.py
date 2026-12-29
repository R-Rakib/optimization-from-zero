# Chapter 10: Location and Network Design
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(6)
n = 45
towns = np.vstack(
    [
        rng.normal([30, 60], 11, (28, 2)),
        rng.normal([70, 30], 9, (13, 2)),
        rng.uniform(75, 98, (4, 2)),
    ]
)
people = rng.integers(2, 40, n).astype(float)
sites = towns[rng.choice(n, 18, replace=False)] + rng.normal(0, 2, (18, 2))
D = np.linalg.norm(towns[:, None] - sites[None], axis=2)
I, J = range(n), range(18)

def place(kind, p=4, radius=18):
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(18)
    h.addConstr(h.qsum(y[j] for j in J) == p)
    if kind == "cover":
        z = h.addVariables(n, lb=0, ub=1)
        for i in I:
            h.addConstr(
                1 * z[i] <= h.qsum(y[j] for j in J if D[i, j] <= radius)
            )
        h.maximize(h.qsum(people[i] * z[i] for i in I))
    else:
        x = h.addVariables(n, 18, lb=0)
        for i in I:
            h.addConstr(h.qsum(x[i, j] for j in J) == 1)
            for j in J:
                h.addConstr(1 * x[i, j] <= y[j])
        if kind == "median":
            h.minimize(
                h.qsum(people[i] * D[i, j] * x[i, j] for i in I for j in J)
            )
        else:
            r = h.addVariable(lb=0)
            [
                h.addConstr(r >= h.qsum(D[i, j] * x[i, j] for j in J))
                for i in I
            ]
            h.minimize(1 * r)
    return [j for j in J if h.val(y[j]) > 0.5]

fig, ax = plt.subplots(1, 3, figsize=(8.6, 2.9))
for a, kind in zip(ax, ("median", "center", "cover")):
    o = place(kind)
    near = D[:, o].min(axis=1)
    a.scatter(*towns.T, s=people * 1.6, color="C0", alpha=0.6)
    a.scatter(*sites[o].T, marker="s", s=80, color="C1", edgecolor="black")
    a.set_title(kind)
    a.axis("off")
    print(
        f"{kind:7} average distance {np.average(near, weights=people):5.1f}   farthest town {near.max():5.1f}   people within 18 km {people[near <= 18].sum() / people.sum():.0%}"
    )
plt.show()

f = rng.integers(900, 1800, 18).astype(float)
cap = rng.integers(150, 330, 18).astype(float)

def fixed_charge(single=False, factor=1.0):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 40.0)
    y = h.addBinaries(18)
    x = h.addBinaries(n, 18) if single else h.addVariables(n, 18, lb=0)
    for i in I:
        h.addConstr(h.qsum(x[i, j] for j in J) == 1)
        [h.addConstr(1 * x[i, j] <= y[j]) for j in J]
    for j in J:
        h.addConstr(h.qsum(people[i] * x[i, j] for i in I) <= cap[j] * y[j])
    h.minimize(
        h.qsum(factor * f[j] * y[j] for j in J)
        + h.qsum(0.6 * people[i] * D[i, j] * x[i, j] for i in I for j in J)
    )
    return (
        h.getObjectiveValue(),
        [j for j in J if h.val(y[j]) > 0.5],
        h.getInfo().mip_gap,
    )

for s in (False, True):
    v, o, g = fixed_charge(s)
    print(
        f"single sourcing {str(s):5}: cost {v:8.1f}, sites {o}, gap {g:.1%}"
    )

def with_p(p):
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(18)
    x = h.addVariables(n, 18, lb=0)
    h.addConstr(h.qsum(y[j] for j in J) == p)
    for i in I:
        h.addConstr(h.qsum(x[i, j] for j in J) == 1)
        [h.addConstr(1 * x[i, j] <= y[j]) for j in J]
    h.minimize(
        h.qsum(f[j] * y[j] for j in J)
        + h.qsum(0.6 * people[i] * D[i, j] * x[i, j] for i in I for j in J)
    )
    fix = sum(f[j] for j in J if h.val(y[j]) > 0.5)
    return fix, h.getObjectiveValue() - fix

ps = range(1, 11)
C = np.array([with_p(p) for p in ps])
tot = C.sum(1)
plt.plot(ps, C[:, 0], "o--", label="opening")
plt.plot(ps, C[:, 1], "o--", label="transport")
plt.plot(ps, tot, "o-", lw=2.5, label="total")
plt.xlabel("Warehouses")
plt.ylabel("Cost")
plt.legend()
plt.show()
b = int(np.argmin(tot))
print(
    "best number:",
    ps[b],
    "  within 5% of the best:",
    [p for p, v in zip(ps, tot) if v <= 1.05 * tot[b]],
)

def yearly(investment, years, rate):
    return investment * rate / (1 - (1 + rate) ** -years)

print(
    "a warehouse for 20 million taka, 15 years, 9% interest costs",
    round(yearly(20, 15, 0.09), 2),
    "million a year",
)

cst = 0.6 * people[:, None] * D
lam = np.sort(cst, axis=1)[:, 1].copy()
lb, ub, hist, theta = -np.inf, np.inf, [], 1.5
stall = 0
for k in range(300):
    red = f + np.minimum(0, cst - lam[:, None]).sum(0)
    op = red < 0
    L = lam.sum() + red[op].sum()
    served = ((cst < lam[:, None]) & op).sum(1)
    if L > lb + 1e-9:
        lb, stall = L, 0
    else:
        stall += 1
    o = np.where(op)[0] if op.any() else np.array([red.argmin()])
    ub = min(
        ub, f[o].sum() + cst[:, o].min(1).sum()
    )  # repair: serve each town from the nearest open site
    if stall > 12:
        theta, stall = theta / 2, 0
    g = 1 - served
    hist.append((lb, ub))
    if (g**2).sum() == 0:
        break
    lam = np.maximum(0, lam + theta * (1.02 * ub - L) / (g**2).sum() * g)
Hh = np.array(hist)
plt.plot(Hh[:, 1], label="best plan")
plt.plot(Hh[:, 0], label="lower bound")
plt.xlabel("Step")
plt.ylabel("Cost")
plt.legend()
plt.show()
print(
    f"bound {lb:.1f}, plan {ub:.1f}, gap {(ub - lb) / ub:.2%};  exact optimum {tot.min():.1f}"
)

for rad in (10, 15, 20, 30):
    reach = [[j for j in J if D[i, j] <= rad] for i in I]
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(18)
    alone = sum(1 for r in reach if not r)
    for r in reach:
        if r:
            h.addConstr(h.qsum(y[j] for j in r) >= 1)
    h.minimize(h.qsum(y[j] for j in J))
    print(
        f"radius {rad}: {h.getObjectiveValue():.0f} sites, towns that no site can reach: {alone}"
    )
print(
    "full price:",
    fixed_charge()[1],
    "  half price:",
    fixed_charge(factor=0.5)[1],
)
