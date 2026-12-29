---
title: Location and Network Design
part: 2
time: 60 min
lead: A warehouse stays for twenty years. A wrong place costs money every single day. Location models are the backbone of supply chain design, of hospitals and of fire stations.
goals: Tell p-median, p-center, covering and fixed-charge models apart; Build and solve each of them; Bring in capacity and single sourcing; Think about fairness and competition
---
## Four questions, four models

Try it by hand first.

{{w:fac}}

"Where should we build?" can mean different things. Decide which question you ask.

| Model | Question | Typical use |
|---|---|---|
| **p-median** | place $p$ sites so that the **average** distance is smallest | shops, post offices |
| **p-center** | place $p$ sites so that the **largest** distance is smallest | ambulances, fire stations |
| **Set covering** | how few sites reach everybody within 10 minutes? | emergency service |
| **Maximal covering** | with $p$ sites, how many people can we reach? | limited budgets |
| **Fixed-charge location** | open sites and serve all at the smallest **total cost** | warehouses, plants |

::: story One doctor for five villages
Four villages lie close together, and one small village is far away in the hills. The average says: put the doctor in the middle of the four. The fair view says: move the doctor toward the hills, so that nobody has to walk for five hours. Both answers are correct. They answer different questions.
:::

## One data set, four answers

```python cap="Same towns, same number of sites, different goals"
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
```

Each model is best in its own column. In a study for a city, show all three, and let the decision makers see the trade.

## Fixed-charge location with capacity

Now money. Opening site $j$ costs $f_j$, it can handle $s_j$, and serving town $i$ from $j$ costs $c_{ij}$ per unit.

$$
\begin{aligned}
\min\ & \sum_j f_j y_j + \sum_{i,j} c_{ij} d_i x_{ij}\\
\text{s.t. } & \sum_j x_{ij} = 1 \quad \forall i, \qquad \sum_i d_i x_{ij} \le s_j y_j \quad \forall j, \qquad x_{ij} \le y_j \quad \forall i, j
\end{aligned}
$$

$x_{ij}$ is the share of town $i$ that is served from $j$. If each town must have **one** supplier (single sourcing), make $x_{ij}$ binary. It is easier for the drivers and the accounts, and harder for the solver.

```python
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
```

## The cost curve that everyone should know

More sites mean shorter trips and higher fixed costs. Draw the total, and you see a flat bottom.

```python cap="Total cost against the number of warehouses. The bottom is flat: several numbers are almost equally good"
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
```

The flat bottom is good news. You may choose among several good numbers for other reasons: safety, jobs, or emissions. This is where resilience becomes cheap (Chapter 26).

## Hubs

Airlines and parcel companies do not connect every pair of cities. They collect at **hubs**, move large volumes between hubs at a lower price, and distribute again. In the **hub location problem** the flow from $i$ to $j$ travels $i \to k \to l \to j$, and the middle part has a discount factor $\alpha < 1$. The model of Skorin-Kapov and colleagues uses variables with four indices. It is large, but its relaxation is almost always whole.

## Where do the numbers come from?

- **Distances:** real road distances, not straight lines. The free tools OSRM and OSMnx compute them from OpenStreetMap. In a flat country, roads are about 1.2 to 1.4 times longer than the straight line, and with rivers much more.
- **Demand:** put customers into zones. A few hundred zones are enough for strategy.
- **Fixed costs:** spread the investment over the years with an annuity, so that it can be compared with yearly transport.

```python
def yearly(investment, years, rate):
    return investment * rate / (1 - (1 + rate) ** -years)

print(
    "a warehouse for 20 million taka, 15 years, 9% interest costs",
    round(yearly(20, 15, 0.09), 2),
    "million a year",
)
```

::: warn Mixing time scales
A very common mistake in student papers is to add a one-time building cost to the transport cost of a single day or week. Bring everything to the same period first.
:::

## Going deeper: Lagrangian bounds and congested sites

**A fast bound without an LP solver.** Take the uncapacitated problem, and move the rule "each town is served" into the objective, with a price $\lambda_i$ for each town (Chapter 16 explains the method). The problem falls apart. Each site asks only itself: is it worth opening?

$$L(\lambda) = \sum_i \lambda_i + \sum_j \min\left(0,\; f_j + \sum_i \min(0,\, c_{ij} - \lambda_i)\right)$$

Every $\lambda$ gives a lower bound. We improve the prices step by step: raise the price of towns that nobody serves, and lower it for towns that are served twice.

```python cap="The Lagrangian bound rises, and the best plan falls, until they meet"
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
```

For thousands of towns, this method and its relatives (Erlenkotter's DUALOC, Benders with strong cuts) are much faster than a general solver.

**Congestion.** If an ambulance is on its way, the next caller must wait. Covering models ignore this. The **maximal expected covering** model of Daskin (1983) assumes that each vehicle is busy with probability $\rho$. A second vehicle nearby then adds $(1-\rho)\rho$ of cover, a third $(1-\rho)\rho^2$, and so on. The **hypercube queueing model** of Larson goes further.

**Reliability.** Snyder and Daskin (2005) ask what happens if sites can fail. Each town gets a first, a second and a third site. The plan with the lowest normal cost and the plan with the lowest cost including failures often differ in only one or two sites, and the second is far safer.

**Competition.** If a rival opens shops next year, where should you be today? This is a **leader-follower** problem (Chapter 21).

::: challenge
Extend the fixed-charge model with failures: each open site fails with probability 5%, independently. Assign to each town a primary and a backup site. Draw the trade-off between normal cost and expected failure cost by changing their weights. How many per cent more does a plan cost that halves the failure cost?
:::

::: quiz
Q: A health ministry says "nobody should live more than 30 minutes from a clinic". Which model fits first?
- p-median
+ Set covering
- Hub location
! The question asks for the smallest number of sites that reach everyone within a limit.
Q: Why does single sourcing make the problem harder?
+ The assignment variables must be yes or no
- There are more sites
- The costs become nonlinear
! Shares between 0 and 1 are no longer allowed.
Q: The total cost curve has a flat bottom. What is the practical lesson?
- The model is wrong
- Always open the most sites
+ Several designs are nearly as good, so use other criteria to choose
! A small extra cost can buy speed, safety or lower emissions.
:::

::: try
1. Solve the set covering problem for radii of 10, 15, 20 and 30 km. How many sites are needed?
2. Combine p-median with a rule that no town is farther than 35 km away. What does this fairness cost?
3. The government pays half of the opening costs. How does the best design change?
:::

::: answer
```python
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
```
For question 3, look closely: here the subsidy changes nothing in the design. The state would pay for something that the company does anyway. Economists call this a windfall effect.
:::

::: papers
- S. L. Hakimi (1964), *Optimum Locations of Switching Centers and the Absolute Centers and Medians of a Graph*, Operations Research 12(3).
- R. Church and C. ReVelle (1974), *The maximal covering location problem*, Papers of the Regional Science Association 32.
- L. V. Snyder and M. S. Daskin (2005), *Reliability Models for Facility Location: The Expected Failure Cost Case*, Transportation Science 39(3).
- Book: M. S. Daskin, *Network and Discrete Location*, 2nd edition (Wiley, 2013).
:::
