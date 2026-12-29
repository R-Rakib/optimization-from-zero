---
title: The Travelling Salesman and Vehicle Routing
part: 2
time: 70 min
lead: Parcels, garbage, school buses and vaccines all need routes. Routing is the most studied problem in logistics, and a saving of a few per cent means a lot of money and fuel.
goals: Formulate the travelling salesman problem and add subtour rules; Solve capacitated routing with exact and heuristic methods; Handle time windows and other real rules; Know the benchmarks and the literature
---
## One vehicle, one tour

The **travelling salesman problem** (TSP): visit every city once and return home on the shortest tour. With 20 cities there are about $6 \times 10^{16}$ tours. Try to improve a tour yourself.

{{w:tsp}}

## An exact model

Let $x_{ij} = 1$ if the tour goes along the road between $i$ and $j$. Each city has exactly two roads of the tour.

$$\min \sum_{i<j} c_{ij}x_{ij} \qquad \text{s.t.}\quad \sum_{j} x_{ij} = 2 \;\;\forall i, \quad x_{ij} \in \{0, 1\}$$

Is this enough? Solve it and see: the result falls apart into several small circles, called **subtours**. We must forbid them. For every group $S$ of cities, at least two roads must leave the group:

$$\sum_{i \in S,\, j \notin S} x_{ij} \ge 2 \qquad \forall S \subset V,\; 2 \le |S| \le n - 2$$

There are about $2^n$ such rules. Nobody can write them all down. The trick, invented by Dantzig, Fulkerson and Johnson in 1954 for 49 cities, is to add only those that are broken.

```python cap="First solution with subtours, and the final optimal tour"
import highspy
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

rng = np.random.default_rng(8)
n = 40
P = rng.uniform(0, 100, (n, 2))
D = np.linalg.norm(P[:, None] - P[None], axis=2)

def tsp(D):
    n = len(D)
    h = highspy.Highs()
    h.silent()
    E = [(i, j) for i in range(n) for j in range(i + 1, n)]
    x = {e: h.addBinary() for e in E}
    for i in range(n):
        h.addConstr(
            h.qsum(x[min(i, j), max(i, j)] for j in range(n) if j != i) == 2
        )
    history = []
    rules = 0
    while True:
        h.minimize(h.qsum(D[e] * v for e, v in x.items()))
        edges = [e for e in E if h.val(x[e]) > 0.5]
        history.append((edges, h.getObjectiveValue()))
        parts = list(nx.connected_components(nx.Graph(edges)))
        if len(parts) == 1:
            return history, rules
        for S in parts:
            h.addConstr(
                h.qsum(
                    x[min(i, j), max(i, j)]
                    for i in S
                    for j in range(n)
                    if j not in S
                )
                >= 2
            )
            rules += 1

history, rules = tsp(D)
print(
    "rounds:",
    len(history),
    "  subtour rules used:",
    rules,
    "of about",
    f"{2.0**n:.0e}",
)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4))
for a, (edges, L) in zip(ax, (history[0], history[-1])):
    for i, j in edges:
        a.plot(*P[[i, j]].T, color="C0", lw=1.6)
    a.scatter(*P.T, s=16, color="C1", zorder=3)
    a.set_title(f"length {L:.1f}")
    a.axis("off")
plt.show()
```

A handful of rules out of a trillion were enough. The specialised program **Concorde** has solved instances with 85,900 cities to proven optimality in this spirit.

A shorter but weaker way is the **MTZ** formulation of Miller, Tucker and Zemlin. Each city gets a position $u_i$ in the tour, and $u_j \ge u_i + 1 - n(1 - x_{ij})$. It has few rules and fits into any model. That is why many supply chain papers use it. Its relaxation is poor, so it is practical only for small numbers of stops.

## Many vehicles: the VRP

In the **capacitated vehicle routing problem** (CVRP), trucks start at a depot, each can load $Q$, and customer $i$ needs $q_i$. The decisions are mixed: who goes with whom, and in which order.

::: story Sharing the shopping
Four flatmates divide the shopping of a whole house. Each has one bag. It is silly if two of them walk to the same far market, and it is silly if one of them carries everything. Dividing the shops into groups and finding a good path in each group must be done together. This is what makes vehicle routing harder than the salesman.
:::

The best-known quick method is the **savings algorithm** of Clarke and Wright (1964). Begin with one truck per customer. Joining the routes of $i$ and $j$ saves $s_{ij} = d_{0i} + d_{0j} - d_{ij}$. Join in the order of falling savings, as long as the load allows it.

```python
def cvrp_instance(n=40, Q=60, seed=3):
    r = np.random.default_rng(seed)
    P = np.vstack([[50, 50], r.uniform(0, 100, (n, 2))])
    q = np.r_[0, r.integers(4, 16, n)]
    return P, np.linalg.norm(P[:, None] - P[None], axis=2), q, Q

def length(route, D):
    return sum(D[a, b] for a, b in zip([0] + route, route + [0]))

def savings(D, q, Q):
    n = len(q)
    route = {i: [i] for i in range(1, n)}
    for s, i, j in sorted(
        (
            (D[0, i] + D[0, j] - D[i, j], i, j)
            for i in range(1, n)
            for j in range(i + 1, n)
        ),
        reverse=True,
    ):
        a, b = route[i], route[j]
        if (
            a is b
            or q[a].sum() + q[b].sum() > Q
            or i not in (a[0], a[-1])
            or j not in (b[0], b[-1])
        ):
            continue
        if a[0] == i:
            a = a[::-1]
        if b[-1] == j:
            b = b[::-1]
        for k in a + b:
            route[k] = a + b
        new = a + b
        [route.__setitem__(k, new) for k in new]
    return [list(r) for r in {tuple(r) for r in route.values()}]

def check(routes, q, Q):
    assert sorted(k for r in routes for k in r) == list(
        range(1, len(q))
    ) and all(q[r].sum() <= Q for r in routes)

Pv, Dv, q, Q = cvrp_instance()
R0 = savings(Dv, q, Q)
check(R0, q, Q)
print(
    "trucks",
    len(R0),
    "(at least",
    int(np.ceil(q.sum() / Q)),
    "are needed)   distance",
    round(sum(length(r, Dv) for r in R0), 1),
)
```

## Local search: moves that improve

Now we improve the routes with small changes.

| Move | What it does |
|---|---|
| **2-opt** | turns a part of one route around |
| **Relocate** | moves a customer to another place |
| **Swap** | exchanges two customers |
| **2-opt\*** | exchanges the ends of two routes |

```python cap="Routes after the savings method (left) and after local search (right)"
def improve(routes, D, q, Q):
    R = [r[:] for r in routes]
    better = True
    while better:
        better = False
        for a in range(len(R)):  # 2-opt inside a route
            for i in range(len(R[a])):
                for j in range(i + 1, len(R[a])):
                    new = R[a][:i] + R[a][i : j + 1][::-1] + R[a][j + 1 :]
                    if length(new, D) < length(R[a], D) - 1e-9:
                        R[a] = new
                        better = True
        for a in range(len(R)):  # relocate and swap between routes
            for b in range(len(R)):
                if a == b:
                    continue
                for c in list(R[a]):
                    if c not in R[a]:
                        continue
                    base = length(R[a], D) + length(R[b], D)
                    A1 = [k for k in R[a] if k != c]
                    best = (base - 1e-9, None)
                    if q[R[b]].sum() + q[c] <= Q:
                        for pos in range(len(R[b]) + 1):
                            B1 = R[b][:pos] + [c] + R[b][pos:]
                            v = length(A1, D) + length(B1, D)
                            best = min(
                                best, (v, (A1, B1)), key=lambda t: t[0]
                            )
                    for e in R[b]:
                        if (
                            q[R[a]].sum() - q[c] + q[e] <= Q
                            and q[R[b]].sum() - q[e] + q[c] <= Q
                        ):
                            A2, B2 = [e if k == c else k for k in R[a]], [
                                c if k == e else k for k in R[b]
                            ]
                            v = length(A2, D) + length(B2, D)
                            best = min(
                                best, (v, (A2, B2)), key=lambda t: t[0]
                            )
                    if best[1]:
                        R[a], R[b] = best[1]
                        better = True
        R = [r for r in R if r]
    return R

R1 = improve(R0, Dv, q, Q)
check(R1, q, Q)
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6))
for a, R in zip(ax, (R0, R1)):
    for k, r in enumerate(R):
        a.plot(*Pv[[0] + r + [0]].T, "o-", ms=4, lw=1.6, color=f"C{k % 6}")
    a.scatter(*Pv[0], marker="s", s=90, color="black", zorder=4)
    a.axis("off")
    a.set_title(f"{len(R)} trucks, {sum(length(r, Dv) for r in R):.1f} km")
plt.show()
```

Local search stops when no single move helps. It may still be far from the best plan. Chapter 14 shows how to escape from such traps.

## Use a strong tool

Google's **OR-Tools** has a routing library with many rules built in: capacities, time windows, breaks, pickups and deliveries, several depots. For research on standard problems, also know **PyVRP**, a modern open solver, and **HGS-CVRP** by Vidal, which are close to the state of the art.

```python
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

def ortools_vrp(D, q, Q, trucks, windows=None, service=0, seconds=5):
    m = pywrapcp.RoutingIndexManager(len(D), trucks, 0)
    r = pywrapcp.RoutingModel(m)
    I = (D * 100).round().astype(int)
    t = r.RegisterTransitCallback(
        lambda a, b: int(I[m.IndexToNode(a), m.IndexToNode(b)])
    )
    r.SetArcCostEvaluatorOfAllVehicles(t)
    d = r.RegisterUnaryTransitCallback(lambda a: int(q[m.IndexToNode(a)]))
    r.AddDimensionWithVehicleCapacity(d, 0, [int(Q)] * trucks, True, "load")
    if windows is not None:
        tt = r.RegisterTransitCallback(
            lambda a, b: int(
                I[m.IndexToNode(a), m.IndexToNode(b)]
                + 100 * service * (m.IndexToNode(a) > 0)
            )
        )
        r.AddDimension(tt, 10**6, 10**6, False, "time")
        T = r.GetDimensionOrDie("time")
        for i, (lo, hi) in enumerate(windows):
            if i:
                T.CumulVar(m.NodeToIndex(i)).SetRange(
                    int(100 * lo), int(100 * hi)
                )
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    p.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    p.time_limit.FromSeconds(seconds)
    s = r.SolveWithParameters(p)
    if s is None:
        return None
    out = []
    for v in range(trucks):
        i, w = r.Start(v), []
        while not r.IsEnd(i):
            i = s.Value(r.NextVar(i))
            w.append(m.IndexToNode(i))
        if len(w) > 1:
            out.append(w[:-1])
    return out

R2 = ortools_vrp(Dv, q, Q, 9)
check(R2, q, Q)
for name, R in [
    ("savings", R0),
    ("+ local search", R1),
    ("OR-Tools, 5 s", R2),
]:
    print(
        f"{name:15} {len(R)} trucks  {sum(length(r, Dv) for r in R):7.1f} km"
    )
```

## Real life adds rules

| Name | Extra rule |
|---|---|
| VRPTW | each customer has a **time window** |
| MDVRP | several depots |
| PDVRP | pick up here, deliver there |
| PVRP | visits over a week with patterns |
| HFVRP | different kinds of vehicles |
| EVRP | electric vehicles must charge |
| IRP | routing **and** stock decided together |
| Pollution-routing | fuel depends on load and speed |

What does it cost to promise narrow time windows?

```python
rw = np.random.default_rng(0)
centre = rw.uniform(60, 300, len(q))
for width in (400, 120, 60):
    win = [(0, 0)] + [
        (max(0, c - width / 2), c + width / 2) for c in centre[1:]
    ]
    R = ortools_vrp(Dv, q, Q, 16, win, service=5, seconds=5)
    print(
        f"windows of {width:3} minutes: {len(R):2} trucks, {sum(length(r, Dv) for r in R):7.1f} km"
    )
```

A promise that costs the sales team nothing costs the drivers many kilometres and an extra truck. Such a table is a strong **managerial insight** for a paper.

::: warn A small surprise
With very wide windows, the distance is a little **shorter** than in the run without windows. That cannot be a real effect, because a rule never helps. It shows that OR-Tools is a heuristic here: another start, another result. When you compare settings, repeat the runs (Chapter 34).
:::

## Measuring quality

Report the **gap to the best known solution** on public instances: CVRPLIB for capacitated problems, Solomon for time windows. Then add your own realistic instances. The average driven distance is not everything. Look also at the balance between drivers, the number of trucks, and stability from day to day.

## Going deeper: a proof for vehicle routing

**Two-index formulation.** For every group $S$ of customers, let $k(S) = \lceil q(S)/Q \rceil$ be the number of trucks that it needs at least. Then at least $2k(S)$ roads must cross its border. This is the **rounded capacity inequality**. It forbids subtours and overloads in one stroke. We add it when it is broken.

```python
def cvrp_exact(D, q, Q, seconds=60):
    n = len(q)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", float(seconds))
    E = [(i, j) for i in range(n) for j in range(i + 1, n)]
    x = {
        (i, j): h.addVariable(
            lb=0, ub=2 if i == 0 else 1, type=highspy.HighsVarType.kInteger
        )
        for i, j in E
    }
    key = lambda i, j: (min(i, j), max(i, j))
    cuts = 0
    for i in range(1, n):
        h.addConstr(h.qsum(x[key(i, j)] for j in range(n) if j != i) == 2)
    h.addConstr(
        h.qsum(x[0, j] for j in range(1, n))
        >= 2 * float(np.ceil(q.sum() / Q))
    )
    while True:
        h.minimize(h.qsum(D[e] * v for e, v in x.items()))
        G = nx.Graph([e for e in E if e[0] and h.val(x[e]) > 0.5])
        G.add_nodes_from(range(1, n))
        bad = []
        for S in nx.connected_components(G):
            S = list(S)
            cross = sum(
                h.val(x[key(i, j)]) for i in S for j in range(n) if j not in S
            )
            need = 2 * np.ceil(q[S].sum() / Q)
            if cross < need - 1e-6:
                bad.append((S, need))
        if not bad:
            return h.getObjectiveValue(), cuts
        for S, need in bad:
            h.addConstr(
                h.qsum(
                    x[key(i, j)] for i in S for j in range(n) if j not in S
                )
                >= float(need)
            )
            cuts += 1

Ps, Ds, qs, Qs = cvrp_instance(n=14, Q=45, seed=11)
opt, cuts = cvrp_exact(Ds, qs, Qs)
heur = improve(savings(Ds, qs, Qs), Ds, qs, Qs)
print(
    f"14 customers: proven optimum {opt:.1f} with {cuts} capacity cuts; savings + local search {sum(length(r, Ds) for r in heur):.1f}"
)
```

**Set partitioning.** Imagine a list of **all** possible routes. Choose some so that each customer is on exactly one. This model has a very strong relaxation and astronomically many columns. Column generation (Chapter 16) creates only the useful ones. Together with cuts it is called **branch-price-and-cut**. The best codes, such as VRPSolver, prove optimality for many instances with about 200 customers.

**Rich questions for research.** Stochastic demand and travel times, crowdsourced drivers, drones with trucks, equity among districts, and **data-driven zones** that drivers accept. In the Amazon Last Mile challenge of 2021, teams had to learn from experienced drivers, whose routes differed from the shortest ones for good reasons.

::: challenge
Take the garbage collection of a small town. Bins fill at different speeds, and a truck must empty itself at the landfill in the middle of the day. Write a model with a fill level for each bin and day, decide which bins to visit on which day, and compare it with fixed weekly tours. This is a **waste collection inventory routing** problem.
:::

::: quiz
Q: Why does the simple model with "two roads per city" fail?
- It has too many rules
+ It allows several separate circles
- It does not minimise the distance
! Every city can have two roads although the tour falls apart.
Q: The MTZ formulation is popular in papers because ...
- it is the strongest known formulation
+ it is short and easy to add to other models
- it needs no binary variables
! It is easy, but weak. For more than a few dozen stops, use other methods.
Q: What is the "saving" of joining customers i and j?
+ $d_{0i} + d_{0j} - d_{ij}$
- $d_{ij}$
- $d_{0i} - d_{0j}$
! Two trips to the depot are replaced by one direct road.
:::

::: try
1. Change the truck capacity from 60 to 40 and to 100. How do the number of trucks and the distance react?
2. Add the move 2-opt* to `improve`: exchange the ends of two routes.
3. Look up CVRPLIB, choose one instance, and note its best known solution. How close does OR-Tools get in 60 seconds?
:::

::: answer
```python
for cap in (40, 60, 100):
    R = improve(savings(Dv, q, cap), Dv, q, cap)
    print(
        f"capacity {cap:3}: {len(R):2} trucks, {sum(length(r, Dv) for r in R):7.1f} km"
    )
```
A larger truck saves kilometres, but the saving becomes smaller and smaller, while the truck itself becomes more expensive. This is a typical study for a fleet decision.
:::

::: papers
- G. Dantzig, R. Fulkerson and S. Johnson (1954), *Solution of a Large-Scale Traveling-Salesman Problem*, Operations Research 2(4).
- G. Clarke and J. W. Wright (1964), *Scheduling of Vehicles from a Central Depot to a Number of Delivery Points*, Operations Research 12(4).
- T. Vidal (2020), [*Hybrid Genetic Search for the CVRP: Open-Source Implementation and SWAP\* Neighborhood*](https://arxiv.org/abs/2012.10384).
- Book: P. Toth and D. Vigo (editors), *Vehicle Routing: Problems, Methods, and Applications*, 2nd edition (SIAM, 2014).
:::
