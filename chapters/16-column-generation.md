---
title: Column Generation and Lagrangian Relaxation
part: 3
time: 65 min
lead: A model with a trillion variables can be easy, if you never write most of them down. This is how airlines plan their crews and how the best routing codes work.
goals: Solve the cutting stock problem with column generation; Understand pricing; Use it for vehicle routing; Get strong bounds with Lagrangian relaxation
---
## Cutting paper rolls

A mill has rolls 100 cm wide. Customers want narrow rolls: 45, 36, 31 and 14 cm, in different numbers. Each big roll is cut by a **pattern**, for example "2 × 45" or "1 × 36, 2 × 31". How many big rolls are needed?

With 4 widths there are a few dozen patterns. With 40 narrow widths there can be billions. Let $x_p$ be how often pattern $p$ is used, and $a_{ip}$ the number of pieces of width $i$ in it:

$$\min \sum_p x_p \qquad \text{s.t.}\quad \sum_p a_{ip}x_p \ge d_i \;\;\forall i, \quad x_p \ge 0 \text{ and whole}$$

The number of **rules** is small, only one for each width. By Chapter 3, a corner solution uses at most as many patterns as there are rules. Nearly all patterns are zero. We only have to find the right ones.

## The dialogue

::: story The cook and the market
A cook has five recipes and plans the week. From the plan he learns what each ingredient is worth in his kitchen. With this price list he sends his assistant to the library: "Find a recipe whose ingredients are worth more than its cost." The assistant returns with one, the plan improves, and the price list changes. When the assistant finds nothing, the menu is optimal. He never had to read all the cookbooks.
:::

1. Solve the LP with a few patterns (**restricted master**).
2. Take the dual prices $\pi_i$: the value of one piece of width $i$.
3. **Pricing:** find a pattern whose pieces are worth more than one roll: $\max \sum_i \pi_ia_i$ with $\sum_i w_ia_i \le 100$. This is a small knapsack problem.
4. If its value is greater than 1, add the pattern and go back to 1. If not, the LP is **optimal over all patterns**, also those never seen.

```python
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
```

::: lines
constrDual(r) || The value of one more piece of this width.
value[s] || The best worth that fits into s centimetres.
worth <= 1 + 1e-7 || No pattern in the world is worth more than a roll. The LP is solved.
whole=True || At the end, find the best whole-number plan with the patterns that we have.
:::

The bound and the plan are equal, or differ by one roll. Now a larger case.

```python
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
```

## Vehicle routing with routes as columns

The same idea for routing: each column is a complete route with its true cost.

$$\min \sum_r c_rx_r \qquad \text{s.t.}\quad \sum_{r \ni i} x_r = 1 \;\;\forall i, \quad x_r \in \{0, 1\}$$

This is **set partitioning**. The pricing problem asks: which route costs less than the sum of the prices $\pi_i$ of its customers? It is a shortest path with a capacity limit (Chapter 7). Here is the instance with 14 customers from Chapter 9, for which we already know the optimum.

```python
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
```

The bound of this formulation is very tight, only about 1% below the optimum. That is why it is the heart of all modern exact routing codes. But compare the last number with Chapter 9: the proven optimum was 476.9, and our plan here is a little longer. The next box explains why.

::: warn The final step is not always optimal
Rounding "with the columns that we have" is a heuristic. A route that was useless for the LP may be needed for the best whole-number plan. If plan and LP bound differ, a proof needs **branch and price**: branching, and new columns in every node. If you did not do this, do not write "optimal". Write "within x% of the lower bound".
:::

## Lagrangian relaxation

Another way to make a hard problem fall apart: take the rule that ties everything together, and turn it into a **price**. In the generalised assignment problem, jobs must be assigned to machines with limited hours. The tie is "each job exactly once". With prices $\lambda_i$, each machine solves its own small knapsack.

$$L(\lambda) = \sum_i \lambda_i + \sum_j \min_{x_j \text{ fits on } j} \sum_i (c_{ij} - \lambda_i)x_{ij} \;\le\; \text{optimum}$$

Every $\lambda$ gives a valid lower bound. The best $\lambda$ is found with the **subgradient method**: raise the price of jobs that nobody takes, and lower it for jobs that two machines want.

```python cap="The Lagrangian bound climbs above the LP bound"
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
```

Why is it stronger than the LP? Because each machine's knapsack is solved with **whole** jobs. If the small problems had whole corners by nature, both bounds would be equal. Remember this rule when you decide which constraint to relax: keep something difficult, but solvable, in the subproblem.

## Which decomposition for which problem?

| Structure | Method |
|---|---|
| Few difficult **variables** tie many parts together | Benders (rows are generated) |
| Few **rules** tie many parts together | column generation, Lagrangian |
| Scenarios tied by equal first decisions | Benders, progressive hedging |

Column generation, Dantzig-Wolfe decomposition and Lagrangian relaxation are three views of the same thing: they give the **same bound**. Column generation also gives real plans. The subgradient method needs no LP solver at all.

## Going deeper: stabilisation, dual bounds, and branching

**The dual prices jump.** In early rounds, the prices swing wildly and produce useless columns. **Smoothing** (Wentges, 1997) asks the pricing problem with a mix of the best known prices and the new ones. It costs one line of code.

**A bound at any time.** You do not have to wait until the end. If the best pattern is worth $v^*$, then (Farley, 1990) the LP optimum is at least $z / v^*$, where $z$ is the present LP value. Stop as soon as the rounded-up bound equals the rounded-up value.

```python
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
```

**Branching.** Do not branch on the pattern variables $x_p$: "pattern 7 is forbidden" is hard to respect in the pricing. For routing, the **Ryan-Foster** rule branches on pairs: customers $i$ and $j$ are on the same route, or they are not. Branching on roads works too, because a forbidden road simply disappears from the pricing network.

**State of the art in routing.** Allow routes with small circles, but forbid short ones (**ng-routes**, Baldacci, Mingozzi and Roberti, 2011). Add **rank-1 cuts** with a limited memory. Price from both ends. Fix roads by reduced cost. Each step is a paper, and together they moved the limit from 50 to over 200 customers.

**Crew planning, staff rosters, cutting, ship loading, multi-commodity flow, bin packing:** wherever a solution consists of "a set of complete patterns", think of column generation.

::: challenge
Write a full branch and price for bin packing with Ryan-Foster branching. Test it on 20 random instances with 40 items. In how many cases does the root node already prove the optimum? (The answer will surprise you. Search for "integer round-up property".)
:::

::: quiz
Q: The pricing problem finds no column with a negative reduced cost. What do you know?
+ The LP is optimal over all columns, also those never created
- The whole-number problem is solved
- You need more starting columns
! Every missing column would not help the LP.
Q: How many patterns does a corner solution of the LP use at most?
- As many as there are patterns
+ As many as there are widths
- Exactly one
! One basic variable per rule.
Q: The Lagrangian bound is better than the LP bound when ...
- the prices are positive
+ the subproblem is solved with whole numbers and its LP is not naturally whole
- the subgradient steps are long
! If the relaxed subproblem has whole corners, both bounds are equal.
:::

::: try
1. The mill can also buy rolls 120 cm wide for 1.25 times the price. Add a second pricing problem.
2. In the routing example, create only one new route per round in place of 15. How many rounds do you need?
3. In the Lagrangian example, raise the capacity by 20%. What happens to the difference between the two bounds?
:::

::: answer
```python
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
```
:::

::: papers
- P. C. Gilmore and R. E. Gomory (1961), *A Linear Programming Approach to the Cutting-Stock Problem*, Operations Research 9(6).
- C. Barnhart et al. (1998), *Branch-and-Price: Column Generation for Solving Huge Integer Programs*, Operations Research 46(3).
- M. L. Fisher (1981), *The Lagrangian Relaxation Method for Solving Integer Programming Problems*, Management Science 27(1).
- Book: G. Desaulniers, J. Desrosiers and M. M. Solomon (editors), *Column Generation* (Springer, 2005).
:::
