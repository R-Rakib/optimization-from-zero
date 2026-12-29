---
title: Production Planning and Lot Sizing
part: 4
time: 65 min
lead: What to make, how much, and in which week? Factories answer this question every Monday. The mathematics behind it is a perfect school for strong models.
goals: Build an aggregate plan; Explode a bill of materials; Model capacitated lot sizing in weak and strong ways; Plan with a rolling horizon
---
## Three levels of planning

| Level | Horizon | Decisions |
|---|---|---|
| **Aggregate planning** (S&OP) | 6 to 18 months | workforce, overtime, seasonal stock |
| **Master schedule, MRP** | weeks to months | which product in which week, which parts |
| **Scheduling** (Chapter 8) | hours to days | which machine, which order |

Each level gives limits to the one below. If the top promises too much, the bottom suffers.

## The aggregate plan

Demand has a season. The factory can follow it (**chase**: hire and fire), or produce evenly and store (**level**), or mix. An LP finds the mixture.

```python cap="Stock is built before the season, as the model decided by itself"
import highspy
import numpy as np
import matplotlib.pyplot as plt

dem = np.array(
    [820, 760, 900, 1150, 1500, 1900, 2150, 1850, 1300, 950, 800, 780.0]
)
T = range(12)

def aggregate(hire_cost=900.0, fire_cost=1500.0, whole=True):
    h = highspy.Highs()
    h.silent()
    kind = (
        highspy.HighsVarType.kInteger
        if whole
        else highspy.HighsVarType.kContinuous
    )
    W, H, F = [[h.addVariable(lb=0, type=kind) for _ in T] for _ in range(3)]
    P, O, S = [[h.addVariable(lb=0) for _ in T] for _ in range(3)]
    for t in T:
        h.addConstr(
            1 * W[t] == (W[t - 1] if t else 30) + H[t] - F[t]
        )  # workers
        h.addConstr(P[t] <= 40 * W[t])
        h.addConstr(O[t] <= 10 * W[t])  # regular time and overtime
        h.addConstr(
            (S[t - 1] if t else 100) + P[t] + O[t] - S[t] == dem[t]
        )  # stock
    h.addConstr(1 * S[11] >= 100)
    h.minimize(
        h.qsum(
            600 * W[t]
            + hire_cost * H[t]
            + fire_cost * F[t]
            + 4 * P[t]
            + 13 * O[t]
            + 3 * S[t]
            for t in T
        )
    )
    g = lambda v: np.array([h.val(q) for q in v])
    return h.getObjectiveValue(), g(W), g(P), g(O), g(S)

c, W, P, O, S = aggregate()
plt.bar(T, P, label="regular")
plt.bar(T, O, bottom=P, label="overtime")
plt.plot(T, dem, "o-", color="black", label="demand")
plt.plot(T, S, "s--", color="C3", label="stock")
plt.xlabel("Month")
plt.legend(ncol=2)
plt.show()
print("workers per month:", W.astype(int).tolist(), " cost", round(c))
print(
    "if hiring and firing cost three times as much:",
    aggregate(2700.0, 4500.0)[1].astype(int).tolist(),
)
```

## Exploding a product: MRP

A bicycle needs two wheels, and each wheel needs 36 spokes. **Material requirements planning** calculates backwards from the finished product: how many parts, and when must they be ordered?

```python
bom = {
    "bike": [("frame", 1), ("wheel", 2)],
    "wheel": [("rim", 1), ("spoke", 36)],
    "frame": [("tube", 5)],
}
lead = {"bike": 1, "wheel": 1, "frame": 2, "rim": 3, "spoke": 1, "tube": 2}
stock = {"wheel": 30, "spoke": 500, "frame": 10}
lot = {"spoke": 1000, "tube": 100}

def mrp(product, need, weeks=9):
    gross = {k: np.zeros(weeks) for k in lead}
    gross[product][:] = need
    order = ["bike", "frame", "wheel", "rim", "spoke", "tube"]
    plan = {}
    for item in order:  # parents before children
        have = stock.get(item, 0)
        rel = np.zeros(weeks)
        for t in range(weeks):
            net = gross[item][t] - have
            if net > 0:
                q = np.ceil(net / lot.get(item, 1)) * lot.get(item, 1)
                start = t - lead[item]
                have += q
                if start < 0:
                    print(
                        f"  too late: {item} for week {t + 1} should have been started {-start} week(s) before the plan begins"
                    )
                else:
                    rel[start] += q
            have -= gross[item][t]
        plan[item] = rel
        for child, k in bom.get(item, []):
            gross[child] += k * rel
    return plan

for k, v in mrp("bike", [0, 0, 0, 0, 0, 0, 0, 40, 25]).items():
    print(f"{k:6}", v.astype(int))
```

MRP is simple and lives in every ERP system. Its great weakness: it ignores **capacity**. It happily plans 200 hours of work into a 40-hour week. This is why we need optimisation.

## Capacitated lot sizing

Changing a machine from one product to another costs time and money. So we produce in **lots** and store. The **CLSP** (capacitated lot-sizing problem) is the central model:

$$
\begin{aligned}
\min\ & \sum_{i,t} (f_iy_{it} + h_is_{it})\\
\text{s.t. } & s_{i,t-1} + x_{it} = d_{it} + s_{it}\\
& \sum_i (a_ix_{it} + b_iy_{it}) \le C_t, \qquad x_{it} \le M_{it}\,y_{it}
\end{aligned}
$$

In Chapter 6 we saw that the last rule makes the relaxation weak. In the relaxation, a tiny production needs only a tiny piece of a setup. Two cures:

**(l, S) inequalities** (Barany, Van Roy and Wolsey, 1984). For a product and weeks $1..l$, and any set $S$ of these weeks:

$$\sum_{t \in S} x_{t} \le \sum_{t \in S} \Big(\sum_{k=t}^{l} d_k\Big) y_t + s_l$$

In words: what you produce in week $t$ for the demand up to week $l$ needs a **complete** setup, and the rest is still in stock at the end of week $l$.

**Facility location reformulation** (Krarup and Bilde, 1977). This is the most beautiful trick. Regard each production week as a "warehouse" and each demand week as a "customer". The variable $w_{tk}$ is the share of the demand of week $k$ that is produced in week $t$. Then $w_{tk} \le y_t$ is tight. More variables, and a much better bound.

```python
def data(N=6, T=12, seed=1, tight=1.15):
    r = np.random.default_rng(seed)
    d = r.integers(20, 120, (N, T)).astype(float)
    d[r.random((N, T)) < 0.2] = 0
    f = r.integers(150, 500, N).astype(float)
    hc = r.uniform(0.5, 2, N).round(2)
    b = r.integers(8, 25, N).astype(float)
    C = (
        d.sum(0).cumsum() / np.arange(1, T + 1)
    ).max() * tight + b.sum() * 0.5
    return d, f, hc, b, float(round(C))

def clsp(kind, inst, relax=False, seconds=15.0):
    d, f, hc, b, C = inst
    N, T = d.shape
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("solve_relaxation", relax)
    y = h.addBinaries(N, T)
    if kind == "location":
        w = {
            (i, t, k): h.addVariable(lb=0)
            for i in range(N)
            for k in range(T)
            if d[i, k] > 0
            for t in range(k + 1)
        }
        for i in range(N):
            for k in range(T):
                if d[i, k] > 0:
                    h.addConstr(h.qsum(w[i, t, k] for t in range(k + 1)) == 1)
                    [
                        h.addConstr(1 * w[i, t, k] <= y[i, t])
                        for t in range(k + 1)
                    ]
        use = lambda t: h.qsum(
            d[i, k] * v for (i, u, k), v in w.items() if u == t
        )
        hold = h.qsum(
            hc[i] * (k - t) * d[i, k] * v for (i, t, k), v in w.items()
        )
    else:
        x, s = h.addVariables(N, T, lb=0), h.addVariables(N, T, lb=0)
        for i in range(N):
            for t in range(T):
                h.addConstr(
                    (s[i, t - 1] if t else 0) + x[i, t] - s[i, t] == d[i, t]
                )
                h.addConstr(1 * x[i, t] <= float(d[i, t:].sum()) * y[i, t])
        use = lambda t: h.qsum(x[i, t] for i in range(N))
        hold = h.qsum(hc[i] * s[i, t] for i in range(N) for t in range(T))
    for t in range(T):
        h.addConstr(use(t) + h.qsum(b[i] * y[i, t] for i in range(N)) <= C)
    h.minimize(
        h.qsum(f[i] * y[i, t] for i in range(N) for t in range(T)) + hold
    )
    q = h.getInfo()
    return (
        h.getObjectiveValue(),
        q.mip_gap,
        q.mip_node_count,
        np.array(
            [[round(h.val(y[i, t])) for t in range(T)] for i in range(N)]
        ),
    )

inst = data()
opt = clsp("location", inst, seconds=30.0)[0]
for k in ("standard", "location"):
    lp = clsp(k, inst, True)[0]
    v, g, nodes, _ = clsp(k, inst)
    print(
        f"{k:9} LP bound {lp:7.0f} ({1 - lp / opt:.0%} below the optimum)   best plan {v:6.0f}   remaining gap {g:.2%}   nodes {nodes}"
    )
```

Same problem, same solver, same optimum. The formulation makes the difference between a wide and a narrow starting gap.

## The real factory

Add what your factory needs, and nothing more.

- **Setup carry-over:** the machine keeps its state over the weekend. A first lot on Monday may need no setup.
- **Sequence-dependent setups:** from white to black is quick, from black to white is slow. Lot sizing meets the travelling salesman.
- **Backorders:** late delivery at a price.
- **Several levels:** the parts must be ready before the product.
- **Remanufacturing:** returned products as a second source (Chapter 25).
- **Energy tariffs and emission limits** per period.

## Rolling horizon

Nobody executes a 12-week plan. You plan 12 weeks, do the first, look at the new demand, and plan again. Two problems appear. The plan is **nervous**: it changes every week, and the suppliers go mad. And the end of the horizon behaves strangely, because the model thinks the world ends in week 12.

::: key Tame the rolling horizon
Freeze the first weeks (**frozen zone**). Put a price on changes. Give the final stock a value, or plan a few weeks more than you need. And measure the **total** cost over many weeks, not the cost of the plans.
:::

```python
def rolling(H, weeks=30, reps=6, noise=0.25, N=4):
    out = []
    for q in range(reps):
        d, f, hc, b, C = data(N, weeks + 12, seed=50 + q, tight=1.5)
        r = np.random.default_rng(q)
        real = np.maximum(0, d * (1 + r.normal(0, noise, d.shape))).round()
        st, cost, late = np.zeros(N), 0.0, 0.0
        for t in range(weeks):
            h = highspy.Highs()
            h.silent()
            h.setOptionValue("mip_rel_gap", 0.005)
            h.setOptionValue("time_limit", 2.0)
            y, x, s, u = (
                h.addBinaries(N, H),
                h.addVariables(N, H, lb=0),
                h.addVariables(N, H, lb=0),
                h.addVariables(N, H, lb=0),
            )
            fc = np.c_[real[:, t], d[:, t + 1 : t + H]]
            for i in range(N):
                for k in range(H):
                    h.addConstr(
                        (s[i, k - 1] - u[i, k - 1] if k else float(st[i]))
                        + x[i, k]
                        - s[i, k]
                        + u[i, k]
                        == float(fc[i, k])
                    )
                    h.addConstr(
                        1 * x[i, k]
                        <= float(fc[i].sum() + max(0, -st[i]) + 1) * y[i, k]
                    )
            for k in range(H):
                h.addConstr(
                    h.qsum(x[i, k] + b[i] * y[i, k] for i in range(N)) <= C
                )
            h.minimize(
                h.qsum(
                    f[i] * y[i, k] + hc[i] * s[i, k] + 30 * u[i, k]
                    for i in range(N)
                    for k in range(H)
                )
            )
            on = np.array([round(h.val(y[i, 0])) for i in range(N)])
            st = (
                st + np.array([h.val(x[i, 0]) for i in range(N)]) - real[:, t]
            )
            cost += (
                f @ on
                + hc @ np.maximum(st, 0)
                + 30 * np.maximum(-st, 0).sum()
            )
            late += np.maximum(-st, 0).sum()
        out.append(cost / weeks)
    return np.mean(out)

for H in (1, 2, 4, 8):
    print(
        f"looking {H} week(s) ahead: average cost per week {rolling(H):7.1f}"
    )
```

Looking one week ahead is blind. After that, each further week helps less and less. The right horizon is about two or three times the usual distance between two lots.

## Going deeper: relax and fix

For large cases, a classic matheuristic walks through time. Make the first block of weeks whole, relax the rest, solve, fix the first block, and move on. Then improve with **fix and optimise**: free one product, or a few weeks, at a time.

```python
def relax_fix(inst, block=4, seconds=4.0):
    d, f, hc, b, C = inst
    N, T = d.shape
    done = {}
    I = highspy.HighsVarType

    def solve(free, relaxed, start):
        h = highspy.Highs()
        h.silent()
        h.setOptionValue("time_limit", seconds)
        h.setOptionValue("mip_rel_gap", 1e-3)
        y = {
            (i, t): h.addVariable(
                lb=(
                    0
                    if (i, t) in free or (i, t) in relaxed
                    else float(start[i, t])
                ),
                ub=(
                    1
                    if (i, t) in free or (i, t) in relaxed
                    else float(start[i, t])
                ),
                type=I.kContinuous if (i, t) in relaxed else I.kInteger,
            )
            for i in range(N)
            for t in range(T)
        }
        w = {
            (i, t, k): h.addVariable(lb=0)
            for i in range(N)
            for k in range(T)
            if d[i, k] > 0
            for t in range(k + 1)
        }
        miss = {
            (i, k): h.addVariable(lb=0)
            for i in range(N)
            for k in range(T)
            if d[i, k] > 0
        }
        for i, k in miss:
            h.addConstr(
                h.qsum(w[i, t, k] for t in range(k + 1)) + miss[i, k] == 1
            )
            [h.addConstr(1 * w[i, t, k] <= y[i, t]) for t in range(k + 1)]
        for t in range(T):
            h.addConstr(
                h.qsum(d[i, k] * v for (i, u, k), v in w.items() if u == t)
                + h.qsum(b[i] * y[i, t] for i in range(N))
                <= C
            )
        h.minimize(
            h.qsum(f[i] * y[i, t] for i, t in y)
            + h.qsum(
                hc[i] * (k - t) * d[i, k] * v for (i, t, k), v in w.items()
            )
            + h.qsum(200 * d[i, k] * v for (i, k), v in miss.items())
        )
        return h.getObjectiveValue(), {
            q: round(h.val(v)) for q, v in y.items()
        }

    for a in range(0, T, block):
        blk = {(i, t) for i in range(N) for t in range(a, min(T, a + block))}
        v, y = solve(
            blk, {(i, t) for i in range(N) for t in range(a + block, T)}, done
        )
        done.update({q: y[q] for q in blk})
    first = v
    r = np.random.default_rng(0)
    for _ in range(12):
        p = r.choice(N, 3, replace=False)
        v2, y2 = solve(
            {(int(i), t) for i in p for t in range(T)}, set(), done
        )
        done, v = (y2, v2) if v2 < v - 1e-6 else (done, v)
    return first, v

big = data(20, 24, seed=3, tight=1.08)
lp = clsp("location", big, True)[0]
a, z = relax_fix(big)
print(
    f"LP bound {lp:.0f};  relax and fix {a:.0f} ({a / lp - 1:.1%});  + fix and optimise {z:.0f} ({z / lp - 1:.1%})"
)
v, g, _, _ = clsp("location", big, seconds=30.0)
print(f"solver alone, 30 s: {v:.0f} ({v / lp - 1:.1%})")
```

On this case, the solver alone reaches the same plan in 30 seconds. The heuristic shows its value when the problem grows to hundreds of products, or when you need an answer in seconds. Without the comparison in the last line, you would never know. Always print it.

**Uncertain demand.** Bookbinder and Tan (1988) compared strategies: fix all setups and amounts in advance (static), decide each week (dynamic), or fix the **setup weeks** now and choose the amounts later (static-dynamic). The last one is very popular in practice, because it gives the suppliers stable dates.

**Complexity.** One product without capacity is easy (Wagner-Whitin, Chapter 17). With capacities that change over time, even one product is NP-hard.

::: challenge
Add setup carry-over to `clsp("location")`: a binary $z_{it}$ says that the machine is ready for product $i$ at the start of week $t$ (at most one product per week). A lot needs either a setup or a carried state. How much cost does this save when capacity is tight?
:::

::: quiz
Q: What is the main weakness of classical MRP?
- It cannot handle many parts
+ It ignores the limited capacity
- It needs a solver
! It may plan more work than there are hours.
Q: Why is the facility location reformulation stronger?
+ Each share w is limited by y directly, without a large M
- It has fewer variables
- It ignores the storage cost
! More variables, but a tight link to the setup.
Q: Which demand does a rolling horizon plan really fix?
- All weeks in the plan
+ Only the first week(s)
- Only the last week
! The rest is planned again when new information arrives.
:::

::: try
1. In the aggregate plan, forbid overtime. How do cost and stock change?
2. In `mrp`, ask for the 40 bikes already in week 4. What does the program report?
3. Compare both formulations for a longer horizon: `data(6, 20)`.
:::

::: answer
```python
urgent = mrp("bike", [0, 0, 0, 40, 0, 0, 0, 0, 25])
long = data(6, 20, seed=2)
for k in ("standard", "location"):
    lp = clsp(k, long, True)[0]
    v, g, nd, _ = clsp(k, long, seconds=10.0)
    print(
        f"{k:9} LP bound {lp:7.0f}   best plan {v:7.0f}   gap {g:.2%}   nodes {nd}"
    )
```
:::

::: papers
- I. Barany, T. J. Van Roy and L. A. Wolsey (1984), *Strong Formulations for Multi-Item Capacitated Lot Sizing*, Management Science 30(10).
- J. H. Bookbinder and J.-Y. Tan (1988), *Strategies for the Probabilistic Lot-Sizing Problem with Service-Level Constraints*, Management Science 34(9).
- B. Karimi, S. M. T. Fatemi Ghomi and J. M. Wilson (2003), *The capacitated lot sizing problem: a review of models and algorithms*, Omega 31(5).
- Book: Y. Pochet and L. A. Wolsey, *Production Planning by Mixed Integer Programming* (Springer, 2006).
:::
