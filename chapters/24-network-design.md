---
title: Supply Chain Network Design
part: 4
time: 70 min
lead: Suppliers, plants, warehouses, markets, several products and several years, in one model. This is the model that most supply chain papers are built on, so we build it with great care.
goals: Write a multi-echelon, multi-product, multi-period MILP; Check it step by step; Use it to answer what-if questions; Report results that a manager can use
---
## The big picture

```flow cap="A classic four-stage network"
Suppliers | raw material -> Plants | make -> Warehouses | store, mix -> Markets | sell
```

The strategic questions: which plants and warehouses do we need, where, how large, and from when on? The tactical questions: who delivers what to whom in each period? A **network design** model answers them together, because a cheap plant in the wrong place is not cheap.

::: story Moving house with a family
You look for a flat. You do not look only at the rent. You think about the way to work for two people, the school, the grandparents, and what happens when the second child comes. A network design is the same: fixed costs, daily trips, several people, several years.
:::

## The model on paper

Always write this list first. It becomes a section of your paper.

| Symbol | Meaning |
|---|---|
| $s, p, w, c$ | suppliers, plants, warehouses, customers |
| $k, t$ | products, periods |
| $Y_{pt}, Z_{wt}$ | plant or warehouse is **open** in period $t$ (binary) |
| $R_{spt}$ | raw material from supplier to plant |
| $X_{pwkt}, V_{wckt}$ | product flows |
| $I_{wkt}$ | stock at the end of the period |
| $U_{ckt}$ | unserved demand |

$$
\begin{aligned}
\min\ & \underbrace{\text{opening} + \text{fixed}}_{\text{strategy}} + \underbrace{\text{buying} + \text{making} + \text{transport} + \text{storage} + \text{penalty}}_{\text{operation}}\\
\text{s.t. } & \textstyle\sum_w V_{wckt} + U_{ckt} = d_{ckt} && \text{demand}\\
& \textstyle I_{wk,t-1} + \sum_p X_{pwkt} = \sum_c V_{wckt} + I_{wkt} && \text{flow balance}\\
& \textstyle\sum_s R_{spt} = \sum_{w,k} r_k X_{pwkt} && \text{raw material}\\
& \textstyle\sum_{w,k} X_{pwkt} \le \text{cap}_p Y_{pt}, \quad \sum_{c,k} V_{wckt} \le \text{cap}_w Z_{wt} && \text{capacity}\\
& Y_{p,t-1} \le Y_{pt}, \quad Z_{w,t-1} \le Z_{wt} && \text{no closing}
\end{aligned}
$$

## The model in code

We put the data into one object and the model into one function with switches. You will be thankful for this when you run 200 experiments.

```python
import highspy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class Data:
    def __init__(self, seed=1, S=4, P=5, W=8, C=20, K=2, T=4):
        g = np.random.default_rng(seed)
        self.S, self.P, self.W, self.C, self.K, self.T = S, P, W, C, K, T
        self.xy = {
            n: g.uniform(0, 100, (m, 2)) for n, m in zip("SPWC", (S, P, W, C))
        }
        dist = lambda a, b: np.linalg.norm(
            self.xy[a][:, None] - self.xy[b][None], axis=2
        )
        self.sp, self.pw, self.wc = (
            dist("S", "P"),
            dist("P", "W"),
            dist("W", "C"),
        )
        base = g.integers(10, 45, (C, K))
        self.d = np.stack(
            [base * (1 + 0.12 * t) for t in range(T)], 2
        ).round()
        self.capS, self.capP, self.capW = (
            g.integers(500, 900, S).astype(float),
            g.integers(450, 900, P).astype(float),
            g.integers(600, 1200, W).astype(float),
        )
        self.raw = np.array([1.0, 1.6])[:K]
        self.buy = g.uniform(8, 12, S).round(1)
        self.make = g.uniform(14, 22, (P, K)).round(1)
        self.openP, self.fixP = g.integers(14000, 24000, P).astype(
            float
        ), g.integers(3000, 5000, P).astype(float)
        self.openW, self.fixW = g.integers(2500, 5000, W).astype(
            float
        ), g.integers(700, 1400, W).astype(float)
        self.km = (
            0.08,
            0.10,
            0.16,
        )  # freight per unit and km: inbound, trunk, last mile
        self.hold, self.short = 2.0, 300.0

D = Data()
print(
    "yearly demand:",
    D.d.sum((0, 1)).astype(int),
    "  plant capacity:",
    int(D.capP.sum()),
    "  warehouse capacity:",
    int(D.capW.sum()),
)
```

```python
def network(
    D,
    openP=None,
    openW=None,
    relax=False,
    seconds=60.0,
    strong=True,
    mult=None,
    gap=1e-4,
):
    """Returns cost parts, designs and flows. mult: factors on demand; openP / openW: fix a design."""
    S, P, W, C, K, T = map(range, (D.S, D.P, D.W, D.C, D.K, D.T))
    d = D.d if mult is None else D.d * mult
    h = highspy.Highs()
    h.silent()
    for o, v in (
        ("time_limit", seconds),
        ("mip_rel_gap", gap),
        ("solve_relaxation", relax),
    ):
        h.setOptionValue(o, v)
    Y, Z = h.addBinaries([(p, t) for p in P for t in T]), h.addBinaries(
        [(w, t) for w in W for t in T]
    )
    R = h.addVariables([(s, p, t) for s in S for p in P for t in T], lb=0)
    X = h.addVariables(
        [(p, w, k, t) for p in P for w in W for k in K for t in T], lb=0
    )
    V = h.addVariables(
        [(w, c, k, t) for w in W for c in C for k in K for t in T], lb=0
    )
    I, U = h.addVariables(
        [(w, k, t) for w in W for k in K for t in T], lb=0
    ), h.addVariables([(c, k, t) for c in C for k in K for t in T], lb=0)
    q = h.qsum
    for t in T:
        for c in C:
            for k in K:
                h.addConstr(
                    q(V[w, c, k, t] for w in W) + U[c, k, t]
                    == float(d[c, k, t])
                )
        for w in W:
            for k in K:
                h.addConstr(
                    (I[w, k, t - 1] if t else 0) + q(X[p, w, k, t] for p in P)
                    == q(V[w, c, k, t] for c in C) + I[w, k, t]
                )
            h.addConstr(
                q(V[w, c, k, t] for c in C for k in K) <= D.capW[w] * Z[w, t]
            )
            if strong:
                [
                    h.addConstr(
                        1 * V[w, c, k, t] <= float(d[c, k, t]) * Z[w, t]
                    )
                    for c in C
                    for k in K
                ]  # the tight link of Chapter 5
        for p in P:
            h.addConstr(
                q(R[s, p, t] for s in S)
                == q(D.raw[k] * X[p, w, k, t] for w in W for k in K)
            )
            h.addConstr(
                q(X[p, w, k, t] for w in W for k in K) <= D.capP[p] * Y[p, t]
            )
        for s in S:
            h.addConstr(q(R[s, p, t] for p in P) <= D.capS[s])
    for A, N, fixed in ((Y, P, openP), (Z, W, openW)):
        for n in N:
            for t in T:
                if t:
                    h.addConstr(1 * A[n, t - 1] <= A[n, t])
                if fixed is not None:
                    h.addConstr(1 * A[n, t] == float(fixed[n, t]))
    a, b, c_ = D.km
    first = lambda A, n, t: A[n, t] - A[n, t - 1] if t else 1 * A[n, t]
    parts = {
        "open": q(D.openP[p] * first(Y, p, t) for p in P for t in T)
        + q(D.openW[w] * first(Z, w, t) for w in W for t in T),
        "fixed": q(D.fixP[p] * Y[p, t] for p in P for t in T)
        + q(D.fixW[w] * Z[w, t] for w in W for t in T),
        "buy": q(D.buy[s] * v for (s, p, t), v in R.items()),
        "make": q(D.make[p, k] * v for (p, w, k, t), v in X.items()),
        "transport": q(a * D.sp[s, p] * v for (s, p, t), v in R.items())
        + q(b * D.pw[p, w] * v for (p, w, k, t), v in X.items())
        + q(c_ * D.wc[w, c] * v for (w, c, k, t), v in V.items()),
        "store": q(D.hold * v for v in I.values()),
        "unserved": q(D.short * v for v in U.values()),
    }
    h.minimize(q(parts.values()))
    g = lambda A, n, m: np.array(
        [[h.val(A[i, t]) for t in T] for i in range(n)]
    ).round(3)
    return {
        "cost": h.getObjectiveValue(),
        "parts": {k: h.val(e) for k, e in parts.items()},
        "Y": g(Y, D.P, 0),
        "Z": g(Z, D.W, 0),
        "V": {k: h.val(v) for k, v in V.items() if h.val(v) > 1e-6},
        "X": {k: h.val(v) for k, v in X.items() if h.val(v) > 1e-6},
        "gap": h.getInfo().mip_gap,
        "unserved": sum(h.val(v) for v in U.values()),
    }

base = network(D)
print("total cost", round(base["cost"]), "  gap", f"{base['gap']:.2%}")
print(pd.Series(base["parts"]).round(0).astype(int).to_string())
print(
    "plants open from period:",
    {
        p: int(np.argmax(r > 0.5)) + 1
        for p, r in enumerate(base["Y"])
        if r.any()
    },
    "  warehouses:",
    {
        w: int(np.argmax(r > 0.5)) + 1
        for w, r in enumerate(base["Z"])
        if r.any()
    },
)
```

::: lines
Data || All numbers in one place, created from a seed. Everyone can repeat the experiment.
strong=True || The disaggregated link between flow and warehouse. You can switch it off to show its effect.
parts || Each cost part is an own expression, so we can print a cost breakdown.
openP, openW || Fix a design, and only the operation is optimised. We need this for testing designs.
:::

```python cap="The design in the last period. Line width shows the flow"
fig, ax = plt.subplots(figsize=(6.2, 5))
t = D.T - 1
for tab, a, b, col in (
    (base["X"], "P", "W", "C0"),
    (base["V"], "W", "C", "C2"),
):
    flow = {}
    [
        flow.__setitem__(key[:2], flow.get(key[:2], 0) + v)
        for key, v in tab.items()
        if key[3] == t
    ]
    for (i, j), v in flow.items():
        ax.plot(
            *np.array([D.xy[a][i], D.xy[b][j]]).T,
            color=col,
            lw=0.5 + v / 90,
            alpha=0.6,
        )
for n, m, col, used in (
    ("P", "s", "C1", base["Y"][:, t]),
    ("W", "^", "C3", base["Z"][:, t]),
):
    ax.scatter(
        *D.xy[n][used > 0.5].T,
        marker=m,
        s=130,
        color=col,
        edgecolor="black",
        zorder=4,
    )
    ax.scatter(
        *D.xy[n][used < 0.5].T,
        marker=m,
        s=60,
        facecolor="none",
        edgecolor="grey",
        zorder=3,
    )
ax.scatter(*D.xy["C"].T, s=18, color="black", zorder=4)
ax.axis("off")
plt.show()
```

## Never trust a new model

Test it before you believe it. These checks find most errors.

```python
def balance_ok(D, r):
    return (
        all(
            abs(
                sum(
                    v
                    for (w, c, k, t), v in r["V"].items()
                    if (c, k, t) == key
                )
                - D.d[key]
            )
            < 1e-4
            for key in np.ndindex(D.d.shape)
        )
        if r["unserved"] < 1e-6
        else False
    )

free = Data()
free.openP, free.openW, free.fixP, free.fixW = (
    0 * free.openP,
    0 * free.openW,
    0 * free.fixP,
    0 * free.fixW,
)
f0 = network(free)
tests = {
    "every customer gets the exact demand": balance_ok(D, base),
    "zero demand costs nothing": network(D, mult=0)["cost"] < 1e-6,
    "free buildings never cost more": f0["cost"] <= base["cost"],
    "more demand never costs less": network(D, mult=1.05)["cost"]
    >= base["cost"] - 1,
    "fixing the optimal design gives the same cost": abs(
        network(D, base["Y"].round(), base["Z"].round())["cost"]
        - base["cost"]
    )
    < 2e-4 * base["cost"],
}
for k, v in tests.items():
    print("ok  " if v else "FAIL", k)
for s in (False, True):
    r = network(D, relax=True, strong=s)
    print(
        f"strong link {str(s):5}: LP bound {r['cost'] / base['cost']:.1%} of the optimum"
    )
```

## Asking questions

A model that gives one plan is a calculator. A model that answers **what if** is a tool for thinking.

```python
rows = []

def ask(name, change):
    E = Data()
    change(E)
    r = network(E)
    last = E.T - 1
    rows.append(
        (
            name,
            round(r["cost"]),
            int((r["Y"][:, last] > 0.5).sum()),
            int((r["Z"][:, last] > 0.5).sum()),
            f"{r['parts']['transport'] / r['cost']:.0%}",
        )
    )

def fuel(f):
    return lambda E: setattr(E, "km", tuple(f * v for v in E.km))

def grow(f):
    return lambda E: setattr(E, "d", (E.d * f).round())

def tariff(E):
    E.buy = E.buy.copy()
    E.buy[int(np.argmin(E.buy))] *= 1.5

ask("today", lambda E: None)
ask("fuel +50%", fuel(1.5))
ask("fuel x 3", fuel(3))
ask("demand -30%", grow(0.7))
ask("tariff of 50% on the cheapest supplier", tariff)
print(
    pd.DataFrame(
        rows,
        columns=["case", "cost", "plants", "warehouses", "transport share"],
    ).to_string(index=False)
)
```

This is classic economics from your own model: expensive transport asks for more warehouses near the customers. Cheap transport allows a few central ones. See how large the change must be: at +50% nothing moves. Good networks are often surprisingly stable, and this is worth reporting too.

::: warn The mistakes that reviewers find first
- Fixed costs per year mixed with demand per month.
- No discounting over ten years. (Multiply period $t$ by $1/(1+r)^t$.)
- Straight-line distances without a comment.
- One small instance with 5 customers, and the claim "the model is efficient".
- No comparison with the present network of the company, or with a simple rule.
:::

## Going deeper: a design for an uncertain future

The demand of the next years is not known. We compare three designs, all tested on the same new futures: the design for the average, the design for "average + 20%", and the design of a two-stage stochastic model. The stochastic model shares $Y, Z$ over the scenarios. Here we solve it by a simple trick for small numbers: put the scenarios into one large model.

```python
def futures(n, seed, D):
    g = np.random.default_rng(seed)
    return [
        np.clip(
            1 + g.normal(0, 0.22) + g.normal(0, 0.25, (D.C, 1, 1)), 0.2, 2
        )
        * np.ones(D.d.shape)
        for _ in range(n)
    ]

def stochastic(D, scen, seconds=60.0):
    """Warehouses and plants now, flows per scenario; one representative period, to stay small."""
    S, P, W, C, K = map(range, (D.S, D.P, D.W, D.C, D.K))
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("mip_rel_gap", 2e-3)
    y, z, q = h.addBinaries(D.P), h.addBinaries(D.W), h.qsum
    d0 = D.d.mean(2)
    a, b, c_ = D.km
    op = []
    for m in scen:
        d = d0 * m[:, :, 0]
        R = h.addVariables(D.S, D.P, lb=0)
        X = h.addVariables([(p, w, k) for p in P for w in W for k in K], lb=0)
        V = h.addVariables([(w, c, k) for w in W for c in C for k in K], lb=0)
        U = h.addVariables(D.C, D.K, lb=0)
        for c in C:
            for k in K:
                h.addConstr(
                    q(V[w, c, k] for w in W) + U[c, k] == float(d[c, k])
                )
                [
                    h.addConstr(1 * V[w, c, k] <= float(d[c, k]) * z[w])
                    for w in W
                ]
        for w in W:
            [
                h.addConstr(
                    q(X[p, w, k] for p in P) == q(V[w, c, k] for c in C)
                )
                for k in K
            ]
            h.addConstr(
                q(V[w, c, k] for c in C for k in K) <= D.capW[w] * z[w]
            )
        for p in P:
            h.addConstr(
                q(R[s, p] for s in S)
                == q(D.raw[k] * X[p, w, k] for w in W for k in K)
            )
            h.addConstr(
                q(X[p, w, k] for w in W for k in K) <= D.capP[p] * y[p]
            )
        for s in S:
            h.addConstr(q(R[s, p] for p in P) <= D.capS[s])
        op.append(
            q((D.buy[s] + a * D.sp[s, p]) * R[s, p] for s in S for p in P)
            + q(
                (D.make[p, k] + b * D.pw[p, w]) * v
                for (p, w, k), v in X.items()
            )
            + q(c_ * D.wc[w, c] * v for (w, c, k), v in V.items())
            + q(D.short * U[c, k] for c in C for k in K)
        )
    h.minimize(
        q((D.openP[p] + D.T * D.fixP[p]) * y[p] for p in P)
        + q((D.openW[w] + D.T * D.fixW[w]) * z[w] for w in W)
        + D.T / len(scen) * q(op)
    )
    return np.tile(np.array([[round(h.val(y[p]))] for p in P]), D.T), np.tile(
        np.array([[round(h.val(z[w]))] for w in W]), D.T
    )

one = np.ones(D.d.shape)
designs = {
    "for the average": stochastic(D, [one]),
    "for average + 20%": stochastic(D, [1.2 * one]),
    "stochastic, 12 scenarios": stochastic(D, futures(12, 5, D)),
}
test = futures(30, 99, D)
for n, (y, z) in designs.items():
    r = [network(D, y, z, mult=m) for m in test]
    c = np.array([q["cost"] for q in r])
    print(
        f"{n:26} plants {int(y[:, 0].sum())}, warehouses {int(z[:, 0].sum())}   mean cost {c.mean():9.0f}   worst {c.max():9.0f}   unserved {np.mean([q['unserved'] for q in r]) / D.d.sum():.1%}"
    )
```

The design for the average looks cheap until the demand jumps. Then it cannot deliver. A third plant is an **insurance**: it costs a premium in every year and pays in the bad ones. Notice also that the simple rule "plan for 20% more" does very well here. The stochastic model did not only find a plan. It also **proved** how much reserve is sensible, and that is something a rule of thumb cannot do. (On average, all designs cost nearly the same in this test. The worst year makes the difference. And the result depends on the penalty for missing units, which is a decision and not a fact. Try half of it.)

**Scale.** For hundreds of customers and many scenarios, use the tools of Part 3: Benders (first stage: buildings), scenario reduction, or a matheuristic.

**Extra layers for research:** transfer prices and taxes between countries, modes of transport (sea, rail, air) with different lead times and emissions, stock with risk pooling (Chapter 11), reverse flows (Chapter 25), failures (Chapter 26). Do **not** add all at once. Each layer needs a question that it answers.

::: challenge
Add transport modes to the trunk lane: truck (fast, expensive, dirty), rail (slow, cheap, clean) and a **pipeline stock** cost for the days on the way. At which value of the goods does rail stop being worthwhile? Draw this border as a curve over distance.
:::

::: quiz
Q: What does the flow balance at a warehouse say?
+ Old stock plus inflow equals outflow plus new stock
- Inflow is at most the capacity
- Outflow equals demand
! It holds for each product and period.
Q: Fuel becomes much more expensive. What does a typical optimal network do?
- It closes warehouses
+ It opens more warehouses close to the customers
- It does not change
! Shorter last miles pay for the additional fixed costs.
Q: Why do we test "free buildings never cost more"?
- To find the optimum
+ Because a model that breaks an obvious truth contains an error
- To reduce the running time
! Such sanity checks are quick and find most mistakes.
:::

::: try
1. Force the number of warehouses to be exactly 1, 2 or 3. What does this simplicity cost?
2. Allow closing: remove the rule "no closing". Does the design change with falling demand?
3. Print, for each supplier, how much of its capacity is used. Which dual price would you look at to value more capacity?
:::

::: answer
```python
for lim in (1, 2, 3):
    best = None
    from itertools import combinations

    good = np.argsort(-base["Z"][:, -1] - 1e-3 * D.capW)[:6]
    for combo in combinations(good.tolist(), lim):
        z = np.zeros((D.W, D.T))
        z[list(combo)] = 1
        r = network(
            D, base["Y"].round(), z, seconds=5.0, strong=False, gap=1e-3
        )
        best = min(best or 1e18, r["cost"])
    print(
        f"{lim} warehouses (all from the start, best of the tested sets): cost {best:.0f}, {best / base['cost'] - 1:+.1%}"
    )
```
This quick answer keeps the plants fixed and tests only promising sets. A cleaner way is one more rule in `network`: `q(Z[w, t] for w in W) == 3`.
:::

::: papers
- A. M. Geoffrion and G. W. Graves (1974), *Multicommodity Distribution System Design by Benders Decomposition*, Management Science 20(5). A classic with a real company.
- M. T. Melo, S. Nickel and F. Saldanha-da-Gama (2009), *Facility location and supply chain management: A review*, European Journal of Operational Research 196(2).
- K. Govindan, M. Fattahi and E. Keyvanshokooh (2017), *Supply chain network design under uncertainty: A comprehensive review and future research directions*, European Journal of Operational Research 263(1).
- Book: M. Watson, S. Lewis, P. Cacioppi and J. Jayaraman, *Supply Chain Network Design* (FT Press, 2012). Practical and clear.
:::
