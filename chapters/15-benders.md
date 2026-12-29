---
title: Benders Decomposition
part: 3
time: 60 min
lead: Some decisions are hard, and once they are fixed the rest is easy. Benders decomposition lets a master problem guess, and an easy problem teach it.
goals: Explain the dialogue of master and subproblem; Derive a Benders cut from duality; Write the method in code; Know the tricks that make it fast
---
## A chief and a specialist

::: story The chief and the logistics expert
The chief says: "Let's open warehouses 2 and 5." The expert calculates the best transport for this choice and answers: "That costs 9,000 in transport. And by the way: any additional warehouse in the north would save up to 1,200, one in the south up to 300." The chief writes this down, makes a new proposal, and asks again. After some rounds the chief knows enough, and the notes prove that nothing better exists.
:::

The chief is the **master problem** with the difficult (usually binary) variables $y$. The expert is the **subproblem**, an LP. The notes are **Benders cuts**. Jacques Benders published the method in 1962.

## Where the cut comes from

Fix the hard decisions $\bar y$. The subproblem is

$$v(\bar y) = \min_x \{\, c^\top x : Ax \ge b - B\bar y,\; x \ge 0 \,\}$$

Its dual is $\max_\pi \{\pi^\top(b - B\bar y) : A^\top\pi \le c,\, \pi \ge 0\}$. Now look carefully: $\bar y$ appears only in the **objective** of the dual. So a dual solution $\bar\pi$ stays feasible for **every** other $y$. By weak duality,

$$v(y) \ge \bar\pi^\top(b - By) \qquad \text{for all } y$$

This is a straight line below the curved function $v$. In the master, a variable $\eta$ stands for the unknown transport cost, and every round adds one such line.

| | |
|---|---|
| **Optimality cut** | $\eta \ge \bar\pi^\top(b - By)$: the subproblem was solved |
| **Feasibility cut** | $0 \ge \bar r^\top(b - By)$: the subproblem was impossible, $\bar r$ is the dual ray |
| **Lower bound** | value of the master (it knows too little, so it is optimistic) |
| **Upper bound** | cost of the best complete plan so far |

```python cap="Both bounds meet: the optimum is proved"
import highspy
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

rng = np.random.default_rng(7)
n, m = 25, 8
A_, B_ = rng.uniform(0, 100, (n, 2)), rng.uniform(0, 100, (m, 2))
c = np.linalg.norm(A_[:, None] - B_[None], axis=2).round(1)
d = rng.integers(5, 25, n).astype(float)
cap = rng.integers(90, 200, m).astype(float)
f = rng.uniform(1200, 2600, m).round()

def transport(y):
    """The expert: cheapest transport for given open sites, and the dual prices."""
    dem = np.hstack([np.kron(np.eye(n), np.ones(m))])
    sup = np.kron(
        np.ones(n), np.eye(m)
    )  # rows: customers get d, sites give at most cap * y
    r = linprog(c.ravel(), A_eq=dem, b_eq=d, A_ub=sup, b_ub=cap * y)
    return r.fun, r.eqlin.marginals, r.ineqlin.marginals

def benders(show=True):
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(m)
    eta = h.addVariable(lb=0)
    h.addConstr(h.qsum(cap[j] * y[j] for j in range(m)) >= float(d.sum()))
    ub, hist = np.inf, []
    while True:
        h.minimize(h.qsum(f[j] * y[j] for j in range(m)) + eta)
        lb = h.getObjectiveValue()
        yb = np.array([round(h.val(y[j])) for j in range(m)], float)
        v, u, w = transport(yb)
        ub = min(ub, f @ yb + v)
        hist.append((lb, ub))
        if ub - lb < 1e-4 * ub:
            return ub, yb, hist
        h.addConstr(
            eta
            >= float(u @ d)
            + h.qsum(float(w[j] * cap[j]) * y[j] for j in range(m))
        )  # the note of the expert

best, yb, hist = benders()
H = np.array(hist)
plt.plot(H[:, 1], "o-", label="best plan")
plt.plot(H[:, 0], "o-", label="bound of the master")
plt.xlabel("Round")
plt.ylabel("Cost")
plt.legend()
plt.show()
print(
    f"optimum {best:.1f}, open {np.where(yb)[0].tolist()}, rounds {len(hist)} of {2**m} possible designs"
)
```

::: lines
r.eqlin.marginals || The dual prices of demand: what one more tonne for customer i costs.
r.ineqlin.marginals || The dual prices of capacity. They are zero or negative: more capacity saves money.
sum(cap * y) >= sum(d) || A small gift to the master: it never proposes a design with too little capacity. So we need no feasibility cuts.
eta >= ... || The new line below the true transport cost.
:::

Typical Benders behaviour: fast progress at first, then a long tail. The rest of the chapter is about shortening it.

## More notes per round

In a problem **without** capacities, each customer uses the nearest open site. The subproblem falls apart into one tiny problem per customer, and the cut can be written by hand. If the nearest open site for customer $i$ costs $\bar v_i$, then

$$\eta_i \ge \bar v_i - \sum_j \max(0,\; \bar v_i - c_{ij})\, y_j$$

In words: customer $i$ pays $\bar v_i$, unless a cheaper site opens. We may add one cut for the sum, or one for each customer. The second gives the master far more information.

```python
def uncapacitated(multi, n=70, m=25, seed=1):
    g = np.random.default_rng(seed)
    cc = np.linalg.norm(
        g.uniform(0, 100, (n, 1, 2)) - g.uniform(0, 100, (1, m, 2)), axis=2
    ) * g.integers(1, 6, (n, 1))
    ff = g.uniform(500, 900, m)
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(m)
    k = n if multi else 1
    eta = h.addVariables(k, lb=0)
    h.addConstr(h.qsum(y[j] for j in range(m)) >= 1)
    ub = np.inf
    for rounds in range(1, 400):
        h.minimize(
            h.qsum(float(ff[j]) * y[j] for j in range(m))
            + h.qsum(eta[i] for i in range(k))
        )
        lb = h.getObjectiveValue()
        o = np.array([h.val(y[j]) > 0.5 for j in range(m)])
        v = cc[:, o].min(1)
        ub = min(ub, ff[o].sum() + v.sum())
        if ub - lb < 1e-4 * ub:
            break
        G = np.maximum(0, v[:, None] - cc)
        if multi:
            [
                h.addConstr(
                    eta[i] + h.qsum(float(G[i, j]) * y[j] for j in range(m))
                    >= float(v[i])
                )
                for i in range(n)
            ]
        else:
            h.addConstr(
                eta[0] + h.qsum(float(G[:, j].sum()) * y[j] for j in range(m))
                >= float(v.sum())
            )
        if not multi and rounds >= 60:
            break
    return rounds, lb, ub

for name, q in [("one cut per round", False), ("one cut per customer", True)]:
    r, lb, ub = uncapacitated(q)
    print(f"{name:22} rounds {r:3}   gap {(ub - lb) / ub:.2%}")
```

This is one of the most useful lessons in decomposition: **split the cut** whenever the subproblem splits, by customer, product, period or scenario.

## When does Benders fit?

- Two-stage problems: build now, operate later, in many **scenarios** (Chapter 18). With fixed $y$, each scenario is a separate LP. There, the method is called **L-shaped**.
- Network design with many products: with a fixed design, each product is a separate flow.
- A few difficult variables connected to a very large easy part.

It does not fit if the subproblem contains integers, because then duality is missing. For this case see "logic-based Benders" below.

::: tip Your solver may do it for you
CPLEX has an automatic Benders option, and SCIP has a Benders framework. Try the plain model first. If HiGHS or Gurobi solves it in ten minutes, you do not need decomposition. In a paper, always compare with the plain model.
:::

## Tricks of the trade

| Trick | Why it helps |
|---|---|
| Add known rules to the master | it stops silly early proposals |
| Solve the LP relaxation by Benders first | thousands of cheap cuts before the first integer solve |
| One search tree with lazy cuts (**branch-and-Benders-cut**) | the master is not solved again from zero |
| Stabilise: ask for a point between the last proposal and a good known one | less jumping around |
| Choose the best among several dual solutions | stronger cuts (Magnanti and Wong) |
| Delete old cuts that are never active | the master stays small |

## Going deeper: stronger cuts, and Benders with logic

**Pareto-optimal cuts.** Subproblems in networks are degenerate: many dual solutions are optimal for the same $\bar y$, but their cuts differ in quality. Magnanti and Wong (1981) take a **core point** $y^0$, for example "all sites half open", and choose, among all optimal dual solutions, the one whose cut is highest there. For our transport problem, we can get a similar effect with a tiny trick: compute the duals at $\bar y$ mixed with a little of $y^0$.

```python
def benders2(mix):
    h = highspy.Highs()
    h.silent()
    y = h.addBinaries(m)
    eta = h.addVariable(lb=0)
    h.addConstr(h.qsum(cap[j] * y[j] for j in range(m)) >= float(d.sum()))
    ub = np.inf
    core = np.full(m, 0.8)
    for k in range(1, 300):
        h.minimize(h.qsum(f[j] * y[j] for j in range(m)) + eta)
        lb = h.getObjectiveValue()
        yb = np.array([round(h.val(y[j])) for j in range(m)], float)
        v, u, w = transport(yb)
        ub = min(ub, f @ yb + v)
        if ub - lb < 1e-4 * ub:
            return k, ub
        h.addConstr(
            eta
            >= float(u @ d)
            + h.qsum(float(w[j] * cap[j]) * y[j] for j in range(m))
        )
        if mix:
            _, u, w = transport((1 - mix) * yb + mix * core)
            h.addConstr(
                eta
                >= float(u @ d)
                + h.qsum(float(w[j] * cap[j]) * y[j] for j in range(m))
            )

for q in (0, 0.05, 0.3):
    k, v = benders2(q)
    print(f"share of the core point {q:4.0%}: rounds {k:3}, optimum {v:.1f}")
```

Any dual solution gives a **valid** cut, no matter from which point it comes. So we may ask the expert about any interesting design, not only about the last proposal of the master.

**Logic-based Benders** (Hooker and Ottosson, 2003). If the subproblem is a scheduling or routing problem, there are no dual prices. But we can still learn: "these four jobs cannot all be on machine 1". Such a cut says that at least one of them must leave. The smaller the group, the stronger the cut. So we shrink it as far as possible before we send it.

```python
from itertools import permutations

g = np.random.default_rng(5)
jobs, mach = 14, 3
p = g.integers(2, 7, (jobs, mach))
rel = g.integers(0, 16, jobs)
due = rel + p.max(1) + g.integers(3, 9, jobs)
cost = g.integers(5, 30, (jobs, mach)).astype(float)

def fits(S, k):
    """Can machine k do the jobs in S within their time windows? Dynamic programming over subsets."""
    S = list(S)
    T = {0: 0}
    for _ in S:
        N = {}
        for mask, t in T.items():
            for a, j in enumerate(S):
                if not mask >> a & 1:
                    e = max(t, rel[j]) + p[j, k]
                    if e <= due[j] and e < N.get(mask | 1 << a, 1e9):
                        N[mask | 1 << a] = e
        T = N
        if not T:
            return False
    return True

h = highspy.Highs()
h.silent()
x = h.addBinaries(jobs, mach)
cuts = 0
for j in range(jobs):
    h.addConstr(h.qsum(x[j, k] for k in range(mach)) == 1)
for rounds in range(1, 200):
    h.minimize(
        h.qsum(cost[j, k] * x[j, k] for j in range(jobs) for k in range(mach))
    )
    new = 0
    for k in range(mach):
        S = [j for j in range(jobs) if h.val(x[j, k]) > 0.5]
        if fits(S, k):
            continue
        for j in list(S):
            if not fits([i for i in S if i != j], k):
                S.remove(j)  # still impossible without j: j is not to blame
        for kk in range(mach):
            if not fits(S, kk):
                h.addConstr(h.qsum(x[j, kk] for j in S) <= len(S) - 1)
                new += 1  # the same group may fail on other machines too
    cuts += new
    if not new:
        break
print(
    f"optimal cost {h.getObjectiveValue():.0f} after {rounds} rounds and {cuts} logic cuts;  jobs per machine:",
    [[j for j in range(jobs) if h.val(x[j, k]) > 0.5] for k in range(mach)],
)
```

MILP assigns, and constraint programming checks the time. For planning and scheduling together, this mixture has often been many times faster than either method alone.

**Benders and big-M.** Many logistics models contain big-M rules only to switch parts on and off. *Combinatorial Benders cuts* (Codato and Fischetti, 2006) remove the M completely, and with it the numerical trouble.

::: challenge
Solve the capacitated problem of this chapter with 5 demand scenarios. Compare three versions: the full model, single-cut Benders, and multi-cut Benders. Raise the number of scenarios to 200. At which number does decomposition win?
:::

::: quiz
Q: Why is a Benders cut valid for all designs y, and not only for the one just tested?
- Because the subproblem is solved again
+ Because the dual feasible region does not depend on y
- Because y is binary
! The design changes only the objective of the dual.
Q: The value of the master problem is ...
+ a lower bound (when we minimise)
- an upper bound
- always equal to the optimum
! The master knows only some of the cuts, so it is too optimistic.
Q: The subproblem falls apart into 100 independent parts. What should you usually do?
- Add one cut for the sum
+ Add one cut for each part
- Solve only one part
! Separate cuts give more information per round.
:::

::: try
1. Remove the gift "enough capacity" from the master, and write a feasibility cut in its place.
2. Give Benders a good start plan by a greedy method, and add its cut before the first round. How many rounds are saved?
3. Draw the function $v(y)$ for one site, with $y$ from 0 to 1 and all other sites open, and add two cuts to the picture.
:::

::: answer
```python cap="The true cost is a curve of straight pieces. Cuts touch it from below"
g1 = np.linspace(0, 1, 41)
base = np.ones(m)
k = int(np.argmin(c.mean(0)))
val = lambda t: transport(np.where(np.arange(m) == k, t, base))
plt.plot(g1, [val(t)[0] for t in g1], lw=2.5, label="true cost")
for t in (0.05, 0.6):
    v, u, w = val(t)
    plt.plot(g1, v + w[k] * cap[k] * (g1 - t), "--", label=f"cut at {t}")
plt.xlabel("How far is the site open?")
plt.ylabel("Transport cost")
plt.legend()
plt.show()
```
:::

::: papers
- J. F. Benders (1962), *Partitioning procedures for solving mixed-variables programming problems*, Numerische Mathematik 4.
- T. L. Magnanti and R. T. Wong (1981), *Accelerating Benders Decomposition: Algorithmic Enhancement and Model Selection Criteria*, Operations Research 29(3).
- R. Rahmaniani, T. G. Crainic, M. Gendreau and W. Rei (2017), *The Benders decomposition algorithm: A literature review*, European Journal of Operational Research 259(3).
- J. N. Hooker and G. Ottosson (2003), *Logic-based Benders decomposition*, Mathematical Programming 96.
:::
