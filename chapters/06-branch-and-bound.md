---
title: Branch and Bound, Cuts, and How to Read a Solver
part: 1
time: 60 min
lead: How can a computer prove that a plan is the best of a billion billion plans without looking at them all? This chapter opens the engine, and teaches you to read what it tells you.
goals: Follow branch and bound by hand and in code; Understand cutting planes; Read the gap in a solver report; Make slow models faster
---
## Divide and rule out

**Branch and bound** rests on two simple thoughts.

- **Branch:** split the problem into two smaller ones. In one, $y_3 = 0$. In the other, $y_3 = 1$.
- **Bound:** solve the relaxation of a part. It is easy, and its value is an optimistic limit. If even this optimistic value is worse than a plan you already have, throw the whole part away.

::: story Looking for a cheap flat
You look for the cheapest flat in a city. An agent tells you: "In this district nothing costs less than 20,000." You already have an offer for 18,000. So you skip the whole district without visiting a single flat. The agent's sentence is a bound, and your offer is the **incumbent**.
:::

For a maximisation problem, the upper bound falls and the best plan rises. When they meet, the search is finished, and the result is **proved**.

```python
import heapq
import numpy as np
from scipy.optimize import linprog

def branch_and_bound(c, A, b, show=False):
    """Maximise c x with A x <= b and x in {0, 1}."""
    n = len(c)
    best, plan, visited = -np.inf, None, 0
    heap = [(-np.inf, 0, (0,) * n, (1,) * n)]
    count = 0  # (minus bound, tie-breaker, lower, upper)
    while heap:
        bound, _, lo, hi = heapq.heappop(heap)
        if -bound <= best + 1e-9:
            continue  # cannot beat the incumbent
        r = linprog(-np.array(c), A_ub=A, b_ub=b, bounds=list(zip(lo, hi)))
        visited += 1
        if r.status != 0 or -r.fun <= best + 1e-9:
            continue  # empty, or not good enough
        frac = np.abs(r.x - r.x.round())
        if frac.max() < 1e-6:
            best, plan = -r.fun, r.x.round().astype(int)
            if show:
                print(f"  after {visited:3} parts: new best plan {best:.0f}")
            continue
        k = int(
            np.argmax(np.minimum(r.x, 1 - r.x))
        )  # the least decided variable
        for v in (0, 1):
            l2, h2 = list(lo), list(hi)
            l2[k] = h2[k] = v
            count += 1
            heapq.heappush(heap, (r.fun, count, tuple(l2), tuple(h2)))
    return best, plan, visited

rng = np.random.default_rng(4)
n = 25
value, weight = rng.integers(20, 100, n), rng.integers(10, 60, (2, n))
best, plan, visited = branch_and_bound(
    value, weight, weight.sum(axis=1) // 3, show=True
)
print(
    "best value",
    best,
    "after",
    visited,
    "small LPs, out of",
    f"{2**n:,}",
    "possible plans",
)
```

::: lines
heapq.heappop(heap) || Takes the part with the best bound first. This is called best-bound search.
if -bound <= best || This part cannot contain anything better. Cut it off.
r.x.round() || If the relaxation is already whole, it is a real plan.
argmax(min(x, 1 - x)) || Branch on the variable closest to one half. This is simple. Modern solvers use much better rules.
:::

The search looked at a tiny share of all plans, and still the answer is certain.

## The gap

At any moment the solver knows two numbers: the best plan so far and the best bound. Their distance is the **gap**.

$$\text{gap} = \frac{|\text{bound} - \text{plan}|}{|\text{plan}|}$$

A gap of 2% means: the plan in your hand is at most 2% worse than the true optimum. You can stop at any time and still make an honest statement. No heuristic can offer this.

```python cap="The two sides approach each other. The gap closes when they meet"
import highspy
import matplotlib.pyplot as plt

rng = np.random.default_rng(12)
n, m = 60, 12
v = rng.integers(20, 100, n).astype(float)
w = rng.integers(5, 60, (m, n)).astype(float)

h = highspy.Highs()
h.silent()
x = h.addBinaries(n)
for i in range(m):
    h.addConstr(h.qsum(w[i, j] * x[j] for j in range(n)) <= w[i].sum() / 4)
h.setOptionValue("mip_rel_gap", 1e-6)
trace = []
for limit in (20, 100, 300, 1000, 3000, 10_000, 40_000):
    h.setOptionValue("mip_max_nodes", limit)
    h.clearSolver()
    h.maximize(h.qsum(v[j] * x[j] for j in range(n)))
    info = h.getInfo()
    trace.append(
        (
            max(1, info.mip_node_count),
            h.getObjectiveValue(),
            info.mip_dual_bound,
        )
    )
    if info.mip_gap < 1e-5:
        break
T = np.array(trace)
plt.semilogx(T[:, 0], T[:, 2], "o-", label="upper bound")
plt.semilogx(T[:, 0], T[:, 1], "o-", label="best plan")
plt.xlabel("Parts of the tree visited")
plt.ylabel("Value")
plt.legend()
plt.show()
for a, b, c in trace:
    print(
        f"nodes {a:7.0f}   plan {b:6.0f}   bound {c:8.1f}   gap {(c - b) / b:6.2%}"
    )
```

This picture is typical. A very good plan is found early. Most of the time goes into **proving** it. So for daily work a gap of 1% is often enough, and in a paper you report the gap that you reached.

## Cutting planes

A second idea makes the relaxation itself better. A **cut** is an extra rule that all whole-number plans respect, but the present fractional solution does not.

Example: a bag holds 10 kg, and the items weigh 6, 5 and 4 kg. No two of the first two fit together. So $x_1 + x_2 \le 1$ is true for every real plan. The relaxation did not know that. This is a **cover cut**.

```python
w3, v3 = [6, 5, 4], [10, 9, 5]
base = linprog([-q for q in v3], A_ub=[w3], b_ub=[10], bounds=[(0, 1)] * 3)
cut = linprog(
    [-q for q in v3], A_ub=[w3, [1, 1, 0]], b_ub=[10, 1], bounds=[(0, 1)] * 3
)
print("relaxation:         ", base.x.round(2), round(-base.fun, 2))
print("with one cover cut: ", cut.x.round(2), round(-cut.fun, 2))
```

Before the cut, the solution contained a fraction. After it, the relaxation gives a whole plan, and no branching is needed. Solvers generate hundreds of cuts of many kinds: Gomory, mixed-integer rounding, cover, clique, flow cover. The combination is called **branch and cut**.

## What else happens inside

| Part | What it does |
|---|---|
| **Presolve** | removes rows and columns that cannot matter, tightens limits |
| **Heuristics** | dive, round and repair, to find good plans early |
| **Branching rule** | chooses the variable that promises the largest change |
| **Warm start** | solves each child from its parent, with a few dual simplex steps |
| **Conflict analysis** | learns from dead ends, like a chess player |

You can give a solver your own good plan at the beginning. This is a **warm start** or MIP start. In supply chain planning, last week's plan is often an excellent one.

## Reading a report

Here is a shortened report of the kind that solvers print.

```text name="Solver report (shortened)"
Presolve: 4,210 rows, 9,900 cols  ->  2,980 rows, 7,120 cols
Nodes      Best bound     Best plan      Gap      Time
    0        10,214.0             -        -       0.4s    root relaxation
    0        10,391.7      12,050.0    13.8%       1.9s    after cuts
  118        10,560.2      10,822.0     2.4%      11.0s    good plan found
 9,803       10,790.9      10,822.0     0.3%     180.0s    time limit
```

Read it like a doctor.

- The bound at the root is far from the final value: the **formulation** is weak. Look for better constraints or a smaller M.
- No plan for a long time: feasibility is hard. Give a start plan, or soften some rules.
- A good plan early, but the bound hardly moves: accept a gap, or strengthen the model.
- Thousands of nodes with the same bound: suspect **symmetry**.

## Making a slow model faster

::: key The order that works
1. Look at the formulation: tighter M, disaggregated rules, no symmetry.
2. Delete variables that cannot be useful.
3. Give a good starting plan.
4. Accept a realistic gap.
5. Only then change solver settings, buy a faster computer, or use decomposition (Chapters 15 and 16).
:::

```python
def lots(strong, T=16, items=4, seed=2, relax=False):
    """Plan production: starting a product costs money, storing it too, and time is limited."""
    r = np.random.default_rng(seed)
    d = r.integers(5, 40, (items, T)).astype(float)
    cap = 1.06 * (d.sum(0).cumsum() / np.arange(1, T + 1)).max()
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 25.0)
    h.setOptionValue("solve_relaxation", relax)
    x, s = h.addVariables(items, T, lb=0), h.addVariables(items, T, lb=0)
    y = h.addBinaries(items, T)
    I, W = range(items), range(T)
    for i in I:
        for t in W:
            h.addConstr(
                (s[i, t - 1] if t else 0) + x[i, t] - s[i, t] == d[i, t]
            )
            h.addConstr(x[i, t] <= d[i, t:].sum() * y[i, t])
            if (
                strong
            ):  # what is made in week t for week t cannot come without a start
                for k in range(t, min(T, t + 6)):
                    h.addConstr(
                        h.qsum(x[i, u] for u in range(t, k + 1))
                        <= h.qsum(
                            d[i, u : k + 1].sum() * y[i, u]
                            for u in range(t, k + 1)
                        )
                        + s[i, k]
                    )
    for t in W:
        h.addConstr(h.qsum(x[i, t] for i in I) <= cap)
    h.minimize(h.qsum(200 * y[i, t] + 1.5 * s[i, t] for i in I for t in W))
    return h.getObjectiveValue()

for name, s in [("plain model", False), ("with (l,S) inequalities", True)]:
    lp, top = lots(s, relax=True), lots(s)
    print(
        f"{name:26} relaxation {lp:7.0f}   optimum {top:7.0f}   left for the search: {(top - lp) / top:.1%}"
    )
```

The additional rules are known as **(l,S) inequalities**, and Chapter 23 explains them. The optimum is the same in both models. But the second relaxation starts much closer to it, so the search has far less to prove. (HiGHS finds many such cuts by itself, so on this small case both models are quick. On large ones the difference decides.)

## Going deeper: Gomory cuts and good branching

**Every fractional corner can be cut off.** In 1958 Ralph Gomory showed how. Take a row of the final simplex tableau with a fractional right side: $x_i + \sum_j \bar a_{ij} x_j = \bar b_i$. Let $f(\cdot)$ be the fractional part. Then every whole-number solution satisfies

$$\sum_j f(\bar a_{ij})\,x_j \ge f(\bar b_i)$$

The present solution has $x_j = 0$ for all these $j$, so it violates the rule. Let us solve a small problem with cuts alone.

```python
from fractions import Fraction as Fr

def gomory(A, b, c, rounds=12):
    """Pure integer problem, all data whole: max c x, A x <= b. Exact arithmetic."""
    m, n = len(A), len(c)
    T = [
        [Fr(v) for v in A[i]]
        + [Fr(int(i == j)) for j in range(m)]
        + [Fr(b[i])]
        for i in range(m)
    ]
    z = [Fr(v) for v in c] + [Fr(0)] * (m + 1)
    basis = list(range(n, n + m))

    def pivot(r, k):
        p = T[r][k]
        T[r] = [v / p for v in T[r]]
        for i in range(len(T)):
            if i != r and T[i][k] != 0:
                q = T[i][k]
                T[i] = [a - q * e for a, e in zip(T[i], T[r])]
        q = z[k]
        z[:] = [a - q * e for a, e in zip(z, T[r])]
        basis[r] = k

    while max(z[:-1]) > 0:
        k = next(j for j, v in enumerate(z[:-1]) if v > 0)
        r = min(
            (T[i][-1] / T[i][k], basis[i], i)
            for i in range(len(T))
            if T[i][k] > 0
        )[2]
        pivot(r, k)
    for cut in range(rounds + 1):
        x = [
            next((T[i][-1] for i in range(len(T)) if basis[i] == j), Fr(0))
            for j in range(n)
        ]
        print(
            f"after {cut} cuts: x = ({', '.join(str(v) for v in x)}), value {-z[-1]} = {float(-z[-1]):.3f}"
        )
        rows = [i for i in range(len(T)) if T[i][-1].denominator != 1]
        if not rows:
            return x
        src = max(rows, key=lambda i: T[i][-1] % 1)
        new = [-(v % 1) for v in T[src][:-1]] + [Fr(1), -(T[src][-1] % 1)]
        for row in T:
            row.insert(-1, Fr(0))
        z.insert(-1, Fr(0))
        T.append(new)
        basis.append(len(new) - 2)
        while min(row[-1] for row in T) < 0:  # dual simplex repairs the plan
            r = min(range(len(T)), key=lambda i: T[i][-1])
            k = min(
                (z[j] / T[r][j], j) for j in range(len(z) - 1) if T[r][j] < 0
            )[1]
            pivot(r, k)

corner = gomory([[3, 2], [-3, 2]], [6, 0], [0, 1])
```

For decades Gomory cuts were considered useless, because the errors of computer arithmetic grow quickly. In the 1990s Balas, Ceria, Cornuéjols and Natraj showed that adding many at once, inside branch and cut, works extremely well. It is a good story for researchers: an old idea may only need another setting.

**Branching.** *Strong branching* tries several candidates for a few simplex steps before it decides. It gives small trees and costs time. *Pseudocosts* remember how much each variable changed the bound in the past. *Reliability branching* starts with the first and moves to the second. Since about 2019, graph neural networks have been trained to imitate strong branching (Chapter 30).

**Lazy constraints.** Some models have too many rules to write down, such as the subtour rules of Chapter 9. Start without them. Whenever a plan breaks one, add it, and go on. A solver's **callback** does this inside the tree.

**Reproducibility.** Change the order of the rows, and the solving time may double or halve. This is **performance variability**. Never compare two formulations on a single instance with a single seed. Chapter 34 shows how to do it properly.

::: challenge
Add three things to `branch_and_bound`: a rounding heuristic at each node, cover cuts at the root, and pseudocost branching. Measure the number of nodes on 30 random problems after each change. You have written an ablation study of a MILP solver.
:::

::: quiz
Q: In a maximisation, the best plan is 90 and the bound of a branch is 88. What happens?
- We must search the branch
+ We throw the branch away
- We change the objective
! Not even the optimistic value of this branch beats 90.
Q: The solver stops with a gap of 3%. What may you write in your paper?
- "The solution is optimal"
+ "The solution is within 3% of the optimum"
- "The heuristic is 97% correct"
! The bound proves this statement.
Q: What does a cutting plane remove?
- Good integer plans
+ Fractional solutions of the relaxation
- Constraints that are not needed
! A valid cut never removes a whole-number plan.
:::

::: try
1. Change the search in `branch_and_bound` from best-bound to depth-first (use a stack). Compare the number of visited parts.
2. Find a cover cut for a bag of 15 kg and items of 8, 7, 6 and 4 kg.
3. Read the report in this chapter again. Which two actions would you try first?
:::

::: answer
```python
def depth_first(c, A, b):
    n = len(c)
    best, visited, stack = -np.inf, 0, [((0,) * n, (1,) * n)]
    while stack:
        lo, hi = stack.pop()
        r = linprog(-np.array(c), A_ub=A, b_ub=b, bounds=list(zip(lo, hi)))
        visited += 1
        if r.status != 0 or -r.fun <= best + 1e-9:
            continue
        if np.abs(r.x - r.x.round()).max() < 1e-6:
            best = -r.fun
            continue
        k = int(np.argmax(np.minimum(r.x, 1 - r.x)))
        for v in (0, 1):
            l2, h2 = list(lo), list(hi)
            l2[k] = h2[k] = v
            stack.append((tuple(l2), tuple(h2)))
    return best, visited

print(
    "depth first: ",
    depth_first(value, weight, weight.sum(axis=1) // 3),
    "  best bound:",
    (best, visited),
)
```
For question 2: items of 8, 6 and 4 kg weigh 18 kg together, so at most two of them fit. For question 3: give the solver a good starting plan, and strengthen the formulation, because the root bound is about 5% below the final value.
:::

::: papers
- A. H. Land and A. G. Doig (1960), *An Automatic Method of Solving Discrete Programming Problems*, Econometrica 28(3). The birth of branch and bound.
- R. E. Gomory (1958), *Outline of an algorithm for integer solutions to linear programs*, Bulletin of the AMS 64.
- T. Achterberg (2007), *Constraint Integer Programming*, PhD thesis, TU Berlin. The insides of a modern solver.
- R. E. Bixby (2012), *A Brief History of Linear and Mixed-Integer Programming Computation*, Documenta Mathematica.
:::
