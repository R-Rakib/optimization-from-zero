---
title: Building Models in Python
part: 1
time: 55 min
lead: A model for two products fits on a napkin. A model for 200 products, 40 factories and 52 weeks needs order. This chapter shows how professionals keep large models clean, correct and easy to change.
goals: Separate data from the model; Use sets, parameters and variables with an index; Read the mathematical language of papers; Choose a modelling tool
---
## Sets, parameters, variables

Papers describe models with a fixed structure. Learn it once, and you can read almost any of them.

- **Sets** are lists of things: factories $i \in I$, customers $j \in J$, weeks $t \in T$.
- **Parameters** are known numbers: cost $c_{ij}$, demand $d_j$, capacity $s_i$.
- **Variables** are the decisions: the amount $x_{ij}$ sent from $i$ to $j$.

The **transport problem** is the standard example. Three mills send rice to five cities as cheaply as possible.

$$
\begin{aligned}
\min\quad & \sum_{i \in I}\sum_{j \in J} c_{ij}\,x_{ij} \\
\text{s.t.}\quad & \sum_{j \in J} x_{ij} \le s_i && \forall i \in I && \text{(a mill cannot send more than it has)}\\
& \sum_{i \in I} x_{ij} \ge d_j && \forall j \in J && \text{(each city gets what it needs)}\\
& x_{ij} \ge 0 && \forall i, j
\end{aligned}
$$

The symbol $\sum$ means "add up over", and $\forall$ means "for every". One line with $\forall j$ stands for as many constraints as there are cities.

::: story A cooking recipe for any number of guests
A good recipe does not say "take 7 onions". It says "one onion per guest". Then it works for 4 guests and for 400. A good model is written in the same way: with sets and indices, never with fixed numbers inside the formulas.
:::

## From mathematics to code

Keep the data in tables, and let the code follow the mathematics line by line.

```python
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
```

::: lines
h.addVariables(I, J, lb=0) || One variable for every pair. You reach it with `x["Bogura", "Dhaka"]`.
h.qsum(... for j in J) || A fast sum of model terms. It is the $\sum$ of the formula.
name=f"supply_{i}" || Names help you to find mistakes and to read the results.
dtype=float || highspy wants ordinary decimal numbers, and does not accept the whole-number type of NumPy in comparisons.
raise RuntimeError(...) || Never use a plan without looking at the status.
:::

The function does not know that there are three mills. Give it other tables, and it solves another problem.

## Read a model out loud

Before you write code, read each line as a sentence. If you cannot, the line is wrong.

> "For every city, the total amount that arrives from all mills is at least the demand."

Then check the units. The left side is in tonnes, and the right side is in tonnes. If you are adding taka to hours, stop.

::: key Four rules for clean models
1. Data lives in tables, not in the formulas.
2. One function builds and solves the model, and returns plain tables.
3. Every constraint has a name.
4. The code follows the same order as the mathematics in your paper.
:::

## Test a model as you test a bridge

A model that runs is not yet a model that is right. Three small tests catch most mistakes.

```python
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
```

The third one is the most important. An independent checker, written without looking at the model, finds errors that nobody sees in the formulas. In research, publish this checker with your code.

## When the model is infeasible

In real projects, "infeasible" appears often. A helpful trick is to let the rules bend, at a high price. We add a variable for the **shortage** in each city, and see where the model needs it.

```python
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
```

Now the answer is useful. It says **which city** misses how much, and not only "impossible". Many supply chain papers use exactly this construction, and call the penalty the cost of unmet demand.

## Which tool should you use?

All tools below can write the same model. The solver behind them does the real work.

| Tool | Strong points | Typical use |
|---|---|---|
| `highspy` | fast, free, no extra layer | this book, products |
| PuLP | easy, many examples on the web | teaching |
| Pyomo | rich: nonlinear, stochastic, many solvers | research |
| CVXPY | reads like mathematics, checks convexity | finance, control, machine learning |
| OR-Tools CP-SAT | excellent for scheduling and logic | Chapter 8 |
| gurobipy, CPLEX | the strongest commercial solvers | large research models; free licences for students |

Here is the workshop in CVXPY. It also shows a matrix style that suits numerical people.

```python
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
```

And here is the same in the style of Gurobi, which many papers use.

```python norun="Needs the gurobipy package. The free version solves small models. Students can ask for a full academic licence."
import gurobipy as gp

m = gp.Model("transport")
x = m.addVars(supply.index, demand.index, name="x")
m.addConstrs((x.sum(i, "*") <= supply[i] for i in supply.index), "supply")
m.addConstrs((x.sum("*", j) >= demand[j] for j in demand.index), "demand")
m.setObjective(
    gp.quicksum(
        cost.loc[i, j] * x[i, j] for i in supply.index for j in demand.index
    )
)
m.optimize()
```

## Going deeper: sparse models and good numbers

**Create only what you need.** With 100 factories, 1,000 customers and 52 weeks, a full index gives 5.2 million variables. But most routes are never sensible. Make a list of allowed pairs first, and build the model on this list.

```python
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
```

The small model has a fifth of the variables and gives the same answer here. Such a cut can lose the optimum, so mention it in your paper, and check it on some instances. You can also prove it safe with reduced costs (Chapter 4).

**Scaling.** Computers calculate with about 16 digits. If a model contains both 0.0001 and 10,000,000, tiny rounding errors become large. Keep the numbers between about 0.001 and 10,000 by choosing good units: million taka in place of taka, tonnes in place of grams.

**Tolerances.** Solvers accept a constraint that is broken by up to about $10^{-6}$ or $10^{-7}$, and a "whole number" such as 0.9999999. Never write `if x == 1` with a result. Write `if x > 0.5`.

::: challenge
Extend the transport model by several products that share the capacity of the trucks. Write the mathematics first, with a third index $k$, then the code, then an independent checker. Generate a random instance with 20 mills, 100 cities and 10 products, and use a sparse list of routes.
:::

::: quiz
Q: What does $\sum_{i} x_{ij} \ge d_j \;\; \forall j$ say?
- One rule for all cities together
+ One rule for each city
- One rule for each mill
! The sign ∀j means: write this rule again for every city j.
Q: A solver returns 0.9999998 for a yes-no variable. What should you do?
+ Treat it as 1
- Treat it as an error
- Solve again until it is exact
! This is within the tolerance. Test with > 0.5.
Q: Your model is infeasible. What is a useful first step?
- Buy a faster computer
- Remove constraints at random
+ Add shortage variables with a high penalty and see where they are used
! They point to the rules that cannot be met.
:::

::: try
1. Add a rule: no city may receive more than 70% of its demand from one mill. What does this safety cost?
2. Write the plan to a CSV file, with one row for each used route.
3. Take the mathematical model of a paper that you know. List its sets, parameters, variables and constraints in a table.
:::

::: answer
```python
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
```
The rule is a simple form of **multiple sourcing**, a resilience strategy of Chapter 26.
:::

::: papers
- R. Fourer, D. M. Gay and B. W. Kernighan (1990), *A Modeling Language for Mathematical Programming*, Management Science 36(5). The idea of separating model and data.
- W. E. Hart and others (2011), *Pyomo: modeling and solving mathematical programs in Python*, Mathematical Programming Computation 3.
- S. Diamond and S. Boyd (2016), [*CVXPY: A Python-Embedded Modeling Language for Convex Optimization*](https://arxiv.org/abs/1603.00943).
:::
