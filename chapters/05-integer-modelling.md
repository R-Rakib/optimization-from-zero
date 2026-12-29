---
title: Integer Programming and the Art of Modelling
part: 1
time: 65 min
lead: Open the factory or not. Hire three people, not 2.7. With whole-number and yes-no decisions you can describe almost everything in business and engineering. This chapter is a toolbox of modelling patterns.
goals: Use binary variables for choices and logic; Write fixed costs, either-or rules and piecewise curves; Avoid the big-M trap; Recognise strong and weak formulations
---
## Why rounding is not enough

If half chairs are not allowed, can we solve the linear program and round? Sometimes. Often not. Move the limit of the bag and compare.

{{w:bb}}

Rounding down can waste a lot, and rounding up can break the rules. For yes-no decisions, rounding 0.5 of a factory has no meaning at all.

A **mixed-integer linear program** (MILP) is a linear program in which some variables must be whole. A **binary** variable can only be 0 or 1.

## Binary variables speak logic

Let $y_i = 1$ mean "project $i$ is chosen".

| Sentence | Constraint |
|---|---|
| at most 3 projects | $\sum_i y_i \le 3$ |
| A and B not together | $y_A + y_B \le 1$ |
| if A then B | $y_A \le y_B$ |
| A or B (or both) | $y_A + y_B \ge 1$ |
| either A or B, exactly one | $y_A + y_B = 1$ |
| C only if A **and** B | $y_C \le y_A,\; y_C \le y_B$ |
| if A and B, then also C | $y_C \ge y_A + y_B - 1$ |

```python
import highspy
import numpy as np

def new_model(seconds=60):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", float(seconds))
    return h

value = {"A": 9, "B": 5, "C": 7, "D": 4, "E": 8}
money = {"A": 5, "B": 2, "C": 4, "D": 1, "E": 5}
h = new_model()
y = h.addBinaries(list(value))
h.addConstr(h.qsum(money[i] * y[i] for i in value) <= 11)  # budget
h.addConstr(y["A"] + y["E"] <= 1)  # not both
h.addConstr(1 * y["C"] <= y["B"])  # C needs B
h.maximize(h.qsum(value[i] * y[i] for i in value))
print(
    "choose",
    [i for i in value if h.val(y[i]) > 0.5],
    "value",
    h.getObjectiveValue(),
)
```

::: story Light switches
Binary variables are light switches in a house. Alone, each one is trivial. With wires between them you can build rules: this lamp only if that one is on, never both, at least one at night. A computer is nothing but such switches, and this is why binary variables can describe any logical rule.
:::

## Fixed costs

Running a machine costs 900 to start, plus 12 for each unit. The cost curve jumps at zero. We need the amount $x$ and a switch $y$:

$$\text{cost} = 12x + 900y, \qquad x \le M y$$

If $y = 0$, then $x$ must be 0. If $y = 1$, then $x$ may grow up to $M$. The number $M$ should be a true upper limit of $x$, for example the capacity.

```python
machines = {
    "old": (100, 21, 60),
    "medium": (500, 14, 80),
    "new": (1400, 8, 150),
}  # start cost, unit cost, capacity

def produce(demand):
    h = new_model()
    x = h.addVariables(list(machines), lb=0)
    y = h.addBinaries(list(machines))
    for k, (f, c, cap) in machines.items():
        h.addConstr(x[k] <= cap * y[k])
    h.addConstr(h.qsum(x[k] for k in machines) >= demand)
    h.minimize(
        h.qsum(f * y[k] + c * x[k] for k, (f, c, _) in machines.items())
    )
    return {
        k: round(h.val(x[k])) for k in machines if h.val(y[k]) > 0.5
    }, h.getObjectiveValue()

for d in (40, 80, 120, 200):
    print(f"demand {d:3}:", *produce(d))
```

The best machine changes with the demand. No linear model can show such jumps.

A similar pattern gives a **minimum lot**: either nothing or at least 30 units. Write $30y \le x \le My$.

## Either this rule or that one

Two jobs share one machine. Either job 1 finishes before job 2 starts, or the other way round:

$$s_1 + p_1 \le s_2 + M(1 - y), \qquad s_2 + p_2 \le s_1 + My$$

When $y = 1$, the first rule holds, and the second is switched off by the large number. This **big-M** method is powerful, and it is dangerous.

::: warn The big-M trap
If $M$ is too small, you forbid good plans without noticing. If it is too large, two bad things happen. The relaxation becomes useless, so the solver is slow. And a tiny rounding error, $y = 0.000001$, multiplied by $M = 10^9$ allows $x = 1000$ although the switch looks off. Always calculate the smallest valid $M$ for **each** constraint from the data.
:::

```python
def factories(M_kind):
    rng = np.random.default_rng(1)
    I, J = range(12), range(30)
    f, c, d = (
        rng.integers(400, 900, 12),
        rng.uniform(1, 20, (12, 30)),
        rng.integers(5, 20, 30),
    )
    h = new_model()
    x = h.addVariables(12, 30, lb=0)
    y = h.addBinaries(12)
    for j in J:
        h.addConstr(h.qsum(x[i, j] for i in I) == int(d[j]))
    for i in I:
        if M_kind == "one big M":
            h.addConstr(h.qsum(x[i, j] for j in J) <= 100_000 * y[i])
        elif M_kind == "smallest M":
            h.addConstr(h.qsum(x[i, j] for j in J) <= int(d.sum()) * y[i])
        else:
            [h.addConstr(x[i, j] <= int(d[j]) * y[i]) for j in J]
    obj = h.qsum(int(f[i]) * y[i] for i in I) + h.qsum(
        c[i, j] * x[i, j] for i in I for j in J
    )
    h.setOptionValue("solve_relaxation", True)
    h.minimize(obj)
    lp = h.getObjectiveValue()
    h.setOptionValue("solve_relaxation", False)
    h.minimize(obj)
    return lp, h.getObjectiveValue()

for kind in ("one big M", "smallest M", "one rule per customer"):
    lp, ip = factories(kind)
    print(
        f"{kind:22} relaxation {lp:7.1f}   true optimum {ip:7.1f}   gap {(ip - lp) / ip:.1%}"
    )
```

All three models describe the same factory problem and have the same best plan. But their **relaxations**, in which the switches may take values between 0 and 1, are very different. The closer the relaxation is to the truth, the easier the problem. The third form is called **disaggregated**. It has more rules, and it is much stronger. More constraints can make a model **faster**.

## Curves made of straight pieces

Discounts, energy costs and emissions often follow a curve. Cut it into straight pieces. With break points $(a_k, f_k)$ and weights $\lambda_k \ge 0$ that add up to 1:

$$x = \sum_k a_k\lambda_k, \qquad f(x) \approx \sum_k f_k \lambda_k$$

Only **neighbouring** weights may be positive. If the curve bends in the good direction (convex cost to be minimised), this happens by itself. For discounts it does not, and we need a binary variable for each piece.

```python
points = [0, 50, 120, 200]
price = [0, 500, 1010, 1450]  # total price with discounts: it bends down

def pay(amount):
    h = new_model()
    lam = h.addVariables(4, lb=0)
    z = h.addBinaries(3)
    h.addConstr(h.qsum(lam[k] for k in range(4)) == 1)
    h.addConstr(h.qsum(z[k] for k in range(3)) == 1)
    for k in range(4):
        h.addConstr(
            1 * lam[k] <= h.qsum(z[p] for p in (k - 1, k) if 0 <= p < 3)
        )  # only neighbours
    h.addConstr(h.qsum(points[k] * lam[k] for k in range(4)) == amount)
    h.minimize(h.qsum(price[k] * lam[k] for k in range(4)))
    return round(h.getObjectiveValue(), 1)

print(
    "price for 25, 50, 85 and 160 units:", [pay(q) for q in (25, 50, 85, 160)]
)
```

## Products of variables

Papers often contain $y \cdot x$: a cost that counts only if a route is open. The product of a **binary** $y$ and a bounded $x \in [0, U]$ can be made linear exactly. Replace it by $w$ with

$$w \le U y, \quad w \le x, \quad w \ge x - U(1 - y), \quad w \ge 0$$

The product of two binaries is the same with $U = 1$. The product of two **continuous** variables cannot be made exactly linear. Use a nonlinear solver, pieces, or the approximation by **McCormick** (Chapter 11).

## Symmetry: when all trucks look alike

If you have 10 equal trucks, each plan exists in $10!$ versions with other truck numbers. The solver wastes time by looking at all of them. Break the symmetry: demand that truck 1 is used before truck 2, or that loads are sorted.

```python
def bins(items, cap, break_symmetry):
    n = len(items)
    h = new_model(20)
    y = h.addBinaries(n)
    x = h.addBinaries(n, n)
    for i in range(n):
        h.addConstr(h.qsum(x[i, b] for b in range(n)) == 1)
    for b in range(n):
        h.addConstr(
            h.qsum(int(items[i]) * x[i, b] for i in range(n)) <= cap * y[b]
        )
    if break_symmetry:
        for b in range(n - 1):
            h.addConstr(1 * y[b] >= y[b + 1])
        for i in range(n):
            for b in range(i + 1, n):
                h.addConstr(
                    1 * x[i, b] <= 0
                )  # item i goes into one of the first i+1 bins
    h.minimize(h.qsum(y[b] for b in range(n)))
    i = h.getInfo()
    return (
        round(h.getObjectiveValue()),
        i.mip_node_count,
        i.simplex_iteration_count,
    )

items = np.random.default_rng(5).integers(20, 60, 16)
for s in (False, True):
    b, nodes, it = bins(items, 100, s)
    print(f"symmetry broken: {str(s):5}  boxes {b}   simplex steps {it}")
```

## Going deeper: what makes a formulation ideal?

Draw all whole-number plans as dots. Many polyhedra contain exactly these dots and no others. The best possible one is the tightest: the **convex hull** of the dots. If you know the hull, a simple LP solves the integer problem, because all its corners are whole.

A formulation $P_1$ is **stronger** than $P_2$ if $P_1 \subset P_2$ and both contain the same dots. This is a precise, provable statement, and papers love it. The disaggregated rules above are stronger than the aggregated one: add $x_{ij} \le d_j y_i$ over all $j$ and you get $\sum_j x_{ij} \le (\sum_j d_j) y_i$, but not the other way round.

**Totally unimodular matrices.** If every square part of $A$ has determinant $-1$, 0 or 1, and $b$ is whole, then all corners are whole. Transport, assignment, shortest path and flow problems have this property. This is why Chapter 7 needs no integer variables.

```python
from itertools import combinations

def worst_determinant(A, k):
    m, n = A.shape
    return max(
        abs(round(np.linalg.det(A[np.ix_(r, c)])))
        for r in combinations(range(m), k)
        for c in combinations(range(n), k)
    )

T = np.array(
    [
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
        [1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 1],
    ]
)  # transport, 2 x 3
odd = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]])  # a triangle of conflicts
print(
    "transport matrix:",
    [worst_determinant(T, k) for k in (1, 2, 3, 4, 5)],
    "  triangle:",
    [worst_determinant(odd, k) for k in (1, 2, 3)],
)
```

The triangle has a determinant of 2, and its relaxation gives the famous half-solution $(\frac12, \frac12, \frac12)$.

**Extended formulations.** Sometimes more **variables** give a stronger model. In lot sizing (Chapter 23), the variable "amount made in week $s$ for use in week $t$" is much stronger than "amount made in week $s$". You climb into a larger space, where the hull is simple.

**Indicator constraints.** Commercial solvers let you write "if $y = 1$ then $ax \le b$" directly. It is safer than a bad big-M. If you know a tight M, the M is usually faster.

::: challenge
Take the uncapacitated location model above. Prove on paper that the disaggregated relaxation is contained in the aggregated one, and find a small example with two sites and two customers in which the first gives a whole-number solution and the second does not.
:::

::: quiz
Q: How do you write "if we open the depot in Khulna, we must open the one in Jashore"?
- $y_K + y_J = 1$
+ $y_K \le y_J$
- $y_K \ge y_J$
! If Khulna is 1, Jashore must be at least 1.
Q: What is a good value for big-M in $x \le My$?
- $10^9$, to be safe
- 1
+ The smallest number that x can never exceed
! Tight values give strong relaxations and fewer rounding errors.
Q: You add 500 constraints and the model becomes faster. How is that possible?
+ They bring the relaxation closer to the whole-number plans
- The solver ignores them
- It is a measuring error
! A stronger formulation leads to a smaller search tree.
:::

::: try
1. A company buys at least 100 units from a supplier or nothing. Add this to the machine example.
2. Write "at least two of A, B, C must be chosen, but if D is chosen, all three are needed".
3. Write $w = x_1 x_2$ for two binary variables, and test all four cases with code.
:::

::: answer
For question 2: $y_A + y_B + y_C \ge 2 + y_D$.

```python
for a in (0, 1):
    for b in (0, 1):
        r = []
        for sense in ("min", "max"):
            h = new_model()
            w = h.addVariable(lb=0, ub=1)
            h.addConstr(w <= a)
            h.addConstr(w <= b)
            h.addConstr(w >= a + b - 1)
            h.minimize(1 * w) if sense == "min" else h.maximize(1 * w)
            r.append(round(h.val(w)))
        print(a, b, "-> w can only be", set(r))
```
:::

::: papers
- G. P. McCormick (1976), *Computability of global solutions to factorable nonconvex programs*, Mathematical Programming 10.
- J. P. Vielma (2015), *Mixed Integer Linear Programming Formulation Techniques*, SIAM Review 57(1).
- Book: L. A. Wolsey, *Integer Programming*, 2nd edition (Wiley, 2020). The standard reference.
:::
