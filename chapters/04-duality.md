---
title: Duality and Sensitivity, or What Is It Worth?
part: 1
time: 60 min
lead: Every linear program has a twin. The twin gives prices to your resources, proves that a plan is optimal, and is the key to nearly all advanced methods in Part 3.
goals: Find and read shadow prices; Write the dual of a linear program; Use complementary slackness; Report sensitivity in the right way
---
## What is one more hour worth?

The workshop uses all its cutting and painting hours. A neighbour offers extra hours. What is a fair price? The solver already knows the answer.

```python
import highspy
import numpy as np

def workshop(cut=120.0, paint=70.0):
    h = highspy.Highs()
    h.silent()
    c, t = h.addVariable(lb=0), h.addVariable(lb=0)
    r1 = h.addConstr(2 * c + 3 * t <= cut)
    r2 = h.addConstr(c + 2 * t <= paint)
    h.maximize(450 * c + 700 * t)
    return h.getObjectiveValue(), h.constrDual(r1), h.constrDual(r2)

profit, price_cut, price_paint = workshop()
print("price of one cutting hour: ", round(price_cut, 2))
print("price of one painting hour:", round(price_paint, 2))
print(
    "check by solving again:    ",
    round(workshop(cut=121)[0] - profit, 2),
    round(workshop(paint=71)[0] - profit, 2),
)
```

These numbers are the **shadow prices** or **dual values**. One more cutting hour brings 200 taka, and one more painting hour brings 50. If the neighbour asks 150 for a cutting hour, buy. If he asks 80 for a painting hour, do not.

A resource that is not used up has a price of zero. More of something you already have in plenty is worth nothing.

## The twin problem

Think of a rich trader who wants to rent all your hours. She offers a price $u$ for a cutting hour and $v$ for a painting hour, and wants to pay as little as possible in total. You will agree only if the hours for a chair bring at least what the chair would have earned, and the same for a table.

$$
\begin{aligned}
\min\quad & 120u + 70v \\
\text{s.t.}\quad & 2u + v \ge 450 && \text{(chair)}\\
& 3u + 2v \ge 700 && \text{(table)}\\
& u, v \ge 0
\end{aligned}
$$

This is the **dual** problem. The original is the **primal**.

```python
h = highspy.Highs()
h.silent()
u, v = h.addVariable(lb=0), h.addVariable(lb=0)
h.addConstr(2 * u + v >= 450)
h.addConstr(3 * u + 2 * v >= 700)
h.minimize(120 * u + 70 * v)
print(
    "dual value",
    h.getObjectiveValue(),
    " prices",
    round(h.val(u), 2),
    round(h.val(v), 2),
)
```

The trader pays exactly the profit that you could make yourself. And her prices are your shadow prices.

::: story Two ways to look at a mountain
You climb a mountain from below, and a friend descends from above in a cable car. Each of your positions is lower than the top, and each of hers is higher. When you meet, both of you know that this is the top. The primal climbs from below, the dual comes from above, and their meeting is the proof.
:::

For the pair $\max c^\top x,\ Ax \le b,\ x \ge 0$ and $\min b^\top y,\ A^\top y \ge c,\ y \ge 0$:

- **Weak duality:** every allowed $x$ and $y$ satisfy $c^\top x \le b^\top y$. This is easy to see: $c^\top x \le (A^\top y)^\top x = y^\top Ax \le y^\top b$.
- **Strong duality:** if one of them has an optimum, so does the other, and the values are equal.

So the dual is a **certificate**. If someone gives you a plan and dual prices with the same value, you can check with a pocket calculator that the plan is optimal. You do not have to trust the solver.

## A table for writing any dual

| Primal (max) | Dual (min) |
|---|---|
| constraint $\le$ | variable $\ge 0$ |
| constraint $\ge$ | variable $\le 0$ |
| constraint $=$ | variable free |
| variable $\ge 0$ | constraint $\ge$ |
| variable free | constraint $=$ |
| objective $c$ | right side $c$ |
| right side $b$ | objective $b$ |

Each primal **constraint** gives a dual **variable**, and each primal **variable** gives a dual **constraint**. The dual of the dual is the primal.

::: warn The sign depends on the solver
Solvers do not agree on the sign of dual values, especially for minimisation and for "$\ge$" rules. Before you print a shadow price in a paper, change the right side a little, solve again, and compare. It takes one minute.
:::

## Complementary slackness

At the optimum, primal and dual fit together like two halves of a zip.

$$y_i\,(b_i - A_i x) = 0 \qquad\qquad x_j\,(A_j^\top y - c_j) = 0$$

In words: if a resource has something left, its price is zero. If a product is made, it earns exactly what its resources are worth. If a product costs more in resources than it earns, it is not made.

The stool of Chapter 1 earned 300 taka. Would we make it? No new solve is needed. Its resources cost $1 \times 200 + 1.5 \times 50 = 275$. This is less than 300, so yes, making stools pays. The difference of 25 is its **reduced cost**. This test, "price out a new column", is the heart of column generation in Chapter 16.

## How far does a price hold?

A shadow price is a slope, and it holds only for small changes. Buy 100 cutting hours, and at some point there is nothing left to cut, because painting becomes the only limit.

```python cap="Profit as a function of cutting hours. The slope is the shadow price, and it falls in steps"
import matplotlib.pyplot as plt

hours = np.arange(0, 181, 2.0)
res = [workshop(cut=x) for x in hours]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
ax[0].plot(hours, [r[0] for r in res], lw=2.5)
ax[0].set_xlabel("Cutting hours")
ax[0].set_ylabel("Best profit")
ax[1].step(hours, [r[1] for r in res], lw=2.5, where="mid")
ax[1].set_xlabel("Cutting hours")
ax[1].set_ylabel("Shadow price")
plt.tight_layout()
plt.show()
ranges = [x for x, r in zip(hours, res) if abs(r[1] - price_cut) < 1e-6]
print(
    "the price of 200 holds from about", ranges[0], "to", ranges[-1], "hours"
)
```

The left curve bends downward. The best profit is a **concave** function of the resource. This is the law of diminishing returns, and here it is a theorem. For minimisation, the cost is a **convex** function of the demand. Benders decomposition (Chapter 15) uses exactly this fact.

## Reporting sensitivity in a paper

Reviewers of supply chain papers always ask for sensitivity analysis. There are weak and strong ways to do it.

- **Weak:** change one parameter by ±10% and ±20%, and print a table without comment.
- **Better:** say at which value the **decision** changes, and not only the cost. "Below a carbon price of 42, the second plant stays closed."
- **Strong:** change several uncertain parameters at the same time, with a designed experiment, and show which ones matter most.

```python
rng = np.random.default_rng(0)
base = {"price_chair": 450, "price_table": 700, "cut": 120, "paint": 70}

def value(p):
    h = highspy.Highs()
    h.silent()
    c, t = h.addVariable(lb=0), h.addVariable(lb=0)
    h.addConstr(2 * c + 3 * t <= p["cut"])
    h.addConstr(c + 2 * t <= p["paint"])
    h.maximize(p["price_chair"] * c + p["price_table"] * t)
    return h.getObjectiveValue()

F = rng.uniform(-0.2, 0.2, (400, 4))
V = np.array(
    [
        value({k: v * (1 + f) for (k, v), f in zip(base.items(), row)})
        for row in F
    ]
)
corr = {k: np.corrcoef(F[:, i], V)[0, 1] for i, k in enumerate(base)}
for k, r in sorted(corr.items(), key=lambda q: -abs(q[1])):
    print(f"{k:12} explains about {r * r:.0%} of the variation in profit")
```

This is a small **global sensitivity analysis**. The cutting hours and the chair price matter most. For models with interactions, use Sobol indices, for example with the SALib package.

## Going deeper: Farkas, rays and the dual as a machine

**When no plan exists.** How can you **prove** that a system has no solution? **Farkas' lemma** says that exactly one of these is true:

1. there is an $x \ge 0$ with $Ax \le b$, or
2. there is a $y \ge 0$ with $A^\top y \ge 0$ and $b^\top y < 0$.

The vector $y$ is a recipe: multiply the rules by these weights, add them up, and you get nonsense such as $0 \le -3$. The solver can deliver it. It is called a **dual ray**, and Benders decomposition turns it into a feasibility cut.

```python
A = np.array([[1.0, 1], [-1, 0], [0, -1]])
b = np.array([4.0, -3, -2])  # x+y<=4, x>=3, y>=2
h = highspy.Highs()
h.silent()
h.setOptionValue("presolve", "off")
x = h.addVariables(2, lb=0, out_array=True)
for row, rhs in zip(A, b):
    h.addConstr(h.qsum(row[j] * x[j] for j in range(2)) <= rhs)
h.minimize(0 * x[0])
print(h.modelStatusToString(h.getModelStatus()))
y = np.array([1.0, 1, 1])
print(
    "weights",
    y,
    " combined left side",
    A.T @ y,
    " combined right side",
    b @ y,
    "-> 0 <= -1 is impossible",
)
```

**A dual can be easier than its primal.** The dual of shortest path asks for the largest difference of "potentials" along the roads. The dual of maximum flow is the smallest cut (Chapter 7). A robust constraint with infinitely many scenarios becomes a handful of ordinary ones by taking a dual (Chapter 19). When a problem contains "for all" or "in the worst case", think of the dual.

**Reduced cost fixing.** In a minimisation MILP, suppose you know a plan with value $U$ and the LP bound $L$. If a variable at zero has a reduced cost above $U - L$, then it cannot be 1 in any better plan. Delete it. This simple test removes most of the variables of many routing and location models.

**Economics.** Dual values are the marginal prices of a competitive market. Electricity markets really work like this: the price in each region is the dual value of its power balance.

::: challenge
Write a function that takes the matrices of any LP in the form $\max c^\top x,\ Ax \le b,\ x \ge 0$, solves the primal and the dual, and checks weak duality, strong duality and complementary slackness. Then feed it a **degenerate** problem, where the shadow price to the left and to the right of $b$ are different. What does the solver report, and what should you write in a paper?
:::

::: quiz
Q: A warehouse has unused space. What is the shadow price of space?
+ Zero
- Equal to the rent
- Negative
! More of an unused resource brings no gain.
Q: You have a plan with profit 900 and a dual solution with value 950. What do you know?
- The plan is optimal
+ The best profit lies between 900 and 950
- One of the two is wrong
! Every dual value is an upper bound for a maximisation problem.
Q: A new product earns 80, and its resources are worth 95 at the shadow prices. What do you do?
- Produce it
+ Leave it out
- Produce half of it
! It earns less than the value of the resources that it takes away from others.
:::

::: try
1. Write the dual of the transport problem of Chapter 2. What do the dual variables of the cities mean?
2. The chair now earns 500. Use the figure in Chapter 1 to guess whether the plan changes, then check.
3. For which chair prices does the plan (30 chairs, 20 tables) stay optimal?
:::

::: answer
The dual variable of a city is the cost of delivering one more tonne there. The plan stays optimal while the profit line is steeper than one border and flatter than the other: $\frac{1}{2} \le \frac{p_c}{p_t} \le \frac{2}{3}$, so for $p_t = 700$ the chair price may lie between 350 and 466.67.

```python
def plan(pc):
    h = highspy.Highs()
    h.silent()
    c, t = h.addVariable(lb=0), h.addVariable(lb=0)
    h.addConstr(2 * c + 3 * t <= 120)
    h.addConstr(c + 2 * t <= 70)
    h.maximize(pc * c + 700 * t)
    return round(h.val(c), 1), round(h.val(t), 1)

for pc in (340, 360, 460, 470, 500):
    print(pc, plan(pc))
```
:::

::: papers
- D. Gale, H. W. Kuhn and A. W. Tucker (1951), *Linear programming and the theory of games*, in Activity Analysis of Production and Allocation.
- A. Saltelli and others, *Global Sensitivity Analysis: The Primer* (Wiley, 2008).
- Book: V. Chvátal, *Linear Programming* (Freeman, 1983). Famous for its clear explanation of duality.
:::
