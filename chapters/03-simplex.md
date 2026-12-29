---
title: Linear Programming and the Simplex Method
part: 1
time: 65 min
lead: Linear programming is the engine inside almost every method in this book. Here you will see its geometry, and build the famous simplex method with your own hands.
goals: See why the best plan sits at a corner; Turn any LP into standard form; Run the simplex method step by step; Know when interior-point and first-order methods win
---
## What makes a model linear?

A model is linear if each variable is only multiplied by a fixed number, and the results are added. $3x + 5y$ is linear. $xy$, $x^2$ and $|x|$ are not. Linearity makes two promises about the world: twice the product needs twice the resource (**proportionality**), and products do not disturb each other (**additivity**). Always ask whether this is good enough for your problem.

## Corners are enough

Each constraint cuts space into an allowed and a forbidden half. What remains is a shape with flat sides, a **polyhedron**. The objective is a direction. To go as far as possible in this direction, you slide until you touch the last corner.

::: story The highest point of a tent
Stand inside a tent and look for its highest point. It is never in the middle of a flat piece of cloth, unless the whole piece is level. It is at a corner, where the poles meet. A linear objective behaves like height, and the constraints are the cloth.
:::

**Fundamental theorem:** if a linear program has an optimal solution, then at least one corner is optimal. So we only need to look at corners. We can check this for the workshop.

```python cap="All corners of the workshop problem with their profit"
import itertools
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2, 3], [1, 2], [-1, 0], [0, -1.0]])
b = np.array([120, 70, 0, 0.0])
p = np.array([450, 700])
corners = []
for i, j in itertools.combinations(
    range(4), 2
):  # two borders meet in one point
    if abs(np.linalg.det(A[[i, j]])) > 1e-9:
        q = np.linalg.solve(A[[i, j]], b[[i, j]])
        if (A @ q <= b + 1e-9).all():  # is it allowed?
            corners.append(q)
hull = np.array(
    sorted(corners, key=lambda q: np.arctan2(q[1] - 10, q[0] - 20))
)
plt.fill(*hull.T, alpha=0.2)
plt.scatter(*hull.T, zorder=3)
for q in hull:
    plt.annotate(
        f"{p @ q:,.0f}", q, xytext=(6, 6), textcoords="offset points"
    )
plt.xlabel("chairs")
plt.ylabel("tables")
plt.xlim(-3, 70)
plt.ylim(-3, 42)
plt.show()
print("best corner:", max(corners, key=lambda q: p @ q))
```

For large models this simple method is hopeless. With 50 variables and 50 rules there can be more than $10^{28}$ corners. We need a clever walk.

## Standard form and slack

The simplex method wants equations. We turn "$\le$" into "$=$" by adding a **slack variable** that measures what is left over:

$$2c + 3t \le 120 \quad\Longleftrightarrow\quad 2c + 3t + s_1 = 120,\;\; s_1 \ge 0$$

If $s_1 = 0$, the resource is used up, and the constraint is called **binding** or active. A corner is a point where enough variables are zero. The variables that are not forced to zero are the **basis**.

## The simplex method

In 1947 George Dantzig described the walk.

```flow cap="The simplex method walks from corner to corner, always uphill"
Start at a corner -> Does a neighbour improve? -> Enter the best variable -> How far can we go? | ratio test -> New corner -> Repeat until none improves
```

- **Which variable enters?** For each variable outside the basis, compute how much the profit grows per unit. This is the **reduced cost**. Choose a positive one.
- **How far can we go?** Raise it until the first basic variable reaches zero. This **ratio test** keeps us inside the allowed region.
- **When do we stop?** When no reduced cost is positive, no neighbour is better. Because the region has no dents (it is convex), a corner that is better than all its neighbours is better than all corners.

```python
def simplex(A, b, c, show=True):
    """Maximise c x with A x <= b, x >= 0, and b >= 0."""
    m, n = A.shape
    T = np.hstack([A, np.eye(m), b[:, None]]).astype(float)  # the tableau
    z = np.concatenate([c, np.zeros(m + 1)]).astype(float)  # reduced costs
    basis = list(range(n, n + m))  # start: all slack, x = 0
    for step in range(1, 1000):
        enter = int(np.argmax(z[:-1]))
        if z[enter] <= 1e-9:
            x = np.zeros(n + m)
            x[basis] = T[:, -1]
            return x[:n], -z[-1]
        col = T[:, enter]
        if (col <= 1e-9).all():
            raise ValueError("unbounded")
        ratio = np.where(
            col > 1e-9, T[:, -1] / np.where(col > 1e-9, col, 1), np.inf
        )
        leave = int(np.argmin(ratio))
        T[leave] /= T[leave, enter]
        for r in range(m):
            if r != leave:
                T[r] -= T[r, enter] * T[leave]
        z -= z[enter] * T[leave]
        basis[leave] = enter
        if show:
            x = np.zeros(n + m)
            x[basis] = T[:, -1]
            print(
                f"step {step}: variable {enter + 1} enters, x = {x[:n].round(2)}, profit = {-z[-1]:.0f}"
            )

x, best = simplex(
    np.array([[2, 3], [1, 2]]), np.array([120, 70]), np.array([450, 700])
)
print("solution", x, " profit", best)
```

::: lines
T = np.hstack([A, np.eye(m), b]) || The table of all equations, with the slack variables in the middle.
enter = argmax(z) || Dantzig's rule: take the variable with the largest gain per unit.
ratio || How far each row lets us go. Rows with a negative entry set no limit.
T[r] -= T[r, enter] * T[leave] || Ordinary elimination, as in school. It rewrites all equations for the new corner.
-z[-1] || The profit so far is collected in the last cell.
:::

Test it on random problems against a professional solver.

```python
from scipy.optimize import linprog

rng = np.random.default_rng(0)
ok = 0
for _ in range(200):
    m, n = rng.integers(2, 12), rng.integers(2, 12)
    A, b, c = (
        rng.uniform(0.1, 5, (m, n)),
        rng.uniform(5, 50, m),
        rng.uniform(-1, 10, n),
    )
    ok += abs(simplex(A, b, c, show=False)[1] + linprog(-c, A, b).fun) < 1e-6
print("same result in", ok, "of 200 random problems")
```

## Special cases that you will meet

- **Many optimal plans.** If the objective is parallel to an edge, all points on the edge are equally good. Solvers return one of them. If your paper says "the model opens site 3", check whether another plan with the same cost does not.
- **Degeneracy.** More rules than necessary meet in one corner. The simplex method may take steps of length zero. Modern codes handle this.
- **No obvious start.** If $x = 0$ is not allowed, a first phase searches for any feasible corner. It minimises the total violation, like the shortage variables of Chapter 2.

```python
import highspy

h = highspy.Highs()
h.silent()
a, b_ = h.addVariable(lb=0), h.addVariable(lb=0)
rule = h.addConstr(a + b_ <= 10)
h.maximize(3 * a + 3 * b_)
v = h.getObjectiveValue()
h.addConstr(3 * a + 3 * b_ >= v)  # keep the optimum, then look at the range
h.minimize(a + 0 * b_)
low = h.val(a)
h.maximize(a + 0 * b_)
print("a can be anything from", low, "to", h.val(a), "at the same profit")
```

This little trick is called **optimality range analysis**. It is a cheap way to be honest about alternative optima.

## Three kinds of algorithms

| Method | Idea | Strong when |
|---|---|---|
| **Simplex** | walks along the edges | the model is solved again and again with small changes |
| **Interior point** (barrier) | goes through the middle, about 20 to 100 steps | one large, difficult LP |
| **First-order** (PDLP) | many cheap steps, only matrix-vector products | giant LPs, on graphics cards |

In theory the simplex method can visit exponentially many corners. Klee and Minty built such an example in 1972. On real problems it usually needs a number of steps close to two or three times the number of rows. Interior-point methods, made famous by Karmarkar in 1984, have a polynomial guarantee.

::: new Linear programming on graphics cards
For decades, GPUs did not help linear programming. Since about 2023 this has changed. The **PDLP** family replaces the solution of large equation systems by simple products of matrices and vectors, and that is exactly what a GPU does well. Versions of it are now found in several commercial and free solvers. Accuracy is lower than with simplex, so the last digits may need a clean-up. Chapter 32 shows the method in twenty lines.
:::

## Tricks that keep a model linear

Many things that look nonlinear can be rewritten.

| You want | Write |
|---|---|
| minimise $\max(a, b)$ | minimise $z$ with $z \ge a$, $z \ge b$ |
| minimise $\lvert a \rvert$ | $a = u - v$ with $u, v \ge 0$; minimise $u + v$ |
| a price that rises with the amount | split the amount into pieces with their own prices |
| a ratio $\frac{a}{b} \le 0.3$ with $b > 0$ | $a \le 0.3\,b$ |

```python
# Share 60 hours of work among three people. Minimise the longest day.
speed = [1.0, 1.4, 0.8]
h = highspy.Highs()
h.silent()
work = h.addVariables(3, lb=0)
longest = h.addVariable(lb=0)
h.addConstr(h.qsum(work[i] for i in range(3)) == 60)
for i in range(3):
    h.addConstr(longest >= work[i] * (1 / speed[i]))
h.minimize(longest)
print(
    "longest:",
    round(h.val(longest), 2),
    " shares:",
    [round(h.val(work[i]), 2) for i in range(3)],
)
```

::: warn Only in the right direction
The trick for the maximum works if the objective **pushes down** on $z$. If you want to maximise a maximum, or minimise a minimum, you need yes-no variables (Chapter 5).
:::

## Going deeper: an interior-point method in thirty lines

The simplex method crawls along the edges. An interior-point method flies through the middle. Consider $\min c^\top x$ with $Ax = b$, $x \ge 0$. The optimality conditions, which Chapter 4 explains, are

$$Ax = b,\quad A^\top y + s = c,\quad x_i s_i = 0,\quad x, s \ge 0$$

The product $x_i s_i = 0$ is the difficult part. So we relax it to $x_i s_i = \mu$ and let $\mu$ shrink to zero. For every $\mu > 0$ there is one solution in the interior. Together these points form the **central path**, which leads to the optimum. In each round we make one Newton step toward the path. Eliminating variables leaves a single system with the matrix $A D A^\top$, where $D = \text{diag}(x/s)$.

```python cap="The interior-point method needs few steps, and each one shrinks the gap by a large factor"
def interior(A, b, c, tol=1e-9):
    m, n = A.shape
    x, s, y = np.ones(n) * 10, np.ones(n) * 10, np.zeros(m)
    gaps = []
    for _ in range(100):
        gap = x @ s / n
        gaps.append(gap)
        if gap < tol and np.abs(A @ x - b).max() < 1e-7:
            break
        mu = 0.1 * gap
        rp, rd, rc = b - A @ x, c - A.T @ y - s, mu - x * s
        d = x / s
        dy = np.linalg.solve((A * d) @ A.T, rp + A @ (d * rd - rc / s))
        ds = rd - A.T @ dy
        dx = rc / s - d * ds
        step = lambda v, dv: min(1, 0.99 / max(1e-12, (-dv / v).max()))
        a_p, a_d = step(x, dx), step(s, ds)
        x += a_p * dx
        y += a_d * dy
        s += a_d * ds
    return x, y, gaps

m, n = 40, 80
A = rng.uniform(0, 1, (m, n))
b = A @ rng.uniform(1, 2, n)
c = rng.uniform(1, 3, n)
x, y, gaps = interior(A, b, c)
print(
    "our value",
    round(c @ x, 6),
    "  HiGHS",
    round(linprog(c, A_eq=A, b_eq=b).fun, 6),
    "  steps",
    len(gaps),
)
plt.semilogy(gaps, "o-")
plt.xlabel("Step")
plt.ylabel("Gap")
plt.show()
```

Real codes add a predictor-corrector step (Mehrotra), use sparse Cholesky factorisation, and finish with a **crossover** that moves to a corner. The crossover matters for integer programming, because branch and bound restarts from corners.

::: challenge
Extend `simplex` with a first phase, so that it accepts any $b$. Then change the entering rule to **Bland's rule** (take the first improving variable). Compare the number of steps of both rules on 500 random problems, and on a Klee-Minty cube of dimension 10.
:::

::: quiz
Q: Why does the simplex method look only at corners?
- Corners are easier to draw
+ If an optimum exists, some corner is optimal
- Inner points are not allowed
! This is the fundamental theorem of linear programming.
Q: A slack variable is 0 in the solution. What does that mean?
+ The resource is completely used
- The resource is worthless
- The constraint can be deleted
! The constraint is binding, and it probably limits the profit.
Q: Which of these is linear in x and y?
- $xy \le 10$
- $\max(x, y)$ in an objective that is maximised
+ $3x - 0.5y \le 10$
! Only fixed numbers multiply the variables.
:::

::: try
1. Run your `simplex` on the workshop with the stool from Chapter 1. How many steps are needed?
2. Fit a line $y = a + bx$ to five points so that the **sum of absolute errors** is minimal. Write it as an LP.
3. Fit the same line so that the **largest** error is minimal.
:::

::: answer
```python
simplex(
    np.array([[2, 3, 1], [1, 2, 1.5]]),
    np.array([120, 70]),
    np.array([450, 700, 300]),
)
X, Y = [1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 15.0]

def fit(kind):
    h = highspy.Highs()
    h.silent()
    a, b = (h.addVariable(lb=-1e6) for _ in range(2))
    e = h.addVariables(5, lb=0)
    z = h.addVariable(lb=0)
    for i in range(5):
        h.addConstr(e[i] >= Y[i] - (a + X[i] * b))
        h.addConstr(e[i] >= (a + X[i] * b) - Y[i])
        h.addConstr(z >= e[i])
    h.minimize(h.qsum(e[i] for i in range(5)) if kind == "sum" else 1 * z)
    return round(h.val(a), 2), round(h.val(b), 2)

print(
    "smallest sum of errors:",
    fit("sum"),
    "  smallest largest error:",
    fit("max"),
)
```
The last point is an outlier. The first line almost ignores it, and the second one is pulled toward it.
:::

::: papers
- G. B. Dantzig, *Linear Programming and Extensions* (Princeton University Press, 1963).
- N. Karmarkar (1984), *A new polynomial-time algorithm for linear programming*, Combinatorica 4.
- D. Applegate and others (2021), [*Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient*](https://arxiv.org/abs/2106.04756). PDLP.
- Book: D. Bertsimas and J. N. Tsitsiklis, *Introduction to Linear Optimization* (Athena Scientific, 1997). The standard text for graduate students.
:::
