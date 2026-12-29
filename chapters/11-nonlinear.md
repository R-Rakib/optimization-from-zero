---
title: Nonlinear and Convex Optimisation
part: 3
time: 65 min
lead: The world is curved. Fuel grows faster than speed, big orders get discounts, and risk hides in a square root. Some curves are easy and some are dangerous. This chapter teaches you to tell them apart.
goals: Recognise convex problems; Use the KKT conditions; Model with cvxpy and second-order cones; Handle products and bent costs with McCormick and piecewise lines
---
## Bowls and mountains

A **convex** function looks like a bowl. If you walk downhill, you always reach the lowest point. A **non-convex** function looks like a mountain landscape. Walking downhill ends in some valley, and nobody tells you whether a deeper one exists.

::: story Looking for the lowest place in the fog
You stand in thick fog and want to reach the lowest point. In a big bowl this is easy: follow the slope. In the hills of Bandarban you will stop at the first pond, and the sea remains far away. The fog is the normal state of an algorithm. It only feels the slope under its feet.
:::

A problem is convex if you **minimise a convex function** over a **convex set** (any line between two allowed points stays inside). Then every local optimum is global. Linear programs are convex. Integer variables destroy convexity, because the points between 0 and 1 are missing.

```python cap="Same method, many starting points. In the bowl all agree; in the hills they do not"
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

bowl = lambda x: (x - 2) ** 2 + 1
hills = lambda x: 0.1 * (x - 2) ** 2 + 2 * np.sin(2.2 * x) + 3
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
g = np.linspace(-6, 9, 400)
for a, f, name in zip(ax, (bowl, hills), ("convex", "not convex")):
    ends = [
        minimize(lambda v: f(v[0]), [s]).x[0] for s in np.linspace(-5, 8, 8)
    ]
    a.plot(g, f(g))
    a.plot(ends, [f(e) for e in ends], "o", color="C1")
    a.set_title(name)
    print(
        f"{name:11} different end points: {sorted({round(float(e), 2) for e in ends})}"
    )
plt.show()
```

## How to recognise convexity

| Convex (good for minimising) | Not convex |
|---|---|
| $x^2$, $e^x$, $\lvert x\rvert$, $\max(x, y)$ | $x \cdot y$ |
| $1/x$ for $x > 0$ | $\sqrt{x}$ (it is concave) |
| length of a vector, $\sqrt{x^2 + y^2}$ | $\sin x$ |
| sums and maxima of convex functions | $y = x^2$ as an **equation** |

**Concave** functions, such as $\sqrt{x}$, are upside-down bowls: fine to maximise, hard to minimise. Quantity discounts are concave costs. That is why they need tricks.

## The conditions of an optimum

Without rules, the slope at the optimum is zero. With rules $g_i(x) \le 0$, we use the **Lagrangian** $L = f(x) + \sum_i \lambda_i g_i(x)$. The **Karush-Kuhn-Tucker (KKT)** conditions say, at an optimum:

1. the plan is allowed: $g_i(x) \le 0$
2. the prices have the right sign: $\lambda_i \ge 0$
3. a rule with slack has the price zero: $\lambda_i g_i(x) = 0$
4. the forces are in balance: $\nabla f(x) + \sum_i \lambda_i \nabla g_i(x) = 0$

You know these from Chapter 4. They are duality for curved problems. For convex problems (with a mild condition) they are also **sufficient**: whoever finds a KKT point has found the optimum.

**Example: a common warehouse.** Two products are ordered in lots $Q_1, Q_2$. The yearly cost of each is $\frac{K_iD_i}{Q_i} + \frac{h_iQ_i}{2}$ (ordering plus storage). Together they need space $\sum a_iQ_i \le A$. KKT gives a neat formula:

$$Q_i = \sqrt{\frac{2K_iD_i}{h_i + 2\lambda a_i}}$$

The price of space $\lambda$ acts like additional storage cost. We only have to find the right $\lambda$.

```python
K, d, hh, a, A = (
    np.array([500.0, 800, 300]),
    np.array([2000.0, 900, 4000]),
    np.array([4.0, 9, 2]),
    np.array([1.0, 2, 0.5]),
    1300.0,
)
Q = lambda lam: np.sqrt(2 * K * d / (hh + 2 * lam * a))
lo, hi = 0.0, 1000.0
if a @ Q(0) > A:
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if a @ Q(mid) > A else (lo, mid)
print("without limit:", Q(0).round(1), " space", round(float(a @ Q(0))))
print(
    "with limit:   ",
    Q(hi).round(1),
    " space",
    round(float(a @ Q(hi))),
    "  price of one unit of space:",
    round(hi, 3),
)
check = minimize(
    lambda q: (K * d / q + hh * q / 2).sum(),
    Q(0) / 2,
    bounds=[(1, None)] * 3,
    constraints={"type": "ineq", "fun": lambda q: A - a @ q},
)
print("general solver:", check.x.round(1))
```

## Modelling with cvxpy

**cvxpy** lets you write a convex problem almost as in a book, and it checks convexity by rules (*disciplined convex programming*). If it accepts your model, the answer is the global optimum.

Example: spread an order over four suppliers. Each has a price and a risk of late delivery, and the risks are related, because two of them use the same port.

```python cap="The cheapest mix is risky. Each point is an optimal compromise"
import cvxpy as cp

price = np.array([10.0, 11, 12.5, 14])
sd = np.array([0.30, 0.26, 0.15, 0.08])
R = np.array(
    [[1, 0.8, 0.1, 0], [0.8, 1, 0.1, 0], [0.1, 0.1, 1, 0.2], [0, 0, 0.2, 1]]
)
S = np.outer(sd, sd) * R
x = cp.Variable(4, nonneg=True)
w = cp.Parameter(nonneg=True)
prob = cp.Problem(
    cp.Minimize(price @ x + w * cp.quad_form(x, cp.psd_wrap(S))),
    [cp.sum(x) == 1, x <= 0.7],
)
pts = []
for v in np.r_[0, np.geomspace(1, 400, 30)]:
    w.value = v
    prob.solve()
    pts.append(
        (
            float(np.sqrt(x.value @ S @ x.value)),
            float(price @ x.value),
            x.value.round(2),
        )
    )
plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-")
plt.xlabel("Risk (standard deviation of the late share)")
plt.ylabel("Average price")
plt.show()
for p in (pts[0], pts[15], pts[-1]):
    print(f"price {p[1]:5.2f}  risk {p[0]:.3f}  shares {p[2]}")
```

This is the portfolio model of Harry Markowitz (1952), used for suppliers in place of shares.

## The cone that logistics loves

A **second-order cone** rule has the form $\lVert Ax + b \rVert \le c^\top x + d$. Modern solvers handle it almost as easily as linear rules. Why is this important for supply chains? Because of **risk pooling**.

If a warehouse serves regions with independent demand, its safety stock is $z\sqrt{\sum_i \sigma_i^2 y_i}$. The square root over the sum means that joining regions saves stock. With binary $y_i$ we have $y_i = y_i^2$, so the root is just the length of a vector, $\lVert(\sigma_1y_1, \dots, \sigma_ny_n)\rVert$, and we have a cone. Section "Going deeper" uses this.

::: key The ladder of difficulty
LP → convex QP → second-order cone → semidefinite: all solvable to global optimality. Every step costs time. Add integers to any of them and you get MILP, MIQP, MISOCP. A general nonlinear problem with integers (MINLP) is the hardest class. Move your model as low on this ladder as you can.
:::

## Products of variables: McCormick

A product $w = x \cdot y$ appears all the time: price times quantity, flow times concentration. If one factor is **binary**, the product becomes exactly linear, with $0 \le x \le U$:

$$w \le Uy, \qquad w \le x, \qquad w \ge x - U(1 - y), \qquad w \ge 0$$

If both are continuous with $x \in [x^l, x^u]$ and $y \in [y^l, y^u]$, four planes enclose the surface. This is the **McCormick envelope** (1976). It is a relaxation: exact at the corners, loose in the middle.

```python
def envelope(x, y, xl, xu, yl, yu):
    return max(xl * y + yl * x - xl * yl, xu * y + yu * x - xu * yu), min(
        xu * y + yl * x - xu * yl, xl * y + yu * x - xl * yu
    )

print("true product at (3.3, 5):", 16.5)
for k in (1, 2, 4, 8):  # cut the range of x into k pieces
    e = 10 / k
    i = min(int(3.3 // e), k - 1)
    lo, hi = envelope(3.3, 5, i * e, (i + 1) * e, 0, 10)
    print(f"  {k} piece(s): between {lo:.1f} and {hi:.1f}")
r_ = np.random.default_rng(0)
P = r_.uniform(0, 10, (20_000, 2))
L = [envelope(*p, 0, 10, 0, 10) for p in P]
pr = P.prod(1)
print(
    "envelope always contains the product:",
    all(l - 1e-9 <= v <= u + 1e-9 for (l, u), v in zip(L, pr)),
)
L4 = []
for p in P:
    i = min(int(p[0] // 2.5), 3)
    L4.append(envelope(*p, 2.5 * i, 2.5 * (i + 1), 0, 10))
print(
    "average width of the envelope: 1 piece",
    round(float(np.mean([u - l for l, u in L])), 2),
    "  4 pieces",
    round(float(np.mean([u - l for l, u in L4])), 2),
)
```

Solvers for non-convex problems (SCIP, Gurobi, BARON, Couenne) work exactly like this. They relax with envelopes, split the ranges, and relax again. It is called **spatial branch and bound**.

## Bent costs with straight pieces

Fuel against speed, discounts, and economies of scale can be approximated by straight pieces.

- **Convex and minimised** (fuel, overtime): write one rule per piece. No binaries are needed.
- **Concave** (discounts, economies of scale): binary variables must choose the piece.

```python
import highspy

curve = (
    lambda q: 60 * q**0.6
)  # economies of scale: each further tonne is cheaper

def plan(pieces, demand=100.0, fixed=(0.0, 40.0), extra=(0.0, 0.4)):
    """Two plants with the same concave curve; plant 2 has a start-up and a freight cost."""
    b = np.linspace(0, demand, pieces + 1)
    h = highspy.Highs()
    h.silent()
    obj, total = 0, 0
    for p in range(2):
        y = h.addBinaries(pieces)
        lam = h.addVariables(
            pieces, 2, lb=0
        )  # inside piece k: a mix of its two ends
        for k in range(pieces):
            h.addConstr(lam[k, 0] + lam[k, 1] == y[k])
        h.addConstr(h.qsum(y[k] for k in range(pieces)) <= 1)
        q = h.qsum(
            float(b[k]) * lam[k, 0] + float(b[k + 1]) * lam[k, 1]
            for k in range(pieces)
        )
        h.addConstr(q <= 80)
        obj = (
            obj
            + h.qsum(
                float(curve(b[k])) * lam[k, 0]
                + float(curve(b[k + 1])) * lam[k, 1]
                for k in range(pieces)
            )
            + extra[p] * q
            + h.qsum(fixed[p] * y[k] for k in range(pieces))
        )
        total = total + q
    h.addConstr(total == demand)
    h.minimize(obj)
    return h.getObjectiveValue()

fine = min(
    curve(q) + curve(100 - q) + (40 + 0.4 * (100 - q) if q < 100 else 0)
    for q in np.linspace(20, 80, 6001)
)
for n in (2, 4, 8, 16):
    v = plan(n)
    print(f"{n:2} pieces: cost {v:8.2f}   error {abs(v - fine) / fine:.2%}")
```

A few pieces are enough. More pieces make the model slower and the result only a little better.

## Going deeper: joint location and inventory

Chapter 10 ignored stock. But if ten warehouses each keep safety stock, the company holds much more than one central warehouse would. Daskin, Coullard and Shen (2002), and Shen, Coullard and Daskin (2003), put both into one model:

$$\min \sum_j f_jy_j + \sum_{i,j} c_{ij}\mu_ix_{ij} + \sum_j \Big( \underbrace{K\sqrt{\textstyle\sum_i \mu_i x_{ij}}}_{\text{order cost and cycle stock}} + \underbrace{hz\sqrt{L\textstyle\sum_i \sigma_i^2x_{ij}}}_{\text{safety stock}} \Big)$$

It looks terrible, because square roots are concave. But $x_{ij}$ is binary, so $\sum_i \mu_ix_{ij} = \sum_i(\sqrt{\mu_i}\,x_{ij})^2$. Both terms are lengths of vectors. Atamtürk, Berenguer and Shen (2012) used this to write it as a **conic integer program** and solved large cases with a standard solver.

We solve a small one by **outer approximation**. A cone is the border of infinitely many planes. We add the plane that touches the cone at the present solution, solve the MILP again, and repeat. For $t \ge \lVert v \circ x \rVert$, the plane at $\bar x$ is $t \ge \sum_i v_i^2\bar x_i x_i / \lVert v \circ \bar x \rVert$.

```python
rng = np.random.default_rng(5)
n, m = 14, 6
pos, sit = rng.uniform(0, 100, (n, 2)), rng.uniform(0, 100, (m, 2))
D = np.linalg.norm(pos[:, None] - sit[None], axis=2)
mu = rng.uniform(20, 90, n)
var = (rng.uniform(0.3, 0.6, n) * mu) ** 2
f = rng.uniform(2500, 4000, m)

def joint(pool, KK=60.0, hz=25.0):
    h = highspy.Highs()
    h.silent()
    y, x, t = (
        h.addBinaries(m),
        h.addBinaries(n, m),
        h.addVariables(m, 2, lb=0),
    )
    V = [KK * np.sqrt(mu), hz * np.sqrt(var)]
    for i in range(n):
        h.addConstr(h.qsum(x[i, j] for j in range(m)) == 1)
        [h.addConstr(1 * x[i, j] <= y[j]) for j in range(m)]
    rounds = 0
    while True:
        h.minimize(
            h.qsum(
                f[j] * y[j] + (t[j, 0] + t[j, 1] if pool else 0)
                for j in range(m)
            )
            + h.qsum(
                1.0 * D[i, j] * mu[i] * x[i, j]
                for i in range(n)
                for j in range(m)
            )
        )
        X = np.array(
            [[round(h.val(x[i, j])) for j in range(m)] for i in range(n)],
            float,
        )
        real = [np.linalg.norm(V[k][:, None] * X, axis=0) for k in (0, 1)]
        add = 0
        rounds += 1
        if pool:
            for j in range(m):
                for k in (0, 1):
                    if real[k][j] > h.val(t[j, k]) + 1e-3 * (1 + real[k][j]):
                        g = V[k] ** 2 * X[:, j] / real[k][j]
                        for jj in range(m):
                            h.addConstr(
                                1 * t[jj, k]
                                >= h.qsum(
                                    float(g[i]) * x[i, jj] for i in range(n)
                                )
                            )  # valid for every site
                        add += 1
        if not add:
            o = X.any(0)
            c = f[o].sum() + (D * mu[:, None] * X).sum()
            return int(o.sum()), c, sum(r.sum() for r in real), rounds

for name, p in [
    ("location first, stock later", False),
    ("both together", True),
]:
    k, c, s, r = joint(p)
    print(
        f"{name:28} sites {k}   location+transport {c:8.0f}   stock {s:7.0f}   total {c + s:8.0f}   (rounds {r})"
    )
```

The joint plan opens fewer sites. It pays more for transport and saves more in stock. Here the total gain is small, and it grows with the holding cost. "First location, then inventory" is a habit of organisations, not a law of nature. Joint models are one of the richest sources of research questions in supply chains.

**Strong convexity and speed.** Gradient descent on a smooth convex function has an error of order $1/k$ after $k$ steps. Nesterov's acceleration (1983) reaches $1/k^2$, and this is the best possible for any method that only uses gradients. The first-order LP solver PDLP (Chapter 32) belongs to this family.

::: challenge
Extend the joint model with a carbon price: transport causes emissions in proportion to distance, and storage in proportion to stock. At which carbon price does the number of open sites change? Draw the number of sites against the price.
:::

::: quiz
Q: Which statement is true for a convex problem?
+ Every local optimum is a global optimum
- It has only one solution
- It contains no constraints
! There may be several optimal points, but all have the same value.
Q: A cost curve is concave and you minimise. What do you need for a correct piecewise model?
- One linear rule per piece
+ Binary variables that choose the piece
- Nothing special
! Without binaries, the solver would mix pieces and pay too little.
Q: The product of a binary and a bounded continuous variable is ...
- only approximately linear
+ exactly linear with four simple rules
- impossible for a MILP
! The four rules are exact at y = 0 and y = 1.
:::

::: try
1. A ship burns $0.0004 v^3$ tonnes of fuel per hour at a speed of $v$ knots. It sails 2,400 nautical miles, and each hour costs 900 in wages and rent. Fuel costs 600 per tonne. Find the best speed with calculus and with code.
2. In the supplier example, add a rule: each supplier gets either nothing or at least 20%. Which class of problem is it now?
3. Is $\max(x, y) \le 5$ a convex rule? And $\max(x, y) \ge 5$?
:::

::: answer
```python
cost = lambda v: 2400 / v * (600 * 0.0004 * v**3 + 900)
best = (900 / (2 * 600 * 0.0004)) ** (1 / 3)
print(
    "formula:",
    round(best, 2),
    "knots;  code:",
    round(
        float(minimize(lambda v: cost(v[0]), [10], bounds=[(1, 40)]).x[0]), 2
    ),
    "knots",
)
print(f"at 20 knots the trip costs {cost(20) / cost(best) - 1:.0%} more")
```
For question 2: a mixed-integer quadratic problem (MIQP). For question 3: the first is convex, because it means $x \le 5$ and $y \le 5$. The second is not: it means "one **or** the other", and "or" needs a binary variable.
:::

::: papers
- H. W. Kuhn and A. W. Tucker (1951), *Nonlinear Programming*. The conditions were found earlier by W. Karush, in a master's thesis of 1939.
- G. P. McCormick (1976), *Computability of global solutions to factorable nonconvex programs*, Mathematical Programming 10.
- Z.-J. M. Shen, C. Coullard and M. S. Daskin (2003), *A Joint Location-Inventory Model*, Transportation Science 37(1).
- Book: S. Boyd and L. Vandenberghe, *Convex Optimization* (Cambridge, 2004). Free on the authors' website.
:::
