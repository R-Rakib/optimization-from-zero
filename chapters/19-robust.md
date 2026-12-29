---
title: Robust and Distributionally Robust Optimisation
part: 3
time: 65 min
lead: What if you do not know the probabilities? Robust optimisation asks for a plan that survives everything in a reasonable set, and lets you choose how careful to be.
goals: Build uncertainty sets; Turn a robust rule into a linear one with duality; Solve a two-stage robust design; Understand distributionally robust optimisation
---
## Plans that survive

Stochastic programming needs probabilities. Often you have none: a new product, a new war, a new law. **Robust optimisation** needs only a **set** of possible values, and it demands that the plan works for **every** value in the set.

::: story Packing for the mountains
You do not know the weather. One friend packs for the average: a light jacket. Another packs for the worst case of everything: snow boots, a sun hat, a raft. The first freezes, the second cannot carry the bag. A clever friend says: "Perhaps two of these things go wrong, but surely not all ten on the same day." This third friend has discovered the **budget of uncertainty**.
:::

{{w:robust}}

## The set decides everything

| Set | Meaning | Character |
|---|---|---|
| **Box** | each value anywhere in its interval | very careful |
| **Budget** (Bertsimas and Sim) | at most $\Gamma$ values go to their worst at the same time | adjustable, stays linear |
| **Ellipsoid** | large deviations together are unlikely | needs a cone |
| **Polyhedron** | any linear rules, for example on the total | flexible |

Take the rule $\sum_j a_jx_j \le b$, where $a_j$ lies between $\bar a_j$ and $\bar a_j + \hat a_j$. With a budget $\Gamma$ we need

$$\sum_j \bar a_jx_j + \underbrace{\max_{S,\, |S| \le \Gamma} \sum_{j \in S} \hat a_jx_j}_{\text{worst deviation}} \le b$$

There is a maximum inside a rule, and it covers a huge number of cases. Here duality performs its best trick. Replace the inner **max** by its dual **min**. And a "min $\le$ something" is fulfilled as soon as **one** point is found. So the min simply disappears:

$$\sum_j \bar a_jx_j + \Gamma z + \sum_j p_j \le b, \qquad z + p_j \ge \hat a_jx_j, \qquad z, p_j \ge 0$$

One rule became a few linear rules. A robust LP is an LP again, and a robust MILP is a MILP again.

```python
import highspy
import numpy as np

rng = np.random.default_rng(2)
n = 40
value = rng.integers(20, 60, n).astype(float)
weight = rng.integers(10, 40, n).astype(float)
dev = (weight * rng.uniform(0.1, 0.5, n)).round(1)
CAP = 500.0

def robust(gamma):
    h = highspy.Highs()
    h.silent()
    x, p, z = h.addBinaries(n), h.addVariables(n, lb=0), h.addVariable(lb=0)
    h.addConstr(
        h.qsum(weight[j] * x[j] + p[j] for j in range(n)) + float(gamma) * z
        <= CAP
    )
    for j in range(n):
        h.addConstr(z + p[j] >= dev[j] * x[j])
    h.maximize(h.qsum(value[j] * x[j] for j in range(n)))
    return (
        h.getObjectiveValue(),
        np.array([h.val(x[j]) for j in range(n)]).round(),
    )

real = weight + dev * rng.uniform(-1, 1, (20_000, n))
base = robust(0)[0]
print("Gamma   value   price of robustness   truck overloaded")
for g in (0, 1, 2, 4, 6, 10, 40):
    v, x = robust(g)
    print(
        f"{g:5} {v:7.0f} {1 - v / base:14.1%} {(real @ x > CAP).mean():18.2%}"
    )
```

::: lines
gamma * z + p || The dual of "at most Gamma deviations".
z + p[j] >= dev[j] * x[j] || One dual rule for each uncertain weight.
price of robustness || How much value we give up for safety.
:::

This table is the heart of every robust study. The first steps of safety are cheap. The last ones are expensive and useless: nobody needs protection against 40 disasters at the same time.

## Ellipsoids and cones

If the errors are independent, their sum behaves like $\sqrt{\sum \hat a_j^2x_j^2}$, not like $\sum \hat a_jx_j$. The robust rule $\bar a^\top x + \Omega\lVert \hat a \circ x\rVert_2 \le b$ is a second-order cone (Chapter 11). For independent symmetric errors, it fails with a probability of at most $e^{-\Omega^2/2}$. With $\Omega = 3$ that is about 1%, whatever the distributions are.

## Deciding in two steps

Not everything must be fixed in advance. We **build now**, the demand appears, and then we **ship**. This is two-stage (adaptive) robust optimisation:

$$\min_{y}\; f^\top y + \max_{d \in U}\; \min_{x \in X(y, d)} c^\top x$$

Min, max, min: three levels. The method of **column-and-constraint generation** (Zeng and Zhao, 2013) solves it with a conversation, similar to Benders.

1. The master chooses a design that is good for all demand cases known so far.
2. An enemy looks for the worst demand for this design.
3. This demand case is added to the master, **with its own shipping variables**. Repeat.

```python cap="Few enemy scenarios are enough"
import matplotlib.pyplot as plt

g = np.random.default_rng(9)
I, J = 12, 7
A_, B_ = g.uniform(0, 60, (I, 2)), g.uniform(0, 60, (J, 2))
c = np.linalg.norm(A_[:, None] - B_[None], axis=2).round(1)
nom = g.integers(20, 60, I).astype(float)
up = (nom * 0.6).round()
f = g.uniform(1500, 3000, J).round()
cap = g.integers(120, 240, J).astype(float)
PEN = 120.0

def enemy(y, G):
    """Worst demand for open capacity y: dual of the shipping problem, with z = which demands jump."""
    h = highspy.Highs()
    h.silent()
    z = h.addBinaries(I)
    pi, w = h.addVariables(I, lb=0, ub=PEN), h.addVariables(I, lb=0)
    mu = h.addVariables(J, lb=0)
    h.addConstr(h.qsum(z[i] for i in range(I)) <= G)
    for i in range(I):
        h.addConstr(1 * w[i] <= PEN * z[i])
        h.addConstr(1 * w[i] <= pi[i])
        [h.addConstr(pi[i] - mu[j] <= c[i, j]) for j in range(J)]
    h.maximize(
        h.qsum(nom[i] * pi[i] + up[i] * w[i] for i in range(I))
        - h.qsum(float(cap[j] * y[j]) * mu[j] for j in range(J))
    )
    return h.getObjectiveValue(), nom + up * np.array(
        [round(h.val(z[i])) for i in range(I)]
    )

def ccg(G, log=False):
    h = highspy.Highs()
    h.silent()
    y, eta = h.addBinaries(J), h.addVariable(lb=0)
    ub, hist = np.inf, []
    d = nom.copy()
    while True:
        x, u = h.addVariables(I, J, lb=0), h.addVariables(
            I, lb=0
        )  # new shipping variables for the new demand case
        for i in range(I):
            h.addConstr(
                h.qsum(x[i, j] for j in range(J)) + u[i] >= float(d[i])
            )
        for j in range(J):
            h.addConstr(h.qsum(x[i, j] for i in range(I)) <= cap[j] * y[j])
        h.addConstr(
            eta
            >= h.qsum(c[i, j] * x[i, j] for i in range(I) for j in range(J))
            + h.qsum(PEN * u[i] for i in range(I))
        )
        h.minimize(h.qsum(f[j] * y[j] for j in range(J)) + eta)
        lb = h.getObjectiveValue()
        yb = np.array([round(h.val(y[j])) for j in range(J)], float)
        worst, d = enemy(yb, G)
        if f @ yb + worst < ub:
            ub, keep = f @ yb + worst, yb
        hist.append((lb, ub))
        if ub - lb < 1e-4 * ub:
            return ub, keep, hist

v, y4, hist = ccg(4)
H = np.array(hist)
plt.plot(H[:, 1], "o-", label="best worst case")
plt.plot(H[:, 0], "o-", label="bound")
plt.xlabel("Round")
plt.ylabel("Cost")
plt.xticks(range(len(H)))
plt.legend()
plt.show()
print(
    "rounds:",
    len(hist),
    " enemy scenarios used:",
    len(hist),
    "of",
    sum(__import__('math').comb(12, k) for k in range(5)),
)
for G in (0, 2, 4, 12):
    v, yy, _ = ccg(G)
    print(
        f"Gamma {G:2}: open {np.where(yy)[0].tolist()}, building cost {f @ yy:6.0f}, cost at nominal demand {f @ yy + enemy(yy, 0)[0]:7.0f}, worst case with 4 jumps {f @ yy + enemy(yy, 4)[0]:7.0f}"
    )
```

Read the last two columns together. The design with $\Gamma = 0$ looks good on a normal day and bad on a stormy one. Protection against two jumps does not automatically help against four, so test every design against several storms. The robust design costs more every day. How much is a quiet night worth? This is a question for the management, and you deliver the table.

## Going deeper: distributionally robust optimisation

Stochastic programming **trusts** one distribution. Robust optimisation trusts **none**. Between them lies a modern compromise: we have data, but not enough. So we protect ourselves against all distributions that are **close** to the data:

$$\min_x \; \sup_{\mathbb{Q}:\, W(\mathbb{Q}, \hat{\mathbb{P}}_N) \le \varepsilon} \mathbb{E}_{\mathbb{Q}}[\ell(x, \xi)]$$

$\hat{\mathbb{P}}_N$ is the data, and $W$ is the **Wasserstein distance**: how much sand must be moved, and how far, to turn one heap into the other. $\varepsilon = 0$ is plain SAA. A large $\varepsilon$ is robust optimisation.

Mohajerin Esfahani and Kuhn (2018) showed that this scary problem often has a simple form. For a linear loss $\xi^\top x$ and the risk measure CVaR, it becomes

$$\min_x\; \widehat{\text{CVaR}}_\alpha(\xi^\top x) + \frac{\varepsilon}{1 - \alpha}\lVert x\rVert_*$$

The protection is nothing but a **penalty on large decisions**: exactly the regularisation that machine learning uses against overfitting! Let us split an order among ten suppliers with only a few past observations of their delay costs.

```python cap="Too little protection trusts noise. Too much ignores the data. The best lies between"
import cvxpy as cp

g = np.random.default_rng(1)
k = 10
mu = np.linspace(8, 14, k)
sd = np.linspace(6, 12, k)

def sample(N, r):
    return (
        mu
        + sd * r.standard_t(4, (N, k)) / 2**0.5
        + 2 * r.standard_normal((N, 1))
    )

x, t = cp.Variable(k, nonneg=True), cp.Variable()
data, eps = cp.Parameter((30, k)), cp.Parameter(nonneg=True)
problem = cp.Problem(
    cp.Minimize(
        t
        + cp.sum(cp.pos(data @ x - t)) / (30 * 0.1)
        + eps / 0.1 * cp.norm(x, 2)
    ),
    [cp.sum(x) == 1],
)
test = sample(100_000, np.random.default_rng(77))
radii = [0, 0.1, 0.3, 1, 3, 10]
tab = np.zeros((40, len(radii), 2))
for rep in range(40):
    data.value = sample(30, g)
    for a, e in enumerate(radii):
        eps.value = e
        problem.solve(solver=cp.CLARABEL)
        loss = test @ x.value
        q = np.quantile(loss, 0.9)
        tab[rep, a] = (
            loss[loss >= q].mean(),
            t.value
            + np.maximum(data.value @ x.value - t.value, 0).mean() / 0.1,
        )
M = tab.mean(0)
plt.plot(range(len(radii)), M[:, 0], "o-", label="real risk on new data")
plt.plot(
    range(len(radii)), M[:, 1], "o--", label="risk that the data promised"
)
plt.xticks(range(len(radii)), radii)
plt.xlabel("Radius (how little we trust the data)")
plt.ylabel("Worst 10% of the cost")
plt.legend()
plt.show()
print("radius:       ", radii)
print("promised risk:", M[:, 1].round(1))
print("real risk:    ", M[:, 0].round(1))
```

The gap between the two curves is called the **optimiser's curse**. The optimiser searches for suppliers that look good, and among them are those that were only lucky in the sample. Choose the radius with cross-validation, exactly as in machine learning.

**Other neighbourhoods.** Sets of distributions with a given mean and variance lead to semidefinite programmes. Scarf solved the newsvendor for this case already in 1958. $\phi$-divergence sets (Kullback-Leibler and others) only give new weights to the observed scenarios.

**Affine decision rules.** For many stages, let the reaction be a linear function of the past demand: $x_t(d) = x_t^0 + \sum_{s < t} X_{ts}d_s$ (Ben-Tal and colleagues, 2004). The problem stays an LP or a cone programme. For some inventory problems it was proved that such rules are optimal.

**Which method for which situation?**

| You know ... | Use |
|---|---|
| a trusted distribution | stochastic programming |
| some data, with doubts | distributionally robust |
| only ranges | robust |
| rare, terrible events | robust, or scenarios plus CVaR |

::: challenge
Write a robust version of the lot-sizing model of Chapter 23 with a budget $\Gamma_t = 0.5\sqrt{t}$ on the cumulative demand (Bertsimas and Thiele, 2006). Compare its cost with the nominal plan and with the (s, S) policy of Chapter 17 in a simulation of 10,000 paths.
:::

::: quiz
Q: What does the budget Γ control?
- The money for safety
+ How many uncertain values may take their worst value together
- The number of scenarios
! Γ = 0 is the plain model, and a large Γ is the box.
Q: Why can the inner maximum of a robust rule be replaced by linear rules?
+ By LP duality it becomes a minimum, and one feasible point is enough
- Because the uncertainty is small
- Because x is binary
! This step is called the robust counterpart.
Q: A Wasserstein radius of zero gives ...
- the worst case over everything
+ plain optimisation on the sample
- an infeasible model
! With no distance allowed, only the data distribution remains.
:::

::: try
1. In the first example, compare with a simple rule of thumb: plan with weights that are 15% higher. Is it as good as the budget method for the same overload probability?
2. In the two-stage model, raise the penalty for unserved demand to 300. Which sites open for Γ = 4?
3. Explain in two sentences why a robust plan is not the same as a plan for the worst scenario.
:::

::: answer
```python
for extra in (0, 0.05, 0.1, 0.15):
    h = highspy.Highs()
    h.silent()
    x_ = h.addBinaries(n)
    h.addConstr(
        h.qsum(float(weight[j] * (1 + extra)) * x_[j] for j in range(n))
        <= CAP
    )
    h.maximize(h.qsum(value[j] * x_[j] for j in range(n)))
    s = np.array([h.val(x_[j]) for j in range(n)]).round()
    print(
        f"weights +{extra:3.0%}: value {h.getObjectiveValue():.0f}, overloaded {(real @ s > CAP).mean():.2%}"
    )
```
Here the rule of thumb is about as good as the budget method. That is an honest and common result: with many items of similar size, a simple safety margin works. The advantage of the budget method is that $\Gamma$ has a meaning, that it adapts when a few items are very uncertain, and that it also works in two-stage models, where no simple margin exists. In a paper, always include the rule of thumb in the comparison.

For question 3: one fixed scenario may be bad for one plan and harmless for another. A robust plan must be good against the enemy that answers **this** plan.
:::

::: papers
- D. Bertsimas and M. Sim (2004), *The Price of Robustness*, Operations Research 52(1).
- B. Zeng and L. Zhao (2013), *Solving two-stage robust optimization problems using a column-and-constraint generation method*, Operations Research Letters 41(5).
- P. Mohajerin Esfahani and D. Kuhn (2018), [*Data-driven distributionally robust optimization using the Wasserstein metric*](https://arxiv.org/abs/1505.05116), Mathematical Programming 171.
- Book: D. Bertsimas and D. den Hertog, *Robust and Adaptive Optimization* (Dynamic Ideas, 2022).
:::
