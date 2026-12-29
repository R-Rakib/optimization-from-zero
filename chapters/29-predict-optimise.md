---
title: From Prediction to Decision
part: 5
time: 60 min
lead: A model with a smaller forecast error can lead to worse decisions. Once you have seen this, you will never again judge a forecast only by its error.
goals: See why accuracy is not value; Use quantiles and similar days directly; Train a model on the quality of decisions; Know when it is worth the effort
---
## Two worlds that do not talk

A data scientist minimises the squared error of the demand forecast. An operations researcher takes the forecast as if it were the truth. This is **predict, then optimise**. It works well, as long as the forecast is good **where the decision needs it**.

::: story Two weather forecasters
You sell ice cream. Forecaster A is wrong by 1 degree every day. Forecaster B is perfect on 340 cool days and wrong by 8 degrees on the 25 hottest days. B has the smaller average error. But all your profit is made on the 25 hot days. A is the better forecaster **for you**.
:::

The measure that counts is the **regret**: how much more does the decision based on the forecast cost, compared with the decision that knows the truth?

$$\text{regret} = c^\top x(\hat c) - c^\top x(c)$$

## Step 1: do not predict the mean if you need a quantile

In the newsvendor problem (Chapter 22) the best order is a quantile. So train the model for this quantile. The **pinball loss** does it.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor as GB

rng = np.random.default_rng(0)

def days(n, r):
    x = np.c_[r.integers(0, 7, n), r.uniform(10, 36, n), r.integers(0, 2, n)]
    weekend = x[:, 0] >= 5
    m = 60 + 25 * weekend + 2.0 * np.maximum(x[:, 1] - 20, 0) + 15 * x[:, 2]
    return x, np.maximum(0, m + r.gamma(2, 6 + 9 * weekend) - 12)

X, y = days(1500, rng)
Xt, yt = days(20_000, rng)
price, cost = 50.0, 8.0
q = (price - cost) / price
profit = lambda o: (price * np.minimum(o, yt) - cost * o).mean()
kw = dict(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=0)
mean = GB(**kw).fit(X, y)
quant = GB(loss="quantile", alpha=q, **kw).fit(X, y)
res = y - mean.predict(X)
from scipy.stats import norm

for n, o in {
    "order the predicted mean": mean.predict(Xt),
    "mean + z * sigma": mean.predict(Xt) + norm.ppf(q) * res.std(),
    "predict the quantile directly": quant.predict(Xt),
    "no features, one quantile": np.full(len(yt), np.quantile(y, q)),
}.items():
    print(
        f"{n:32} profit per day {profit(o):7.1f}   mean error {np.abs(o - yt).mean():5.1f}"
    )
```

## Step 2: decide with similar days

Bertsimas and Kallus (2020) proposed a simple and strong idea: **weighted scenarios**. A forest (or the nearest neighbours) tells which past days are similar to tomorrow. Take these days as scenarios with weights, and solve the stochastic programme of Chapter 18. No distribution and no point forecast is needed.

$$\hat x(z) = \arg\min_x \sum_i w_i(z)\, \text{cost}(x, y_i)$$

```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(200, min_samples_leaf=15, random_state=0).fit(X, y)
leaf, lt = rf.apply(X), rf.apply(Xt[:3000])

def weighted_quantile(l):
    w = np.zeros(len(y))
    [
        np.add.at(
            w, np.where(leaf[:, t] == l[t])[0], 1 / (leaf[:, t] == l[t]).sum()
        )
        for t in range(0, 200, 4)
    ]
    o = np.argsort(y)
    c = w[o].cumsum() / w.sum()
    return y[o][np.searchsorted(c, q)]

o = np.array([weighted_quantile(l) for l in lt[:1500]])
pr = lambda o_: (price * np.minimum(o_, yt[:1500]) - cost * o_).mean()
print(
    "on the same 1,500 days:  similar days %.1f   direct quantile %.1f   perfect knowledge %.1f"
    % (pr(o), pr(quant.predict(Xt[:1500])), pr(yt[:1500]))
)
```

The advantage over the quantile model: this works for **any** optimisation problem, also with many products and shared capacity.

## Step 3: train on the decision itself

Now the costs in the objective are unknown, for example the travel times of roads. We predict them from features (weather, hour, day), and then take the shortest path. The path changes in **jumps**: a tiny change of the prediction changes nothing, or the whole path. So the regret has no useful gradient, and ordinary training is impossible.

Elmachtoub and Grigas (2022) found a convex function above the regret, the **SPO+ loss** ("smart predict, then optimise"). Its subgradient needs one additional optimisation:

$$\ell(\hat c, c) = \max_{x \in X}\,(c - 2\hat c)^\top x + 2\hat c^\top x^*(c) - z^*(c), \qquad \nabla_{\hat c} = 2\big(x^*(c) - x^*(2\hat c - c)\big)$$

We repeat their classic experiment. A 5 × 5 street grid, times that depend on features in a curved way, and a model that is only **linear**, so it cannot be perfect. The question is where it makes its errors.

```python cap="When the model is too simple for the world, training on the decision pays"
G = 5
edges = [((i, j), (i, j + 1)) for i in range(G) for j in range(G - 1)] + [
    ((i, j), (i + 1, j)) for i in range(G - 1) for j in range(G)
]
pos = {e: k for k, e in enumerate(edges)}

def path(C):
    """Shortest path for many cost vectors at once. Returns yes/no per street."""
    n = len(C)
    V, via = {(0, 0): np.zeros(n)}, {}
    for s in range(1, 2 * G - 1):
        for i in range(G):
            j = s - i
            if 0 <= j < G:
                L = (
                    V[i, j - 1] + C[:, pos[(i, j - 1), (i, j)]]
                    if j
                    else np.full(n, 1e18)
                )
                U = (
                    V[i - 1, j] + C[:, pos[(i - 1, j), (i, j)]]
                    if i
                    else np.full(n, 1e18)
                )
                via[i, j] = L <= U
                V[i, j] = np.minimum(L, U)
    x = np.zeros_like(C)
    I, J, r = np.full(n, G - 1), np.full(n, G - 1), np.arange(n)
    for _ in range(2 * G - 2):
        left = np.array([via[i, j][k] for k, (i, j) in enumerate(zip(I, J))])
        x[
            r,
            [
                pos[((i, j - 1) if l else (i - 1, j)), (i, j)]
                for i, j, l in zip(I, J, left)
            ],
        ] = 1
        J, I = J - left, I - ~left
    return x

def world(n, deg, r, B):
    Z = r.standard_normal((n, 5))
    return np.c_[Z, np.ones(n)], (
        ((Z @ B.T) / 5**0.5 + 3) ** deg / 3.5**deg + 0.1
    ) * r.uniform(0.75, 1.25, (n, len(edges)))

def regret(W, Z, C):
    return ((C * path(Z @ W)).sum(1) - (C * path(C)).sum(1)).sum() / (
        C * path(C)
    ).sum(1).sum()

def train_spo(Z, C, W, epochs=150, lr=0.3):
    W = W.copy()
    xs = path(C)
    r = np.random.default_rng(1)
    avg = np.zeros_like(W)
    m = 0
    for e in range(epochs):
        for b in np.array_split(r.permutation(len(Z)), max(1, len(Z) // 64)):
            P = Z[b] @ W
            W -= (
                lr
                / (1 + e / 15)
                * 2
                / len(b)
                * Z[b].T
                @ (xs[b] - path(2 * P - C[b]))
            )
        if e >= epochs // 2:
            avg += W
            m += 1
    return avg / m

tab = {}
for deg in (1, 2, 4, 6):
    R = []
    for s in range(6):
        r = np.random.default_rng(s)
        B = r.binomial(1, 0.5, (len(edges), 5)).astype(float)
        Z, C = world(500, deg, r, B)
        Zt, Ct = world(1500, deg, r, B)
        ls = np.linalg.lstsq(Z, C, rcond=None)[0]
        sp = train_spo(Z, C, ls)
        R.append(
            (
                regret(ls, Zt, Ct),
                regret(sp, Zt, Ct),
                ((Zt @ ls - Ct) ** 2).mean(),
                ((Zt @ sp - Ct) ** 2).mean(),
            )
        )
    tab[deg] = np.mean(R, 0)
    print(
        f"curvature {deg}: regret  least squares {tab[deg][0]:6.2%}  SPO+ {tab[deg][1]:6.2%}      squared error  {tab[deg][2]:6.2f}   {tab[deg][3]:6.2f}"
    )
d = list(tab)
plt.plot(d, [100 * tab[k][0] for k in d], "o-", label="least squares")
plt.plot(d, [100 * tab[k][1] for k in d], "o-", label="SPO+")
plt.xlabel("Curvature of the real world")
plt.ylabel("Regret (%)")
plt.legend()
plt.show()
```

Look at both sides of the table. When the world is nearly linear, least squares is as good or better. When the world is curved, SPO+ makes **better decisions with a larger squared error**. It spends its small ability where the decision needs it.

## When is it worth it?

The benchmark of Mandi and colleagues (2024) compared many methods on seven problems. There is no single winner, and simple two-stage prediction stays a strong competitor. As a rule:

| Situation | Advice |
|---|---|
| Good features, flexible model, much data | predict, then optimise |
| Over- and underestimation have different costs | quantiles, or weighted scenarios |
| Model must be simple, systematic errors remain | decision-focused training |
| Uncertainty in the **constraints** | stochastic or robust, with care |

::: warn Compare fairly
Many papers beat a **linear** least-squares model with a decision-focused neural network. That is not fair. Use the same model class for both, and add a well-tuned gradient boosting model as a third competitor.
:::

## Going deeper: differentiating through an optimisation

There are three families of methods to send a gradient through "argmin".

1. **Exact differentiation.** For strictly convex problems, the KKT conditions are a system of equations. The implicit function theorem gives $\partial x^* / \partial c$. *OptNet* (Amos and Kolter, 2017) and *cvxpylayers* do this. For an LP the derivative is zero nearly everywhere, so one adds a small quadratic term.
2. **Smoothing by noise.** Solve for $\hat c + \varepsilon\xi$ with random $\xi$. The **average** solution changes smoothly (Berthet and colleagues, 2020).
3. **Surrogate losses,** such as SPO+, or learning to rank good solutions above bad ones.

Here is the second idea in a few lines. It needs only a solver as a black box.

```python
r = np.random.default_rng(3)
c0 = r.uniform(1, 3, len(edges))
target = path(r.uniform(1, 3, (1, len(edges))))[0]

def soft_path(c, sig=0.4, M=4000, seed=0):
    xi = np.random.default_rng(seed).standard_normal((M, len(c)))
    x = path(c + sig * xi)
    return (
        x.mean(0),
        -(x[:, :, None] * -xi[:, None, :]).mean(0) / sig,
    )  # mean path and its derivative

c = c0.copy()
print(
    "hard path agrees with the wish on",
    int((path(c[None])[0] * target).sum()),
    "of 8 streets",
)
for k in range(40):
    x, J = soft_path(c, seed=k)
    c -= (
        0.6 * J.T @ (x - target)
    )  # change costs until the wanted path becomes the shortest
print(
    "after 40 gradient steps:         ",
    int((path(c[None])[0] * target).sum()),
    "of 8 streets",
)
```

This small programme solves an **inverse optimisation** problem: which costs explain the behaviour that we see? For example: which hidden costs do experienced drivers have in mind when they choose their routes?

**Uncertain constraints.** If you predict travel times that appear in a time window, a wrong prediction makes the plan infeasible, and "regret" is not defined. One needs a repair action with a cost, or robust sets with a guarantee. **Conformal prediction** gives such sets: it calibrates an interval so that it covers the truth in, for example, 90% of the cases, for any model. Connecting it with robust optimisation is a very active topic.

::: challenge
Use the M5 data or your own sales. Forecast 28 days for 100 products, then solve a shelf-space problem (knapsack). Compare: least squares, quantile regression, weighted scenarios, SPO+. Report regret with confidence intervals over the days. Do not be disappointed if the simple method wins. It is a result.
:::

::: quiz
Q: What does regret measure?
- The forecast error
+ The extra cost of deciding with the forecast and not with the truth
- The running time
! It speaks the language of the decision.
Q: Why can we not simply use the gradient of the regret?
+ The best decision changes in jumps, so the gradient is zero or undefined
- The regret is always negative
- Solvers are too slow
! This is why surrogates such as SPO+ exist.
Q: When does decision-focused training help most?
- When the model is already perfect
+ When the model is too simple and makes systematic errors
- When there is no decision
! It moves the errors to places where they do not hurt.
:::

::: try
1. In the newsvendor example, change the cost from 8 to 35. Which method loses most?
2. Train SPO+ with only 50 samples. Is it still better at curvature 6?
3. Replace the linear model with gradient boosting (one per street) and least squares. Compare the regret.
:::

::: answer
```python
for N in (50, 200, 1000):
    R = []
    for s in range(5):
        r = np.random.default_rng(100 + s)
        B = r.binomial(1, 0.5, (len(edges), 5)).astype(float)
        Z, C = world(N, 6, r, B)
        Zt, Ct = world(1500, 6, r, B)
        ls = np.linalg.lstsq(Z, C, rcond=None)[0]
        R.append((regret(ls, Zt, Ct), regret(train_spo(Z, C, ls), Zt, Ct)))
    a, b = np.mean(R, 0)
    print(f"{N:5} samples: least squares {a:6.2%}   SPO+ {b:6.2%}")
```
:::

::: papers
- A. N. Elmachtoub and P. Grigas (2022), [*Smart "Predict, then Optimize"*](https://arxiv.org/abs/1710.08005), Management Science 68(1).
- D. Bertsimas and N. Kallus (2020), [*From Predictive to Prescriptive Analytics*](https://arxiv.org/abs/1402.5481), Management Science 66(3).
- J. Mandi, J. Kotary et al. (2024), [*Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities*](https://arxiv.org/abs/2307.13565), JAIR 81.
- Code: [PredOpt benchmarks](https://github.com/PredOpt/predopt-benchmarks) and the PyEPO library.
:::
